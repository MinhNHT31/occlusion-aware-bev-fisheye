from typing import Dict, List, Tuple

import cv2
import numpy as np

from .constants import BEV_OFFSET, CUBOID_EDGES, CUBOID_YSHIFT
from .projects import cam2image

CUBOID_LINES = [list(edge) for edge in CUBOID_EDGES]


def shift2axle(obb: Dict, image_shape: Tuple[int, int], resolution: float, offset: float) -> Dict:
    (cx, cy) = obb["center"]
    (w_px, l_px) = obb["size"]
    yaw_deg = obb["angle"]

    H_img, W_img = image_shape

    Xc = (cx - W_img / 2.0) * resolution
    Zc = (H_img / 2.0 - cy) * resolution + offset * resolution

    return {"center": (Xc, Zc), "size": (w_px, l_px), "angle": -yaw_deg}


def cuboid_corners(
    obb: Dict[str, object],
    image_shape: Tuple[int, int],
    resolution: float,
    min_height: float,
    max_height: float,
    offset: float = BEV_OFFSET,
    yshift: float = CUBOID_YSHIFT,
) -> np.ndarray:
    obb_shifted = shift2axle(obb, image_shape, resolution, offset)

    (Xc, Zc) = obb_shifted["center"]
    (w_px, l_px) = obb_shifted["size"]
    yaw_deg = obb_shifted["angle"]

    hw = (w_px * resolution) / 2.0
    hl = (l_px * resolution) / 2.0

    base = np.array([
        [ hw, 0.0,  hl],
        [ hw, 0.0, -hl],
        [-hw, 0.0, -hl],
        [-hw, 0.0,  hl],
    ], dtype=np.float64)

    yaw = np.deg2rad(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    rot = (R @ base.T).T
    rot[:, 0] += Xc
    rot[:, 2] += Zc

    bottom = rot.copy()
    bottom[:, 1] = min_height + yshift

    top = rot.copy()
    top[:, 1] = max_height + yshift

    return np.vstack([bottom, top])


def draw_cuboids_curved(img, cuboids_list: List[Dict], Matrix, K, D, xi, segments=20):
    vis = img.copy()
    h, w = img.shape[:2]
    t = np.linspace(0, 1, segments).reshape(-1, 1)

    for obj in cuboids_list:
        corners = obj["corners"]
        rgb = obj.get("color", [1.0, 1.0, 0.0])
        color_bgr = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))

        for s, e in CUBOID_EDGES:
            p1, p2 = corners[s], corners[e]
            uv, mask = cam2image(p1 + (p2 - p1) * t, Matrix, K, D, xi)
            if np.sum(mask) < 2:
                continue

            pts = uv[mask].astype(np.int32)
            in_bound = np.all((pts >= 0) & (pts < [w, h]), axis=1)
            if np.any(in_bound):
                cv2.polylines(vis, [pts.reshape(-1, 1, 2)], False, color_bgr, 2, cv2.LINE_AA)

    return vis
