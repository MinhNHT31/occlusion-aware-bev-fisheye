from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np

from .bbox2d import compute_2d_boxes
from .bbox3d import cuboid_corners
from .constants import BEV_OFFSET, CUBOID_YSHIFT, MIN_AREA

PathLike = Union[str, Path]


def load_depth(path: PathLike) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if depth is None:
        raise FileNotFoundError(f"Cannot read depth: {path}")
    return depth.astype(np.float32) / 255.0


def load_seg(path: PathLike) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read segmentation: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def segment_objects(seg_rgb: np.ndarray, min_area: int = MIN_AREA) -> List[Dict]:
    label_img = (
        seg_rgb[:, :, 0].astype(np.int32) * 256 * 256
        + seg_rgb[:, :, 1].astype(np.int32) * 256
        + seg_rgb[:, :, 2].astype(np.int32)
    )

    objects: List[Dict] = []
    for val in np.unique(label_img):
        if val == 0:
            continue

        class_mask = (label_img == val).astype(np.uint8)
        n, labels = cv2.connectedComponents(class_mask)

        for i in range(1, n):
            comp = (labels == i).astype(np.uint8)
            if int(comp.sum()) < int(min_area):
                continue

            rgb = np.mean(seg_rgb[labels == i], axis=0) / 255.0
            objects.append(
                {
                    "mask": comp * 255,
                    "label": int(val),
                    "color": [float(c) for c in rgb],
                }
            )

    return objects


def get_2d_bounding_boxes(objects: List[Dict]) -> List[Dict]:
    boxes: List[Dict] = []
    for obj in objects:
        found = compute_2d_boxes([obj["mask"]])
        if not found:
            continue
        box = found[0]
        box["color"] = obj["color"]
        box["label"] = obj["label"]
        boxes.append(box)
    return boxes


def compute_height_map(
    depth_norm: np.ndarray,
    bev_cam_height: float,
    min_height: float = 0.1,
) -> np.ndarray:
    d = np.clip(depth_norm, 0.0, 1.0)
    height = (1.0 - d) * float(bev_cam_height) / 9.0
    height[height < float(min_height)] = 0.0
    return height


def _cuboid_height(h_max: float) -> float:
    if h_max >= 3.0:
        return h_max
    if h_max >= 2.4:
        return h_max / 1.75
    if h_max >= 2.3:
        return h_max / 2.0
    return h_max / 1.75


def build_cuboids_from_2d_boxes(
    boxes_2d: List[Dict],
    height_map: np.ndarray,
    resolution: float,
    offset: float = BEV_OFFSET,
    yshift: float = CUBOID_YSHIFT,
) -> List[Dict]:
    H, W = height_map.shape
    cuboids: List[Dict] = []
    for box in boxes_2d:
        mask_bool = box["mask"].astype(bool)
        vals = height_map[mask_bool]
        h_max = float(vals.max()) if vals.size else 0.0
        final_h = _cuboid_height(h_max)

        corners = cuboid_corners(
            box["obb"],
            (H, W),
            resolution,
            min_height=0.0,
            max_height=float(final_h),
            offset=float(offset),
            yshift=float(yshift),
        )
        cuboids.append(
            {
                "local_id": len(cuboids),
                "corners": corners,
                "mask": box["mask"],
                "label": box.get("label"),
                "color": box.get("color", [1.0, 1.0, 0.0]),
                "h_max": float(h_max),
                "final_h": float(final_h),
            }
        )

    return cuboids
