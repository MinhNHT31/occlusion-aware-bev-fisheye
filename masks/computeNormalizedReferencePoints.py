#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

MASKS_DIR = Path(__file__).resolve().parent
CAMERA_DIR = MASKS_DIR / "forward_looking_camera_model"
VIEWS = ("front", "left", "rear", "right")

UNITY_POSES = {
    "front": ((26, 0, 0), (0, 0.406, 3.873)),
    "left": ((0, -90, 0), (-1.024, 0.8, 2.053)),
    "rear": ((3, 180, 0), (0.132, 0.744, -1.001)),
    "right": ((0, 90, 0), (1.015, 0.801, 2.04)),
}
HEIGHT_ANCHORS = (0.406, 0.744, 0.801)
BEV_SIZE = 600
BEV_RESOLUTION = 2 / 48
BEV_OFFSET = 33


def load_intrinsics(path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    return fs.getNode("K").mat(), fs.getNode("D").mat(), float(fs.getNode("xi").mat()[0, 0])


def unity_pose_to_rvec_tvec(rotation_deg, position) -> Tuple[np.ndarray, np.ndarray]:
    rot = np.pi / 180 * np.asarray(rotation_deg) * [-1, 1, -1]
    pos = np.asarray(position) * [1, -1, 1]
    cam_to_world = Rotation.from_euler("ZYX", [rot[2], rot[1], rot[0]]).as_matrix()
    rvec, _ = cv2.Rodrigues(cam_to_world.T)
    tvec = -cam_to_world.T @ pos.reshape(3, 1)
    return rvec, tvec


def bev_pixel_world_points(height: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.arange(BEV_SIZE)
    x = np.arange(BEV_SIZE)
    z_world = (BEV_OFFSET + BEV_SIZE / 2 - z) * BEV_RESOLUTION
    x_world = (x - BEV_SIZE / 2) * BEV_RESOLUTION
    zz, xx = np.meshgrid(z_world, x_world, indexing="ij")
    points = np.stack([xx.ravel(), np.full(zz.size, -height), zz.ravel()], axis=1)
    bev_z, bev_x = np.meshgrid(z, x, indexing="ij")
    return points, bev_x.ravel(), bev_z.ravel()


def view_half_plane(view: str, bev_x: np.ndarray, bev_z: np.ndarray) -> np.ndarray:
    return {
        "front": bev_z < 400,
        "left": bev_x < 400,
        "rear": bev_z > 200,
        "right": bev_x > 200,
    }[view]


def project_view(view: str, K, D, xi, valid_image_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rvec, tvec = unity_pose_to_rvec_tvec(*UNITY_POSES[view])
    h, w = valid_image_mask.shape
    bev_masks, ref_points = [], []
    for height in HEIGHT_ANCHORS:
        points, bev_x, bev_z = bev_pixel_world_points(height)
        uv, _ = cv2.omnidir.projectPoints(points[None], rvec, tvec, K, xi, D)
        uv = uv[0]
        u, v = uv[:, 0].astype(int), uv[:, 1].astype(int)
        inside = (u > 0) & (u < w) & (v > 0) & (v < h)
        on_lens = np.zeros_like(inside)
        on_lens[inside] = valid_image_mask[v[inside], u[inside]] == 255
        bev_masks.append((on_lens & view_half_plane(view, bev_x, bev_z)).astype(float))
        ref_points.append(uv / [w, h])
    return np.stack(bev_masks, axis=1)[None], np.stack(ref_points, axis=1)[None]


def compute(camera_dir: Path) -> Dict[str, np.ndarray]:
    K, D, xi = load_intrinsics(camera_dir / "flcw_unity.yml")
    bev_mask, reference_points_cam = [], []
    for view in VIEWS:
        valid = np.load(camera_dir / "masks" / f"{view}.npy")
        if view in ("front", "rear"):
            valid = np.flip(valid)
        m, r = project_view(view, K, D, xi, valid)
        bev_mask.append(m)
        reference_points_cam.append(r)
    return {
        "bev_mask": np.asarray(bev_mask).astype(bool),
        "reference_points_cam": np.asarray(reference_points_cam),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate the per-camera BEV field-of-view masks (bev_mask.npy) and, optionally, "
                    "the normalized fisheye reference points used by F2BEV (reference_points_cam.npy). "
                    "Requires opencv-contrib-python for cv2.omnidir.")
    ap.add_argument("--camera-dir", type=Path, default=CAMERA_DIR)
    ap.add_argument("--out-dir", type=Path, default=MASKS_DIR / "unity_data")
    ap.add_argument("--with-reference-points", action="store_true",
                    help="Also write reference_points_cam.npy (about 66 MB, not used by this repository)")
    args = ap.parse_args()

    if not hasattr(cv2, "omnidir"):
        raise SystemExit("cv2.omnidir not found: install opencv-contrib-python")

    out = compute(args.camera_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "bev_mask.npy", out["bev_mask"])
    print(f"Saved {args.out_dir / 'bev_mask.npy'} {out['bev_mask'].shape}")
    if args.with_reference_points:
        np.save(args.out_dir / "reference_points_cam.npy", out["reference_points_cam"])
        print(f"Saved {args.out_dir / 'reference_points_cam.npy'} {out['reference_points_cam'].shape}")


if __name__ == "__main__":
    main()
