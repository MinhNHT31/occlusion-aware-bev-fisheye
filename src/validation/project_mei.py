#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from common import (
    CAM_NAME_MAP,
    Calibration,
    Frame,
    add_frame_args,
    add_pipeline_args,
    depth_to_bgr,
    grid_2x3,
    load_calibration,
    load_frame,
    rotate_180,
    show_or_save,
)
from utils.bbox3d import draw_cuboids_curved


def draw_projected_cuboids(frame: Frame, calib: Calibration, segments: int) -> Dict[str, Optional[np.ndarray]]:
    out: Dict[str, Optional[np.ndarray]] = {}
    for view, cam_key in CAM_NAME_MAP.items():
        img = frame.cam_images[view]
        if img is None or cam_key not in calib.extrinsics:
            out[view] = img
            continue
        work = rotate_180(img, view)
        work = draw_cuboids_curved(work, frame.cuboids, calib.extrinsics[cam_key],
                                   calib.K, calib.D, calib.xi, segments=segments)
        out[view] = rotate_180(work, view)
    return out


def render_projection(frame: Frame, calib: Calibration, args: argparse.Namespace,
                      panel_size: Tuple[int, int]) -> np.ndarray:
    cams = draw_projected_cuboids(frame, calib, int(args.segments))
    return grid_2x3([
        ("Left", cams["left"]),
        ("Front", cams["front"]),
        ("Right", cams["right"]),
        ("Depth", depth_to_bgr(frame.depth_raw)),
        ("Rear", cams["rear"]),
        (f"BEV (id={frame.fid})", cv2.cvtColor(frame.bev_rgb, cv2.COLOR_RGB2BGR)),
    ], panel_size)


def main() -> None:
    ap = argparse.ArgumentParser(description='Project the cuboids lifted from one BEV frame into the four fisheye cameras (no visibility reasoning).')
    add_frame_args(ap, single_frame=True)
    ap.add_argument("--panel-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    ap.add_argument("--save", type=Path, help="Write the grid to this image instead of opening a window")
    add_pipeline_args(ap, visibility=False)
    args = ap.parse_args()

    frame = load_frame(args.dataset_root, args.id, args)
    grid = render_projection(frame, load_calibration(args.dataset_root), args, tuple(args.panel_size))
    show_or_save(grid, args.save, "Cuboid projection")


if __name__ == "__main__":
    main()
