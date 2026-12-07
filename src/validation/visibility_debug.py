#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from common import (
    EGO_ID,
    Calibration,
    Frame,
    VisibilityResult,
    add_frame_args,
    add_pipeline_args,
    cuboid_color_bgr,
    grid_2x3,
    load_calibration,
    load_frame,
    rotate_180,
    run_visibility,
    show_or_save,
)

OCCLUDED_BGR = (0, 0, 255)


def _draw_label(img: np.ndarray, text: str, center: Tuple[int, int]) -> None:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = center[0] - w // 2, center[1] + h // 2
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_camera_overlay(img_bgr: np.ndarray, view: str, frame: Frame, vis: VisibilityResult,
                        alpha: float, show_labels: bool = True) -> np.ndarray:
    work = rotate_180(img_bgr, view).copy()
    masks = vis.masks_by_cam.get(view, {})
    seen = vis.visible_by_cam.get(view, {})
    labels = []

    for cuboid, oid in zip(frame.cuboids, vis.object_ids):
        mask = masks.get(oid)
        if oid == EGO_ID or mask is None or not mask.any():
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if seen.get(oid, False):
            color = cuboid_color_bgr(cuboid)
            work[mask] = (work[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
            cv2.drawContours(work, contours, -1, color, 2)
            if show_labels:
                ys, xs = np.nonzero(mask)
                labels.append((f"{oid}", (int(xs.mean()), int(ys.mean()))))
        else:
            cv2.drawContours(work, contours, -1, OCCLUDED_BGR, 2)

    work = rotate_180(work, view)
    if view in ("front", "rear"):
        h, w = work.shape[:2]
        labels = [(t, (w - 1 - x, h - 1 - y)) for t, (x, y) in labels]
    for text, center in labels:
        _draw_label(work, text, center)
    return work


def render_visibility(frame: Frame, calib: Calibration, args: argparse.Namespace,
                      panel_size: Tuple[int, int]) -> np.ndarray:
    vis = run_visibility(frame, calib, args)
    cams: Dict[str, Optional[np.ndarray]] = {
        view: None if img is None else draw_camera_overlay(img, view, frame, vis, float(args.alpha))
        for view, img in frame.cam_images.items()
    }
    n_obj = sum(1 for oid in vis.object_ids if oid != EGO_ID)
    n_vis = sum(1 for oid in vis.object_ids if oid != EGO_ID and vis.visible_any.get(oid, False))
    return grid_2x3([
        ("Left", cams["left"]),
        ("Front", cams["front"]),
        ("Right", cams["right"]),
        (f"BEV original (id={frame.fid})", cv2.cvtColor(frame.bev_rgb, cv2.COLOR_RGB2BGR)),
        ("Rear", cams["rear"]),
        (f"BEV visible: {n_vis}/{n_obj}", cv2.cvtColor(vis.bev_visible_rgb, cv2.COLOR_RGB2BGR)),
    ], panel_size)


def add_render_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--panel-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    ap.add_argument("--alpha", type=float, default=0.4, help="Fill opacity of visible objects")


def main() -> None:
    ap = argparse.ArgumentParser(description='Show per-camera visibility for one frame: visible objects filled and labelled, occluded objects outlined in red.')
    add_frame_args(ap, single_frame=True)
    add_render_args(ap)
    ap.add_argument("--save", type=Path, help="Write the grid to this image instead of opening a window")
    add_pipeline_args(ap, visibility=True)
    args = ap.parse_args()

    frame = load_frame(args.dataset_root, args.id, args)
    grid = render_visibility(frame, load_calibration(args.dataset_root), args, tuple(args.panel_size))
    show_or_save(grid, args.save, "Visibility per camera")


if __name__ == "__main__":
    main()
