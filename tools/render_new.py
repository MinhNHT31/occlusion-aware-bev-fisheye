#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Render ONE FB-SSEM frame through the occlusion-aware pipeline
as a single 2x3 grid image (Left/Front/Right/Depth/Rear/BEV), same layout
as src/validation/project_mei.py, with visible-vs-occluded overlays drawn
on each camera panel.

Same geometry/visibility functions as src/main.py (SOURCE OF TRUTH) --
this script does not reimplement any projection/occlusion math, it only
adds a rendering step and exposes --segments / --visible-ratio-thresh on
the CLI.

Usage:
  python tools/render_new.py --help
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from utils.annotation import (
    load_seg, load_depth, compute_height_map,
    segment_objects, get_2d_bounding_boxes, build_cuboids_from_2d_boxes,
)
from utils.camera import load_intrinsics, load_extrinsics, load_camera_bev_height
from utils.visibility import compute_visible_bev_and_flags

CAM_NAME_MAP = {
    "front": "Main Camera-front",
    "left":  "Main Camera-left",
    "right": "Main Camera-right",
    "rear":  "Main Camera-rear",
}
OCCLUDED_RED_BGR = (0, 0, 255)


def safe_read_bgr(path: Path) -> Optional[np.ndarray]:
    return cv2.imread(str(path)) if path.exists() else None


def flip_for_projection(img: np.ndarray, view: str) -> np.ndarray:
    """Must match src/validation/visibility_debug.py: masks from
    project_cuboid_to_mask are computed in this (flipped) frame for
    front/rear -- draw on this orientation, not the raw file's."""
    if view in ("front", "rear"):
        img = cv2.flip(img, 1)
        img = cv2.flip(img, 0)
    return img


def unflip_for_display(img: np.ndarray, view: str) -> np.ndarray:
    if view in ("front", "rear"):
        img = cv2.flip(img, 1)
        img = cv2.flip(img, 0)
    return img


def draw_overlay(image_bgr: np.ndarray, mask: np.ndarray, color_bgr, is_visible: bool) -> None:
    """Mutates image_bgr in place: filled color for visible, red outline for occluded. No text labels."""
    if mask is None or not mask.any():
        return
    mask_u8 = (mask.astype(np.uint8)) * 255

    if is_visible:
        overlay = np.zeros_like(image_bgr)
        overlay[mask] = color_bgr
        alpha = 0.4
        image_bgr[mask] = cv2.addWeighted(image_bgr[mask], 1 - alpha, overlay[mask], alpha, 0).reshape(-1, 3)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image_bgr, contours, -1, color_bgr, 2)
    else:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image_bgr, contours, -1, OCCLUDED_RED_BGR, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--images-dir", required=True, help="e.g. images0")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--frame-id", required=True)
    ap.add_argument("--output-dir", required=True)

    # The two knobs the user wants easily tunable, matched 1:1 against OLD.
    ap.add_argument("--segments", type=int, default=200,
                     help="Points sampled per cuboid edge when projecting into each camera image.")
    ap.add_argument("--visible-ratio-thresh", type=float, default=0.1,
                     help="Min visible-pixel ratio (per camera) for an object to count as visible.")

    ap.add_argument("--min-pixels", type=int, default=20, help="NEW-pipeline-only aggregation floor; OLD has no equivalent.")
    ap.add_argument("--resolution", type=float, default=100 / (6 * 400))
    ap.add_argument("--min-area", type=int, default=50)
    ap.add_argument("--offset", type=float, default=33.0)
    ap.add_argument("--yshift", type=float, default=-0.377)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    root_split = dataset_root / args.images_dir / args.split
    bev_path = root_split / "seg" / "bev" / f"{args.frame_id}.png"
    depth_path = root_split / "depth" / f"{args.frame_id}.png"
    if not bev_path.exists():
        raise FileNotFoundError(f"BEV frame not found: {bev_path}")

    intrinsics = load_intrinsics(dataset_root / "camera_intrinsics.yml")
    extrinsics = load_extrinsics(dataset_root / "camera_positions_for_extrinsics.txt")
    K, D, xi = intrinsics

    bev_seg_rgb = load_seg(str(bev_path))
    obj_masks = segment_objects(bev_seg_rgb, min_area=int(args.min_area))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_images: Dict[str, Optional[np.ndarray]] = {
        view: safe_read_bgr(root_split / "rgb" / view / f"{args.frame_id}.png")
        for view in CAM_NAME_MAP
    }

    n_visible, n_total = 0, 0
    bev_out_rgb = bev_seg_rgb

    if obj_masks:
        depth = load_depth(str(depth_path))
        cfg_path = root_split / "cameraconfig" / f"{args.frame_id}.txt"
        bev_cam_h = load_camera_bev_height(str(cfg_path)) if cfg_path.exists() else 10.0
        height_map = compute_height_map(depth, bev_cam_h)

        boxes_2d = get_2d_bounding_boxes(obj_masks)
        cuboids = build_cuboids_from_2d_boxes(
            boxes_2d=boxes_2d, height_map=height_map,
            resolution=float(args.resolution), offset=float(args.offset), yshift=float(args.yshift),
        )

        if cuboids:
            color_by_id: Dict[int, tuple] = {}
            for c in cuboids:
                oid = int(c["local_id"])
                r, g, b = c.get("color", [1.0, 1.0, 0.0])
                color_by_id[oid] = (int(b * 255), int(g * 255), int(r * 255))  # BGR for cv2

            bev_out_rgb, visible_by_cam, visible_any, masks_by_cam = compute_visible_bev_and_flags(
                bev_seg_rgb=bev_seg_rgb, obj_masks=obj_masks, cuboids=cuboids,
                cam_images=cam_images, extrinsics=extrinsics, K=K, D=D, xi=xi,
                cam_name_map=CAM_NAME_MAP,
                visible_ratio_thresh=float(args.visible_ratio_thresh),
                min_pixels=int(args.min_pixels),
                segments=int(args.segments),
                return_masks=True,
            )
            n_visible = sum(1 for v in visible_any.values() if v)
            n_total = len(visible_any)

            for view in list(cam_images.keys()):
                img = cam_images[view]
                if img is None:
                    continue
                # front/rear raw files are stored rotated 180 deg relative to
                # the frame project_cuboid_to_mask's pixel coords assume --
                # flip to that frame to draw, then flip back for display.
                work = flip_for_projection(img.copy(), view)
                for oid, mask in masks_by_cam.get(view, {}).items():
                    is_visible = bool(visible_any.get(oid, False))
                    draw_overlay(work, mask, color_by_id.get(oid, (0, 255, 255)), is_visible)
                cam_images[view] = unflip_for_display(work, view)

    # --------------------------------------------------
    # Depth panel (same style as project_mei.py)
    # --------------------------------------------------
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
    if depth_raw is not None:
        depth_vis = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2RGB)
    else:
        depth_vis = np.zeros((600, 600, 3), dtype=np.uint8)

    def to_rgb(img_bgr):
        if img_bgr is None:
            return np.zeros((600, 800, 3), dtype=np.uint8)
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    panels = [
        ("Left", to_rgb(cam_images["left"])),
        ("Front", to_rgb(cam_images["front"])),
        ("Right", to_rgb(cam_images["right"])),
        ("Depth", depth_vis),
        ("Rear", to_rgb(cam_images["rear"])),
        ("BEV (filtered)", bev_out_rgb),
    ]

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        f"FB-SSEM frame={args.frame_id} | segments={args.segments} "
        f"visible_ratio_thresh={args.visible_ratio_thresh} | {n_visible}/{n_total} visible",
        fontsize=14, color="red",
    )
    for ax, (title, img) in zip(axs.flat, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()

    out_path = out_dir / f"{args.frame_id}.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)

    print(f"frame={args.frame_id} segments={args.segments} thresh={args.visible_ratio_thresh} "
          f"-> {n_visible}/{n_total} objects visible. Saved {out_path}")


if __name__ == "__main__":
    main()
