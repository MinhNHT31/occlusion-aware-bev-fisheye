#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.annotation import (
    build_cuboids_from_2d_boxes,
    compute_height_map,
    get_2d_bounding_boxes,
    load_depth,
    load_seg,
    segment_objects,
)
from utils.camera import load_camera_bev_height, load_extrinsics, load_intrinsics
from utils.constants import (
    BEV_OFFSET,
    BEV_RESOLUTION,
    CAM_NAME_MAP,
    CUBOID_YSHIFT,
    DEFAULT_BEV_CAMERA_HEIGHT,
    MIN_AREA,
    VISIBLE_RATIO_THRESH,
)
from utils.visibility import compute_visible_bev_and_flags

SPLITS = ("train", "val", "test")
OUTPUT_DIR_NAME = "bev_visible"


@dataclass(frozen=True)
class Task:
    bev_path: str
    intrinsics: Tuple[np.ndarray, np.ndarray, float]
    extrinsics: Dict[str, np.ndarray]
    visible_ratio_thresh: float
    resolution: float
    min_area: int
    offset: float
    yshift: float
    skip_existing: bool


def imwrite_rgb(path: Path, img_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Cannot write {path}")


def read_bgr(path: Path) -> Optional[np.ndarray]:
    return cv2.imread(str(path)) if path.exists() else None


def load_bev_camera_height(cfg_path: Path) -> float:
    if not cfg_path.exists():
        return DEFAULT_BEV_CAMERA_HEIGHT
    try:
        return load_camera_bev_height(cfg_path)
    except ValueError:
        return DEFAULT_BEV_CAMERA_HEIGHT


def output_path_for(bev_path: Path) -> Path:
    return bev_path.parent.parent / OUTPUT_DIR_NAME / bev_path.name


def process_single_bev(task: Task) -> Tuple[str, str]:
    bev_path = Path(task.bev_path)
    split_root = bev_path.parents[2]
    sid = bev_path.stem
    frame = f"{split_root.parent.name}/{split_root.name}/{sid}"
    out_path = output_path_for(bev_path)

    if task.skip_existing and out_path.exists():
        return "skipped", frame

    try:
        bev_seg_rgb = load_seg(bev_path)
    except FileNotFoundError:
        return "error-read-bev", frame

    obj_masks = segment_objects(bev_seg_rgb, min_area=task.min_area)
    if not obj_masks:
        imwrite_rgb(out_path, bev_seg_rgb)
        return "ok-no-objects", frame

    depth_path = split_root / "depth" / f"{sid}.png"
    try:
        depth = load_depth(depth_path)
    except FileNotFoundError:
        imwrite_rgb(out_path, bev_seg_rgb)
        return "kept-original-no-depth", frame

    height_map = compute_height_map(depth, load_bev_camera_height(split_root / "cameraconfig" / f"{sid}.txt"))
    cuboids = build_cuboids_from_2d_boxes(
        boxes_2d=get_2d_bounding_boxes(obj_masks),
        height_map=height_map,
        resolution=task.resolution,
        offset=task.offset,
        yshift=task.yshift,
    )
    if not cuboids:
        imwrite_rgb(out_path, bev_seg_rgb)
        return "ok-no-cuboids", frame

    cam_images = {view: read_bgr(split_root / "rgb" / view / f"{sid}.png") for view in CAM_NAME_MAP}
    missing_views = [view for view, img in cam_images.items() if img is None]

    K, D, xi = task.intrinsics
    try:
        bev_visible_rgb, _, _ = compute_visible_bev_and_flags(
            bev_seg_rgb=bev_seg_rgb,
            obj_masks=obj_masks,
            cuboids=cuboids,
            cam_images=cam_images,
            extrinsics=task.extrinsics,
            K=K,
            D=D,
            xi=xi,
            cam_name_map=CAM_NAME_MAP,
            visible_ratio_thresh=task.visible_ratio_thresh,
            resolution=task.resolution,
            offset=task.offset,
        )
    except Exception as exc:
        imwrite_rgb(out_path, bev_seg_rgb)
        return f"kept-original-error-{type(exc).__name__}", frame

    imwrite_rgb(out_path, bev_visible_rgb)
    if missing_views:
        return f"ok-missing-rgb-{'+'.join(missing_views)}", frame
    return "ok", frame


def collect_bev_files(dataset_root: Path) -> List[Path]:
    bev_files: List[Path] = []
    for img_dir in sorted(dataset_root.glob("images*")):
        for split in SPLITS:
            bev_dir = img_dir / split / "seg" / "bev"
            if bev_dir.is_dir():
                bev_files.extend(sorted(bev_dir.glob("*.png")))
    return bev_files


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate occlusion-aware BEV labels (seg/bev_visible) for every FB-SSEM frame."
    )
    ap.add_argument("--dataset-root", required=True, type=Path,
                    help="folder holding camera_intrinsics.yml, camera_positions_for_extrinsics.txt and images*/")
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--skip-existing", action="store_true", help="skip frames that already have an output")
    ap.add_argument("--visible-ratio-thresh", type=float, default=VISIBLE_RATIO_THRESH,
                    help="tau: minimum visible fraction of an object's projected mask")
    ap.add_argument("--resolution", type=float, default=BEV_RESOLUTION, help="BEV metres per pixel")
    ap.add_argument("--min-area", type=int, default=MIN_AREA, help="minimum BEV instance area in pixels")
    ap.add_argument("--offset", type=float, default=BEV_OFFSET, help="BEV ego-axle offset in pixels")
    ap.add_argument("--yshift", type=float, default=CUBOID_YSHIFT, help="vertical cuboid shift in metres")
    return ap.parse_args(argv)


def report(statuses: Counter, problems: List[Tuple[str, str]]) -> None:
    print("Summary:")
    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")
    if problems:
        print(f"Frames needing attention ({len(problems)}), first 20:")
        for status, frame in problems[:20]:
            print(f"  {frame}: {status}")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dataset_root: Path = args.dataset_root

    intrinsics = load_intrinsics(dataset_root / "camera_intrinsics.yml")
    extrinsics = load_extrinsics(dataset_root / "camera_positions_for_extrinsics.txt")
    missing_cams = [name for name in CAM_NAME_MAP.values() if name not in extrinsics]
    if missing_cams:
        print(f"Missing extrinsics for: {', '.join(missing_cams)}", file=sys.stderr)
        return 2

    bev_files = collect_bev_files(dataset_root)
    print(f"Found {len(bev_files)} BEV files.")
    if not bev_files:
        return 1

    tasks = [
        Task(
            bev_path=str(p),
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            visible_ratio_thresh=args.visible_ratio_thresh,
            resolution=args.resolution,
            min_area=args.min_area,
            offset=args.offset,
            yshift=args.yshift,
            skip_existing=args.skip_existing,
        )
        for p in bev_files
    ]

    start_method = os.environ.get("MP_START_METHOD", "").strip()
    if start_method:
        mp.set_start_method(start_method, force=True)

    statuses: Counter = Counter()
    problems: List[Tuple[str, str]] = []
    with mp.Pool(processes=max(1, args.num_workers)) as pool:
        for status, frame in tqdm(
            pool.imap_unordered(process_single_bev, tasks),
            total=len(tasks),
            desc="Processing BEV",
            ncols=100,
        ):
            statuses[status] += 1
            if not (status.startswith("ok") or status == "skipped"):
                problems.append((status, frame))
            elif status.startswith("ok-missing-rgb"):
                problems.append((status, frame))

    report(statuses, sorted(problems, key=lambda p: p[1]))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
