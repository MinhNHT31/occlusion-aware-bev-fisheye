from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
    BEV_SHAPE,
    CAM_NAME_MAP,
    CUBOID_YSHIFT,
    DEFAULT_BEV_CAMERA_HEIGHT,
    EDGE_SEGMENTS,
    EGO_ID,
    MIN_AREA,
    VISIBLE_RATIO_THRESH,
)
from utils.visibility import compute_visible_bev_and_flags


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return n


def add_frame_args(ap: argparse.ArgumentParser, *, single_frame: bool) -> None:
    ap.add_argument("--dataset-root", required=True, type=Path,
                    help="Split folder, e.g. FB-SSEM/images0/train. Calibration files "
                         "are read from two levels up (the FB-SSEM root).")
    if single_frame:
        ap.add_argument("--id", required=True, help="Frame id (file name stem)")


def add_pipeline_args(ap: argparse.ArgumentParser, *, visibility: bool) -> None:
    g = ap.add_argument_group("pipeline parameters (defaults match src/main.py)")
    g.add_argument("--resolution", type=float, default=BEV_RESOLUTION)
    g.add_argument("--min-area", type=int, default=MIN_AREA)
    g.add_argument("--offset", type=float, default=BEV_OFFSET)
    g.add_argument("--yshift", type=float, default=CUBOID_YSHIFT)
    g.add_argument("--segments", type=int, default=EDGE_SEGMENTS,
                   help="Points sampled per cuboid edge when projecting into a camera")
    if visibility:
        g.add_argument("--visible-ratio-thresh", type=float, default=VISIBLE_RATIO_THRESH,
                       help="tau: minimum visible fraction of an object's projected mask")


@dataclass
class Calibration:
    K: np.ndarray
    D: np.ndarray
    xi: float
    extrinsics: Dict[str, np.ndarray]


def load_calibration(split_dir: Path) -> Calibration:
    calib_root = Path(split_dir).absolute().parents[1]
    K, D, xi = load_intrinsics(calib_root / "camera_intrinsics.yml")
    extrinsics = load_extrinsics(calib_root / "camera_positions_for_extrinsics.txt")
    return Calibration(K=K, D=D, xi=xi, extrinsics=extrinsics)


@dataclass
class Frame:
    fid: str
    bev_rgb: np.ndarray
    depth_raw: Optional[np.ndarray]
    obj_masks: List[dict]
    cuboids: List[dict]
    cam_images: Dict[str, Optional[np.ndarray]]


def list_frame_ids(split_dir: Path) -> List[str]:
    stems = [p.stem for p in (Path(split_dir) / "seg" / "bev").glob("*.png")]
    try:
        return sorted(stems, key=int)
    except ValueError:
        return sorted(stems)


def load_bev_camera_height(cfg_path: Path) -> float:
    if not cfg_path.exists():
        return DEFAULT_BEV_CAMERA_HEIGHT
    try:
        return load_camera_bev_height(str(cfg_path))
    except ValueError:
        return DEFAULT_BEV_CAMERA_HEIGHT


def load_frame(split_dir: Path, fid: str, args: argparse.Namespace) -> Frame:
    split_dir = Path(split_dir)
    bev_path = split_dir / "seg" / "bev" / f"{fid}.png"
    if not bev_path.exists():
        raise FileNotFoundError(bev_path)
    bev_rgb = load_seg(str(bev_path))

    depth_path = split_dir / "depth" / f"{fid}.png"
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH) if depth_path.exists() else None

    obj_masks = segment_objects(bev_rgb, min_area=int(args.min_area))
    cuboids: List[dict] = []
    if obj_masks and depth_raw is not None:
        bev_cam_h = load_bev_camera_height(split_dir / "cameraconfig" / f"{fid}.txt")
        try:
            depth = load_depth(str(depth_path))
        except FileNotFoundError:
            depth = None
        if depth is not None:
            cuboids = build_cuboids_from_2d_boxes(
                boxes_2d=get_2d_bounding_boxes(obj_masks),
                height_map=compute_height_map(depth, bev_cam_h),
                resolution=float(args.resolution),
                offset=float(args.offset),
                yshift=float(args.yshift),
            )

    cam_images = {}
    for view in CAM_NAME_MAP:
        p = split_dir / "rgb" / view / f"{fid}.png"
        cam_images[view] = cv2.imread(str(p)) if p.exists() else None

    return Frame(fid, bev_rgb, depth_raw, obj_masks, cuboids, cam_images)


@dataclass
class VisibilityResult:
    bev_visible_rgb: np.ndarray
    visible_by_cam: Dict[str, Dict[int, bool]]
    visible_any: Dict[int, bool]
    masks_by_cam: Dict[str, Dict[int, np.ndarray]]
    object_ids: List[int]


def run_visibility(frame: Frame, calib: Calibration, args: argparse.Namespace) -> VisibilityResult:
    if not frame.cuboids:
        return VisibilityResult(frame.bev_rgb, {}, {}, {}, [])
    bev_visible, visible_by_cam, visible_any, masks_by_cam = compute_visible_bev_and_flags(
        bev_seg_rgb=frame.bev_rgb,
        obj_masks=frame.obj_masks,
        cuboids=frame.cuboids,
        cam_images=frame.cam_images,
        extrinsics=calib.extrinsics,
        K=calib.K,
        D=calib.D,
        xi=calib.xi,
        cam_name_map=CAM_NAME_MAP,
        visible_ratio_thresh=float(args.visible_ratio_thresh),
        segments=int(args.segments),
        resolution=float(args.resolution),
        offset=float(args.offset),
        return_masks=True,
    )
    object_ids = [int(c.get("object_id", -1)) for c in frame.cuboids]
    return VisibilityResult(bev_visible, visible_by_cam, visible_any, masks_by_cam, object_ids)


def rotate_180(img: np.ndarray, view: str) -> np.ndarray:
    if view in ("front", "rear"):
        return cv2.flip(img, -1)
    return img


def cuboid_color_bgr(cuboid: dict) -> Tuple[int, int, int]:
    r, g, b = cuboid.get("color", (1.0, 1.0, 0.0))
    return int(b * 255), int(g * 255), int(r * 255)


def depth_to_bgr(depth_raw: Optional[np.ndarray], shape=BEV_SHAPE) -> np.ndarray:
    if depth_raw is None:
        return np.zeros((*shape, 3), np.uint8)
    d = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)


def labeled_panel(img: Optional[np.ndarray], title: str, size: Tuple[int, int]) -> np.ndarray:
    w, h = size
    out = np.zeros((h, w, 3), np.uint8) if img is None else cv2.resize(img, (w, h))
    cv2.putText(out, title, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def grid_2x3(panels: List[Tuple[str, Optional[np.ndarray]]], size: Tuple[int, int]) -> np.ndarray:
    tiles = [labeled_panel(img, title, size) for title, img in panels]
    return cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:6])])


def show_or_save(img_bgr: np.ndarray, save: Optional[Path], window: str) -> None:
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(save), img_bgr):
            raise IOError(f"Cannot write {save}")
        print(f"Saved {save}")
    else:
        cv2.imshow(window, img_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


class VideoSink:

    def __init__(self, path: Path, fps: int):
        self.path, self.fps, self.writer = Path(path), int(fps), None

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame_bgr.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"Cannot open video writer for {self.path}")
        self.writer.write(frame_bgr)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            print(f"Video saved to {self.path}")
