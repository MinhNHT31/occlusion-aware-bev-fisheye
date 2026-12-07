from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from .constants import (
    BEV_FOV_MASK_PATH,
    BEV_OFFSET,
    BEV_RESOLUTION,
    BEV_SHAPE,
    CAMERA_MASK_DIR,
    CUBOID_EDGES,
    EDGE_SEGMENTS,
    EGO_ID,
    MIN_FOV_CORNERS,
    MIN_VALID_POINTS,
    VISIBLE_RATIO_THRESH,
)
from .projects import cam2image

EDGES = list(CUBOID_EDGES)
_EDGE_START = np.array([s for s, _ in CUBOID_EDGES])
_EDGE_END = np.array([e for _, e in CUBOID_EDGES])

_BEV_FOV_CHANNEL = {
    "front": (0, 0),
    "left": (1, 2),
    "rear": (2, 1),
    "right": (3, 2),
}


@dataclass
class WorldObject:
    object_id: int
    corners_world: np.ndarray
    center_world: np.ndarray
    corners_bev: np.ndarray
    bev_mask: np.ndarray
    source: Optional[Dict[str, Any]] = None


@dataclass
class CameraObject:
    object_id: int
    corners_world: np.ndarray
    corners_cam: np.ndarray


@dataclass
class VisibilityConfig:
    visible_ratio_thresh: float = VISIBLE_RATIO_THRESH
    segments: int = EDGE_SEGMENTS
    min_valid_points: int = MIN_VALID_POINTS
    ego_id: int = EGO_ID
    min_fov_corners: int = MIN_FOV_CORNERS
    resolution: float = BEV_RESOLUTION
    offset: float = BEV_OFFSET


@dataclass
class CameraContext:
    view: str
    extrinsic_w2c: np.ndarray
    image_shape: Tuple[int, int]
    cam_mask: Optional[np.ndarray]
    objects: List[CameraObject]


def world_to_bev(
    X: float,
    Z: float,
    resolution: float = BEV_RESOLUTION,
    offset: float = BEV_OFFSET,
) -> Tuple[int, int]:
    H, W = BEV_SHAPE
    u = int(X / resolution + W / 2.0)
    v = int(H / 2.0 - (Z / resolution - offset))
    return u, v


def corners_world_to_bev(
    corners_world: np.ndarray,
    resolution: float = BEV_RESOLUTION,
    offset: float = BEV_OFFSET,
) -> np.ndarray:
    bottom = np.asarray(corners_world, dtype=np.float64).reshape(8, 3)[:4]
    return np.asarray(
        [world_to_bev(float(X), float(Z), resolution, offset) for X, _, Z in bottom],
        dtype=np.int32,
    )


def assign_ego_id_once(world_objects: List[WorldObject], ego_id: int) -> None:
    if not world_objects:
        return

    ego_obj = min(world_objects, key=lambda o: float(np.linalg.norm(o.center_world)))
    if ego_obj.object_id == ego_id:
        return

    occupied = {o.object_id for o in world_objects}
    if ego_id in occupied:
        for o in world_objects:
            if o.object_id == ego_id and o is not ego_obj:
                new_id = 1
                while new_id in occupied:
                    new_id += 1
                o.object_id = new_id
                break

    ego_obj.object_id = ego_id


def gate_by_bev_fov_corners(
    corners_bev: np.ndarray,
    fov_mask: Optional[np.ndarray],
    *,
    min_inside: int,
) -> bool:
    if fov_mask is None:
        return True

    H, W = fov_mask.shape
    inside = sum(
        1 for u, v in corners_bev if 0 <= v < H and 0 <= u < W and fov_mask[v, u]
    )
    return inside >= min_inside


@lru_cache(maxsize=None)
def _load_camera_mask_cached(view: str) -> Optional[np.ndarray]:
    path = CAMERA_MASK_DIR / f"{view}.npy"
    if not path.exists():
        return None
    mask = np.load(path).astype(bool)
    mask.setflags(write=False)
    return mask


@lru_cache(maxsize=1)
def _load_bev_fov_array() -> Optional[np.ndarray]:
    if not BEV_FOV_MASK_PATH.exists():
        return None
    return np.load(BEV_FOV_MASK_PATH)


@lru_cache(maxsize=None)
def _load_fov_mask_cached(view: str) -> Optional[np.ndarray]:
    bev = _load_bev_fov_array()
    if bev is None or view not in _BEV_FOV_CHANNEL:
        return None
    cam_idx, channel = _BEV_FOV_CHANNEL[view]
    mask = bev[cam_idx, 0, :, channel].reshape(BEV_SHAPE).astype(bool)
    mask.setflags(write=False)
    return mask


def load_camera_visibility_mask(view: str) -> Optional[np.ndarray]:
    return _load_camera_mask_cached(view)


def load_fov_mask(view: str) -> Optional[np.ndarray]:
    return _load_fov_mask_cached(view)


def build_world_objects(
    obj_masks: List[Dict[str, Any]],
    cuboids: List[Dict[str, Any]],
    resolution: float = BEV_RESOLUTION,
    offset: float = BEV_OFFSET,
) -> List[WorldObject]:
    objs: List[WorldObject] = []
    for i, cuboid in enumerate(cuboids):
        if "mask" in cuboid:
            bev_mask = cuboid["mask"]
        elif i < len(obj_masks):
            bev_mask = obj_masks[i]["mask"]
        else:
            break

        corners = np.asarray(cuboid["corners"], dtype=np.float64).reshape(8, 3)
        objs.append(
            WorldObject(
                object_id=int(cuboid.get("local_id", i)),
                corners_world=corners,
                center_world=corners.mean(axis=0),
                corners_bev=corners_world_to_bev(corners, resolution, offset),
                bev_mask=bev_mask,
                source=cuboid,
            )
        )
    return objs


def build_camera_contexts(
    world_objects: List[WorldObject],
    cam_images: Mapping[str, Optional[np.ndarray]],
    extrinsics: Mapping[str, np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
    xi: float,
    cam_name_map: Mapping[str, str],
    cfg: VisibilityConfig,
) -> List[CameraContext]:
    cameras: List[CameraContext] = []

    for view, cam_key in cam_name_map.items():
        img = cam_images.get(view)
        if img is None or cam_key not in extrinsics:
            continue

        H, W = img.shape[:2]
        extrinsic = extrinsics[cam_key]
        cam_mask = load_camera_visibility_mask(view)
        if cam_mask is None:
            cam_mask = np.ones((H, W), dtype=bool)
        fov_mask = load_fov_mask(view)

        cam_objects: List[CameraObject] = []
        for obj in world_objects:
            if obj.object_id != cfg.ego_id and not gate_by_bev_fov_corners(
                obj.corners_bev, fov_mask, min_inside=cfg.min_fov_corners
            ):
                continue

            pts_h = np.hstack([obj.corners_world, np.ones((8, 1))])
            corners_cam = (extrinsic @ pts_h.T).T[:, :3]
            cam_objects.append(
                CameraObject(
                    object_id=obj.object_id,
                    corners_world=obj.corners_world,
                    corners_cam=corners_cam,
                )
            )

        cameras.append(
            CameraContext(
                view=view,
                extrinsic_w2c=extrinsic,
                image_shape=(H, W),
                cam_mask=cam_mask,
                objects=cam_objects,
            )
        )

    return cameras


def project_cuboid_to_mask(
    corners_world: np.ndarray,
    extrinsic_w2c: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    xi: float,
    image_shape: Tuple[int, int],
    *,
    segments: int,
    min_valid_points: int,
    cam_mask: Optional[np.ndarray],
) -> np.ndarray:
    H, W = image_shape
    corners_world = np.asarray(corners_world, dtype=np.float64)
    starts = corners_world[_EDGE_START]
    ends = corners_world[_EDGE_END]
    t = np.linspace(0, 1, segments).reshape(1, -1, 1)
    edge_points = (starts[:, None, :] + (ends - starts)[:, None, :] * t).reshape(-1, 3)

    uv, valid = cam2image(edge_points, extrinsic_w2c, K, D, xi)
    pts2d = uv[np.asarray(valid, bool)]
    pts2d = pts2d[(pts2d[:, 0] >= 0) & (pts2d[:, 0] < W) & (pts2d[:, 1] >= 0) & (pts2d[:, 1] < H)]

    if pts2d.shape[0] == 0 or pts2d.shape[0] < min_valid_points:
        return np.zeros((H, W), bool)

    hull = cv2.convexHull(np.round(pts2d).astype(np.int32))
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)

    out = mask.astype(bool)
    if cam_mask is not None:
        out &= cam_mask
    return out


class VisibilityEngine:
    def __init__(self, K, D, xi, cfg: VisibilityConfig):
        self.K = K
        self.D = D
        self.xi = xi
        self.cfg = cfg

    @staticmethod
    def _sort_near_to_far(objs: List[CameraObject]) -> List[CameraObject]:
        return sorted(objs, key=lambda o: np.linalg.norm(o.corners_cam.mean(axis=0)))

    def visibility_one_camera(self, cam: CameraContext, return_masks: bool = False):
        H, W = cam.image_shape
        occupied = np.zeros((H, W), dtype=bool)
        ratio_by_id: Dict[int, float] = {}
        mask_by_id: Optional[Dict[int, np.ndarray]] = {} if return_masks else None

        for o in self._sort_near_to_far(cam.objects):
            oid = o.object_id
            if oid == self.cfg.ego_id:
                ratio_by_id[oid] = 1.0
                continue

            mask = project_cuboid_to_mask(
                o.corners_world,
                cam.extrinsic_w2c,
                self.K, self.D, self.xi,
                cam.image_shape,
                segments=self.cfg.segments,
                min_valid_points=self.cfg.min_valid_points,
                cam_mask=cam.cam_mask,
            )
            if return_masks:
                mask_by_id[oid] = mask

            total_px = int(mask.sum())
            if total_px == 0:
                ratio_by_id[oid] = 0.0
                continue

            visible_px = int((mask & ~occupied).sum())
            ratio_by_id[oid] = visible_px / total_px
            occupied |= mask

        if return_masks:
            return ratio_by_id, mask_by_id
        return ratio_by_id


def compute_visible_bev_and_flags(
    bev_seg_rgb,
    obj_masks,
    cuboids,
    cam_images,
    extrinsics,
    K, D, xi,
    cam_name_map,
    visible_ratio_thresh=VISIBLE_RATIO_THRESH,
    min_pixels=None,
    ego_id=EGO_ID,
    segments=EDGE_SEGMENTS,
    return_masks=False,
    resolution=BEV_RESOLUTION,
    offset=BEV_OFFSET,
):
    if min_pixels is not None:
        warnings.warn(
            "min_pixels has no effect and will be removed",
            DeprecationWarning,
            stacklevel=2,
        )

    cfg = VisibilityConfig(
        visible_ratio_thresh=visible_ratio_thresh,
        ego_id=ego_id,
        segments=segments,
        resolution=resolution,
        offset=offset,
    )

    world_objects = build_world_objects(obj_masks, cuboids, resolution, offset)
    assign_ego_id_once(world_objects, cfg.ego_id)
    for obj in world_objects:
        if obj.source is not None:
            obj.source["object_id"] = obj.object_id

    cameras = build_camera_contexts(
        world_objects, cam_images, extrinsics, K, D, xi, cam_name_map, cfg
    )
    engine = VisibilityEngine(K, D, xi, cfg)

    visible_by_cam: Dict[str, Dict[int, bool]] = {}
    visible_any: Dict[int, bool] = {o.object_id: False for o in world_objects}
    masks_by_cam: Optional[Dict[str, Dict[int, np.ndarray]]] = {} if return_masks else None

    for cam in cameras:
        if return_masks:
            ratio_by_id, mask_by_id = engine.visibility_one_camera(cam, return_masks=True)
            masks_by_cam[cam.view] = mask_by_id
        else:
            ratio_by_id = engine.visibility_one_camera(cam)

        cam_visible = {oid: ratio >= cfg.visible_ratio_thresh for oid, ratio in ratio_by_id.items()}
        for oid, is_visible in cam_visible.items():
            if is_visible:
                visible_any[oid] = True
        visible_by_cam[cam.view] = cam_visible

    bev_out = bev_seg_rgb.copy()
    for obj in world_objects:
        if not visible_any.get(obj.object_id, False):
            bev_out[obj.bev_mask.astype(bool)] = 0

    if return_masks:
        return bev_out, visible_by_cam, visible_any, masks_by_cam
    return bev_out, visible_by_cam, visible_any
