import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import open3d as o3d

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.annotation import (
        build_cuboids_from_2d_boxes,
        compute_height_map,
        get_2d_bounding_boxes,
        load_depth,
        load_seg,
        segment_objects,
    )
    from utils.bbox3d import CUBOID_LINES
    from utils.camera import load_camera_bev_height, load_extrinsics
    from utils.constants import BEV_OFFSET, BEV_RESOLUTION, CAM_NAME_MAP, CUBOID_YSHIFT, MIN_AREA
else:
    from .annotation import (
        build_cuboids_from_2d_boxes,
        compute_height_map,
        get_2d_bounding_boxes,
        load_depth,
        load_seg,
        segment_objects,
    )
    from .bbox3d import CUBOID_LINES
    from .camera import load_camera_bev_height, load_extrinsics
    from .constants import BEV_OFFSET, BEV_RESOLUTION, CAM_NAME_MAP, CUBOID_YSHIFT, MIN_AREA

CAMERA_COLORS = {
    CAM_NAME_MAP["front"]: [1, 0, 0],
    CAM_NAME_MAP["left"]: [0, 1, 0],
    CAM_NAME_MAP["right"]: [0, 0, 1],
    CAM_NAME_MAP["rear"]: [1, 1, 0],
}


def cuboid_to_bev_obb(corners: np.ndarray) -> Dict:
    corners = np.asarray(corners, dtype=np.float64)
    center = corners.mean(axis=0)
    dx, dy, dz = (corners.max(axis=0) - corners.min(axis=0)).tolist()

    xz = corners[:, [0, 2]] - corners[:, [0, 2]].mean(axis=0)
    _, _, vh = np.linalg.svd(xz, full_matrices=False)
    yaw = float(np.arctan2(vh[0][1], vh[0][0]))

    return {"center": center.tolist(), "size": [dx, dy, dz], "yaw": yaw}


def build_bev_3d_annotation(cuboids: List[Dict], frame_id: int) -> Dict:
    objects = [
        {
            "frame": int(frame_id),
            "local_id": int(c["local_id"]),
            "label": c.get("color"),
            "obb": cuboid_to_bev_obb(c["corners"]),
            "meta": {"h_max": float(c.get("h_max", 0.0)), "final_h": float(c.get("final_h", 0.0))},
        }
        for c in cuboids
    ]
    return {"frame": int(frame_id), "num_objects": len(objects), "objects": objects}


def unity_to_open3d(points: np.ndarray) -> np.ndarray:
    pts = np.array(points, dtype=np.float64)
    pts[..., 2] *= -1.0
    return pts


def build_cuboid(corners: np.ndarray, color=(1.0, 1.0, 0.0)) -> o3d.geometry.LineSet:
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners.astype(np.float64))
    ls.lines = o3d.utility.Vector2iVector(CUBOID_LINES)
    ls.colors = o3d.utility.Vector3dVector([color for _ in CUBOID_LINES])
    return ls


def create_camera_visuals(extrinsic_matrix, color=(1, 0, 0), size=1.0) -> List[o3d.geometry.Geometry]:
    try:
        cam_pose = np.linalg.inv(extrinsic_matrix)
    except np.linalg.LinAlgError:
        return []

    w, h, z = size * 0.8, size * 0.6, size
    points_cam = np.array([[0, 0, 0], [-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]])
    points_world = unity_to_open3d((cam_pose @ np.hstack([points_cam, np.ones((5, 1))]).T).T[:, :3])

    frustum = o3d.geometry.LineSet()
    frustum.points = o3d.utility.Vector3dVector(points_world)
    frustum.lines = o3d.utility.Vector2iVector(
        [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    )
    frustum.paint_uniform_color(list(color))

    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.05 * size, cone_radius=0.15 * size,
        cylinder_height=1.0 * size, cone_height=0.3 * size,
    )
    arrow.paint_uniform_color(list(color))
    arrow.transform(cam_pose)
    arrow.vertices = o3d.utility.Vector3dVector(unity_to_open3d(np.asarray(arrow.vertices)))

    return [frustum, arrow]


def load_camera_geometries(extrinsics_path: Path) -> List[o3d.geometry.Geometry]:
    if not extrinsics_path.exists():
        return []
    extrinsics = load_extrinsics(extrinsics_path)
    geoms: List[o3d.geometry.Geometry] = []
    for cam_name, color in CAMERA_COLORS.items():
        if cam_name in extrinsics:
            geoms.extend(create_camera_visuals(extrinsics[cam_name], color=color))
    return geoms


def visualize_annotation(annotation: Dict, camera_geoms: Optional[List[o3d.geometry.Geometry]] = None):
    geoms: List[o3d.geometry.Geometry] = [
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0, origin=[0, 0, 0])
    ]

    for obj in annotation["objects"]:
        obb = obj["obb"]
        yaw = -float(obb["yaw"])
        R = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
        )
        box = o3d.geometry.OrientedBoundingBox(
            unity_to_open3d(obb["center"]), R, np.array(obb["size"], dtype=np.float64)
        )
        box.color = [0.5, 1.0, 0.0]
        geoms.append(box)

    geoms.extend(camera_geoms or [])
    o3d.visualization.draw_geometries(geoms, window_name="BEV 3D Annotation", width=1280, height=720)


def draw_3d_cuboids_with_pcd(pcd, cuboids: List[Dict]):
    geoms = [pcd] + [c.get("lineset") or build_cuboid(c["corners"]) for c in cuboids]
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0]))
    o3d.visualization.draw_geometries(geoms)


def parse_args():
    ap = argparse.ArgumentParser(description="Lift one FB-SSEM BEV frame to 3D cuboids and inspect them.")
    ap.add_argument("--dataset-root", required=True, help="split folder, e.g. FB-SSEM/images0/train")
    ap.add_argument("--id", required=True, help="frame id (file stem)")
    ap.add_argument("--resolution", type=float, default=BEV_RESOLUTION)
    ap.add_argument("--min-area", type=int, default=MIN_AREA)
    ap.add_argument("--offset", type=float, default=BEV_OFFSET)
    ap.add_argument("--yshift", type=float, default=CUBOID_YSHIFT)
    ap.add_argument("--vis", action="store_true", help="open an Open3D window")
    ap.add_argument("--vis-cam", action="store_true", help="also draw the camera rig")
    ap.add_argument("--dump-json", action="store_true", help="print the annotation as JSON")
    return ap.parse_args()


def main():
    args = parse_args()
    root = Path(args.dataset_root)

    seg = load_seg(root / "seg" / "bev" / f"{args.id}.png")
    depth = load_depth(root / "depth" / f"{args.id}.png")
    bev_cam_height = load_camera_bev_height(root / "cameraconfig" / f"{args.id}.txt")

    cuboids = build_cuboids_from_2d_boxes(
        get_2d_bounding_boxes(segment_objects(seg, min_area=args.min_area)),
        compute_height_map(depth, bev_cam_height),
        resolution=args.resolution,
        offset=args.offset,
        yshift=args.yshift,
    )
    annotation = build_bev_3d_annotation(cuboids, frame_id=int(args.id))

    if args.dump_json:
        print(json.dumps(annotation, indent=2))

    if args.vis:
        extrinsics_path = root.parents[1] / "camera_positions_for_extrinsics.txt"
        visualize_annotation(annotation, load_camera_geometries(extrinsics_path) if args.vis_cam else [])


if __name__ == "__main__":
    main()
