import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main as pipeline
from utils.annotation import (
    build_cuboids_from_2d_boxes,
    compute_height_map,
    get_2d_bounding_boxes,
    segment_objects,
)
from utils.camera import load_extrinsics, load_intrinsics
from utils.constants import BEV_SHAPE, CAM_NAME_MAP, EGO_ID
from utils.projects import cam2image
from utils.visibility import (
    VisibilityConfig,
    VisibilityEngine,
    WorldObject,
    assign_ego_id_once,
    build_camera_contexts,
    build_world_objects,
    compute_visible_bev_and_flags,
    gate_by_bev_fov_corners,
    world_to_bev,
)

PINHOLE_K = np.array([[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]])
NO_DISTORTION = np.zeros(4)


def box_corners(x0, x1, y0, y1, z0, z1):
    bottom = [[x1, y0, z1], [x1, y0, z0], [x0, y0, z0], [x0, y0, z1]]
    top = [[x, y1, z] for x, _, z in bottom]
    return np.array(bottom + top, dtype=np.float64)


def synthetic_bev(rects):
    seg = np.zeros((*BEV_SHAPE, 3), np.uint8)
    for (r0, r1, c0, c1), color in rects:
        seg[r0:r1, c0:c1] = color
    return seg


class GeometryTests(unittest.TestCase):
    def test_world_origin_maps_to_ego_axle_pixel(self):
        self.assertEqual(world_to_bev(0.0, 0.0), (300, 333))

    def test_cam2image_projects_optical_axis_to_principal_point(self):
        uv, valid = cam2image(np.array([[0.0, 0.0, 5.0]]), np.eye(4), PINHOLE_K, NO_DISTORTION, 0.0)
        np.testing.assert_allclose(uv, [[100.0, 100.0]])
        self.assertTrue(valid.all())

    def test_cam2image_handles_empty_input(self):
        uv, valid = cam2image(np.zeros((0, 3)), np.eye(4), PINHOLE_K, NO_DISTORTION, 0.0)
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(valid.shape, (0,))

    def test_fov_gate_counts_corners_inside_mask(self):
        fov = np.zeros((10, 10), bool)
        fov[:, :5] = True
        corners = np.array([[1, 1], [2, 2], [7, 7], [8, 8]])
        self.assertTrue(gate_by_bev_fov_corners(corners, fov, min_inside=2))
        self.assertFalse(gate_by_bev_fov_corners(corners, fov, min_inside=3))
        self.assertTrue(gate_by_bev_fov_corners(corners, None, min_inside=4))

    def test_fov_gate_ignores_out_of_bounds_corners(self):
        fov = np.ones((10, 10), bool)
        corners = np.array([[-1, 0], [0, 50], [3, 3], [4, 4]])
        self.assertTrue(gate_by_bev_fov_corners(corners, fov, min_inside=2))
        self.assertFalse(gate_by_bev_fov_corners(corners, fov, min_inside=3))


class EgoAssignmentTests(unittest.TestCase):
    def make(self, oid, center):
        return WorldObject(oid, np.zeros((8, 3)), np.array(center, float), np.zeros((4, 2), int), np.zeros((2, 2)))

    def test_closest_object_becomes_ego(self):
        objs = [self.make(0, [5, 0, 5]), self.make(1, [0.1, 0, 0.1])]
        assign_ego_id_once(objs, EGO_ID)
        self.assertEqual([o.object_id for o in objs], [0, EGO_ID])

    def test_existing_ego_id_is_moved_to_a_free_id(self):
        objs = [self.make(EGO_ID, [9, 0, 9]), self.make(1, [0, 0, 0]), self.make(2, [4, 0, 4])]
        assign_ego_id_once(objs, EGO_ID)
        ids = [o.object_id for o in objs]
        self.assertEqual(ids[1], EGO_ID)
        self.assertEqual(len(set(ids)), 3)


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.near = box_corners(-1, 1, -1, 1, 4, 5)
        self.far_hidden = box_corners(-0.5, 0.5, -0.5, 0.5, 9, 10)
        self.far_side = box_corners(3, 5, -1, 1, 9, 10)
        self.ego = box_corners(-0.01, 0.01, -0.01, 0.01, -0.02, -0.01)

    def run_scene(self, boxes, thresh=0.33):
        cuboids = [{"local_id": i, "corners": c, "mask": np.full((2, 2), i + 1, np.uint8)} for i, c in enumerate(boxes)]
        bev = np.zeros((2, 2, 3), np.uint8)
        return compute_visible_bev_and_flags(
            bev_seg_rgb=bev,
            obj_masks=[],
            cuboids=cuboids,
            cam_images={"synthetic": np.zeros((200, 200, 3), np.uint8)},
            extrinsics={"cam": np.eye(4)},
            K=PINHOLE_K,
            D=NO_DISTORTION,
            xi=0.0,
            cam_name_map={"synthetic": "cam"},
            visible_ratio_thresh=thresh,
            return_masks=True,
        ), cuboids

    def test_object_behind_larger_object_is_hidden(self):
        (bev, by_cam, any_vis, masks), _ = self.run_scene([self.ego, self.near, self.far_hidden])
        self.assertTrue(any_vis[1])
        self.assertFalse(any_vis[2])
        self.assertTrue(masks["synthetic"][2].any())

    def test_object_beside_obstacle_stays_visible(self):
        (_, _, any_vis, _), _ = self.run_scene([self.ego, self.near, self.far_side])
        self.assertTrue(any_vis[2])

    def test_threshold_zero_keeps_everything_with_pixels(self):
        (_, _, any_vis, _), _ = self.run_scene([self.ego, self.near, self.far_hidden], thresh=0.0)
        self.assertTrue(all(any_vis.values()))

    def test_ego_is_always_visible_and_written_back(self):
        (_, by_cam, any_vis, _), cuboids = self.run_scene([self.near, self.ego])
        self.assertTrue(any_vis[EGO_ID])
        self.assertEqual(cuboids[1]["object_id"], EGO_ID)
        self.assertEqual(cuboids[0]["object_id"], 0)

    def test_order_of_input_does_not_change_decision(self):
        (_, _, a, _), _ = self.run_scene([self.ego, self.near, self.far_hidden])
        (_, _, b, _), _ = self.run_scene([self.ego, self.far_hidden, self.near])
        self.assertEqual(a[EGO_ID], b[EGO_ID])
        self.assertEqual((a[1], a[2]), (b[2], b[1]))

    def test_min_pixels_is_deprecated(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compute_visible_bev_and_flags(
                np.zeros((2, 2, 3), np.uint8), [], [], {}, {}, PINHOLE_K, NO_DISTORTION, 0.0, {}, min_pixels=20
            )
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))


class AnnotationTests(unittest.TestCase):
    def test_segment_box_cuboid_chain_keeps_masks_aligned(self):
        seg = synthetic_bev([((100, 140, 280, 320), (0, 0, 255)), ((400, 420, 50, 120), (255, 0, 0)), ((10, 12, 10, 12), (0, 255, 0))])
        objs = segment_objects(seg, min_area=50)
        self.assertEqual(len(objs), 2)
        boxes = get_2d_bounding_boxes(objs)
        cuboids = build_cuboids_from_2d_boxes(boxes, compute_height_map(np.full(BEV_SHAPE, 0.5, np.float32), 10.0), 1 / 24)
        self.assertEqual([c["local_id"] for c in cuboids], [0, 1])
        for obj, cub in zip(objs, cuboids):
            np.testing.assert_array_equal(obj["mask"], cub["mask"])
            self.assertEqual(obj["label"], cub["label"])
            self.assertEqual(cub["corners"].shape, (8, 3))
        world = build_world_objects(objs, cuboids)
        self.assertEqual(len(world), 2)

    def test_height_map_suppresses_low_values(self):
        h = compute_height_map(np.array([[1.0, 0.0, 0.95]], np.float32), 9.0)
        np.testing.assert_allclose(h, [[0.0, 1.0, 0.0]], atol=1e-6)


class CalibrationTests(unittest.TestCase):
    def test_shipped_calibration_loads(self):
        K, D, xi = load_intrinsics(ROOT / "data" / "camera_intrinsics.yml")
        self.assertEqual(K.shape, (3, 3))
        ext = load_extrinsics(ROOT / "data" / "camera_positions_for_extrinsics.txt")
        for name in CAM_NAME_MAP.values():
            self.assertIn(name, ext)
            np.testing.assert_allclose(ext[name][:3, :3] @ ext[name][:3, :3].T, np.eye(3), atol=1e-9)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for name in ("camera_intrinsics.yml", "camera_positions_for_extrinsics.txt"):
            shutil.copy(ROOT / "data" / name, self.tmp / name)
        split = self.tmp / "images0" / "train"
        seg = synthetic_bev([
            ((300, 370, 285, 315), (0, 0, 255)),
            ((150, 190, 150, 175), (255, 0, 0)),
            ((150, 190, 420, 445), (255, 0, 0)),
            ((60, 100, 290, 310), (0, 255, 0)),
        ])
        depth = np.full(BEV_SHAPE, 200, np.uint8)
        depth[seg.any(axis=2)] = 120
        (split / "seg" / "bev").mkdir(parents=True)
        (split / "depth").mkdir(parents=True)
        cv2.imwrite(str(split / "seg" / "bev" / "0.png"), cv2.cvtColor(seg, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(split / "depth" / "0.png"), depth)
        cv2.imwrite(str(split / "seg" / "bev" / "1.png"), np.zeros((*BEV_SHAPE, 3), np.uint8))
        for view in CAM_NAME_MAP:
            (split / "rgb" / view).mkdir(parents=True)
            for sid in ("0", "1"):
                cv2.imwrite(str(split / "rgb" / view / f"{sid}.png"), np.zeros((1080, 1280, 3), np.uint8))
        self.split = split
        self.seg = seg

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_cli_writes_filtered_labels(self):
        code = pipeline.main(["--dataset-root", str(self.tmp), "--num-workers", "1"])
        self.assertEqual(code, 0)
        out = cv2.cvtColor(cv2.imread(str(self.split / "seg" / "bev_visible" / "0.png")), cv2.COLOR_BGR2RGB)
        self.assertEqual(out.shape, self.seg.shape)
        changed = (out != self.seg).any(axis=2)
        self.assertFalse(out[changed].any())
        np.testing.assert_array_equal(out[300:370, 285:315], self.seg[300:370, 285:315])
        empty = cv2.imread(str(self.split / "seg" / "bev_visible" / "1.png"))
        self.assertFalse(empty.any())

    def test_skip_existing_leaves_outputs_untouched(self):
        pipeline.main(["--dataset-root", str(self.tmp), "--num-workers", "1"])
        target = self.split / "seg" / "bev_visible" / "0.png"
        cv2.imwrite(str(target), np.full((*BEV_SHAPE, 3), 7, np.uint8))
        pipeline.main(["--dataset-root", str(self.tmp), "--num-workers", "1", "--skip-existing"])
        self.assertTrue((cv2.imread(str(target)) == 7).all())

    def test_missing_depth_keeps_original_and_reports(self):
        (self.split / "depth" / "0.png").unlink()
        code = pipeline.main(["--dataset-root", str(self.tmp), "--num-workers", "1"])
        self.assertEqual(code, 1)
        out = cv2.cvtColor(cv2.imread(str(self.split / "seg" / "bev_visible" / "0.png")), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(out, self.seg)

    def test_engine_matches_cli_output(self):
        pipeline.main(["--dataset-root", str(self.tmp), "--num-workers", "1"])
        objs = segment_objects(self.seg)
        cuboids = build_cuboids_from_2d_boxes(
            get_2d_bounding_boxes(objs),
            compute_height_map(cv2.imread(str(self.split / "depth" / "0.png"), cv2.IMREAD_GRAYSCALE) / 255.0, 10.0),
            1 / 24, 33.0, -0.377,
        )
        K, D, xi = load_intrinsics(self.tmp / "camera_intrinsics.yml")
        ext = load_extrinsics(self.tmp / "camera_positions_for_extrinsics.txt")
        imgs = {v: np.zeros((1080, 1280, 3), np.uint8) for v in CAM_NAME_MAP}
        bev, _, _ = compute_visible_bev_and_flags(self.seg, objs, cuboids, imgs, ext, K, D, xi, CAM_NAME_MAP)
        out = cv2.cvtColor(cv2.imread(str(self.split / "seg" / "bev_visible" / "0.png")), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(out, bev)


if __name__ == "__main__":
    unittest.main()
