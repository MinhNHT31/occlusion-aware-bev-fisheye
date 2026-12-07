from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BEV_SHAPE = (600, 600)
BEV_RESOLUTION = 100 / (6 * 400)
BEV_OFFSET = 33.0

MIN_AREA = 50
CUBOID_YSHIFT = -0.377
DEFAULT_BEV_CAMERA_HEIGHT = 10.0

VISIBLE_RATIO_THRESH = 0.33
EDGE_SEGMENTS = 200
MIN_VALID_POINTS = 10
MIN_FOV_CORNERS = 2
EGO_ID = 100

CAM_NAME_MAP = {
    "front": "Main Camera-front",
    "left": "Main Camera-left",
    "right": "Main Camera-right",
    "rear": "Main Camera-rear",
}
VIEWS = tuple(CAM_NAME_MAP)

CAMERA_MASK_DIR = PROJECT_ROOT / "masks" / "forward_looking_camera_model" / "masks"
BEV_FOV_MASK_PATH = PROJECT_ROOT / "masks" / "unity_data" / "bev_mask.npy"

CUBOID_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
