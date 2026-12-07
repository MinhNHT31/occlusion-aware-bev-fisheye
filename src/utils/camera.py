import csv
from pathlib import Path
from typing import Dict, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]

_UNITY_TO_OPENCV = np.diag([1, -1, 1])


def get_extrinsics(config_dict) -> Tuple[np.ndarray, np.ndarray]:
    pos = np.array(config_dict["pos"])
    rot = np.array(config_dict["rot"])
    rx, ry, rz = np.deg2rad([rot[0], rot[1], rot[2]])

    Rx_m = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)],
    ])
    Ry_m = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    Rz_m = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1],
    ])

    R_view = (Ry_m @ Rx_m @ Rz_m).T
    t_view = -R_view @ pos.reshape(3, 1)
    return R_view, t_view


def unity2opencv(extrinsic_unity: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    R_u, t_u = extrinsic_unity
    extrinsic_cv = np.eye(4)
    extrinsic_cv[:3, :3] = _UNITY_TO_OPENCV @ R_u
    extrinsic_cv[:3, 3] = (_UNITY_TO_OPENCV @ t_u).flatten()
    return extrinsic_cv


def _get_float(row: Dict[str, str], key: str) -> float:
    val = (row.get(key) or "").strip()
    if not val:
        raise ValueError(f"Empty value for {key}")
    return float(val)


def _get_rotation(row: Dict[str, str], axis: str) -> float:
    key = f"rot_{axis}" if f"rot_{axis}" in row else f"rota_{axis}"
    return _get_float(row, key)


def load_extrinsics(path: PathLike) -> Dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Camera config not found: {path}")

    extrinsics: Dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        for row_idx, row in enumerate(reader):
            if not row:
                continue

            cam_name = (row.get("cam_name") or "").strip()
            if not cam_name or cam_name.startswith("#"):
                continue

            try:
                pos = [_get_float(row, k) for k in ("posi_x", "posi_y", "posi_z")]
                rot = [_get_rotation(row, a) for a in ("x", "y", "z")]
            except ValueError as exc:
                print(f"[Warn] Skipping invalid row {row_idx} in {path}: {exc}")
                continue

            extrinsics[cam_name] = unity2opencv(get_extrinsics({"pos": pos, "rot": rot}))

    return extrinsics


def load_intrinsics(path: PathLike) -> Tuple[np.ndarray, np.ndarray, float]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Intrinsics file not found: {path}")

    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K = fs.getNode("K").mat()
    D = fs.getNode("D").mat().flatten()
    xi_node = fs.getNode("xi")
    xi = xi_node.real() if xi_node.isReal() else xi_node.mat()[0][0]
    fs.release()
    return K, D, xi


def load_camera_bev_height(path: PathLike) -> float:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Camera config not found: {path}")

    with path.open(newline="") as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            if (row.get("cam_name") or "").strip() == "BEVCamera":
                try:
                    return float((row["posi_y"] or "").strip())
                except Exception as exc:
                    raise ValueError(f"Invalid posi_y value in {path}: {exc}") from exc

    raise ValueError(f"BEVCamera not found in {path}")
