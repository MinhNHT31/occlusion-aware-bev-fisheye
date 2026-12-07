from typing import Tuple

import numpy as np


def cam2image(
    points: np.ndarray,
    Extrinsic: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    xi: float,
) -> Tuple[np.ndarray, np.ndarray]:
    N = points.shape[0]
    if N == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=bool)

    pts_h = np.hstack([points, np.ones((N, 1))])
    pts_cam = (Extrinsic @ pts_h.T).T

    X = pts_cam[:, 0]
    Y = pts_cam[:, 1]
    Z = pts_cam[:, 2]

    rho = np.sqrt(X * X + Y * Y + Z * Z)
    denom = Z + xi * rho
    denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)

    xu = X / denom
    yu = Y / denom

    r2 = xu * xu + yu * yu
    r4 = r2 * r2

    k1 = D[0] if len(D) > 0 else 0.0
    k2 = D[1] if len(D) > 1 else 0.0

    radial = 1.0 + k1 * r2 + k2 * r4

    xd = xu * radial
    yd = yu * radial

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    uv = np.empty((N, 2), dtype=float)
    uv[:, 0] = fx * xd + cx
    uv[:, 1] = fy * yd + cy
    return uv, np.ones(N, dtype=bool)
