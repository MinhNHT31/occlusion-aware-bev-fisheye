from typing import Dict, List, Tuple

import cv2
import numpy as np


def _normalize_rect(rect: Tuple[Tuple[float, float], Tuple[float, float], float]):
    (cx, cy), (w, l), angle = rect
    if w < l:
        w, l = l, w
        angle += 90.0
    angle = ((angle + 180.0) % 360.0) - 180.0
    return (cx, cy), (w, l), angle


def compute_2d_boxes(obj_masks: List[np.ndarray]) -> List[Dict]:
    results: List[Dict] = []
    for obj in obj_masks:
        contours, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)

        (cx, cy), (w, l), angle = _normalize_rect(cv2.minAreaRect(cnt))
        box_pts = cv2.boxPoints(((cx, cy), (w, l), angle))

        results.append(
            {
                "mask": obj.copy(),
                "obb": {
                    "center": (float(cx), float(cy)),
                    "size": (float(w), float(l)),
                    "angle": float(-angle),
                    "corners": box_pts.astype(np.float32),
                },
            }
        )
    return results
