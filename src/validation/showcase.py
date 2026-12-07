from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    EGO_ID,
    Calibration,
    VisibilityResult,
    add_frame_args,
    add_pipeline_args,
    labeled_panel,
    list_frame_ids,
    load_calibration,
    load_frame,
    positive_int,
    run_visibility,
)
from visibility_debug import draw_camera_overlay

CANVAS_W, CANVAS_H = 1920, 1080
BACKGROUND_BGR = (30, 30, 30)
CAM_PANEL = (480, 405)
CAM_ORDER = (("front", "Front"), ("left", "Left"), ("right", "Right"), ("rear", "Rear"))
BEV_SIZE = 600
BEV_TOP = 440
BEV_GAP = (CANVAS_W - 3 * BEV_SIZE) // 4
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GREY = (200, 200, 200)
RED_BGR = (0, 0, 255)
DIM_FACTOR = 0.35
ALPHA = 0.4


def fit_bev(img: np.ndarray) -> np.ndarray:
    if img.shape[:2] == (BEV_SIZE, BEV_SIZE):
        return img
    return cv2.resize(img, (BEV_SIZE, BEV_SIZE), interpolation=cv2.INTER_NEAREST)


def put_centered(canvas: np.ndarray, text: str, center_x: int, y: int, scale: float,
                 color: Tuple[int, int, int], thickness: int) -> None:
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(canvas, text, (center_x - w // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)


def render_camera_row(canvas: np.ndarray, frame, vis: VisibilityResult) -> None:
    for i, (view, title) in enumerate(CAM_ORDER):
        img = frame.cam_images.get(view)
        overlay = None if img is None else draw_camera_overlay(img, view, frame, vis, ALPHA, show_labels=False)
        panel = labeled_panel(overlay, title, CAM_PANEL)
        x = i * CAM_PANEL[0]
        canvas[0:CAM_PANEL[1], x:x + CAM_PANEL[0]] = panel


def render_bev_row(canvas: np.ndarray, frame, vis: VisibilityResult) -> None:
    original = cv2.cvtColor(fit_bev(frame.bev_rgb), cv2.COLOR_RGB2BGR)
    occluded_aware = cv2.cvtColor(fit_bev(vis.bev_visible_rgb), cv2.COLOR_RGB2BGR)
    removed = (original.any(axis=2)) & (~occluded_aware.any(axis=2))
    ghost = (original.astype(np.float32) * DIM_FACTOR).astype(np.uint8)
    ghost[removed] = RED_BGR

    captions = ("FB-SSEM label (original)", "Occlusion-aware label (ours)", "Removed ghost objects")
    panels = (original, occluded_aware, ghost)
    for i, (caption, panel) in enumerate(zip(captions, panels)):
        x = BEV_GAP + i * (BEV_SIZE + BEV_GAP)
        center_x = x + BEV_SIZE // 2
        put_centered(canvas, caption, center_x, 430, 0.9, WHITE, 2)
        canvas[BEV_TOP:BEV_TOP + BEV_SIZE, x:x + BEV_SIZE] = panel


def render_footer(canvas: np.ndarray, fid: str, vis: VisibilityResult) -> None:
    n_obj = sum(1 for oid in vis.object_ids if oid != EGO_ID)
    n_removed = sum(1 for oid in vis.object_ids
                    if oid != EGO_ID and not vis.visible_any.get(oid, False))
    status = f"Frame {fid}    removed {n_removed} of {n_obj} objects"
    legend = "filled = visible in this camera, red outline = occluded in this camera"
    cv2.putText(canvas, status, (30, 1068), FONT, 0.9, WHITE, 2, cv2.LINE_AA)
    (lw, _), _ = cv2.getTextSize(legend, FONT, 0.7, 2)
    cv2.putText(canvas, legend, (CANVAS_W - 30 - lw, 1068), FONT, 0.7, GREY, 2, cv2.LINE_AA)


def render_showcase(frame, vis: VisibilityResult) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BACKGROUND_BGR, np.uint8)
    render_camera_row(canvas, frame, vis)
    render_bev_row(canvas, frame, vis)
    render_footer(canvas, frame.fid, vis)
    return canvas


def select_frame_ids(split_dir: Path, start: int, num_frames: int, step: int) -> List[str]:
    ids = [fid for fid in list_frame_ids(split_dir) if int(fid) >= start]
    return ids[::step][:num_frames]


def run_ffmpeg(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def encode_mp4(pattern: str, fps: int, out: Path) -> None:
    run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        str(out),
    ])


def encode_gif(pattern: str, fps: int, width: int, out: Path) -> None:
    palette = Path(pattern).parent / "palette.png"
    run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
        "-vf", f"scale={width}:-1:flags=lanczos,palettegen=stats_mode=diff", str(palette),
    ])
    run_ffmpeg([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
        "-i", str(palette),
        "-lavfi", f"scale={width}:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
        "-loop", "0", str(out),
    ])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render consecutive frames into a 1920x1080 showcase video and GIF "
                                             "comparing the FB-SSEM label with the occlusion-aware label.")
    add_frame_args(ap, single_frame=False)
    ap.add_argument("--start", type=int, default=0, help="First frame id to include (smallest id >= start)")
    ap.add_argument("--num-frames", type=positive_int, default=120)
    ap.add_argument("--step", type=positive_int, default=1, help="Take every step-th frame id")
    ap.add_argument("--fps", type=positive_int, default=8, help="Frame rate of the mp4")
    ap.add_argument("--output-mp4", type=Path, required=True)
    ap.add_argument("--output-gif", type=Path, default=None)
    ap.add_argument("--gif-width", type=positive_int, default=960)
    ap.add_argument("--gif-fps", type=positive_int, default=6)
    add_pipeline_args(ap, visibility=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH; install it to encode the showcase video")

    fids = select_frame_ids(args.dataset_root, args.start, args.num_frames, args.step)
    if not fids:
        raise SystemExit(f"No frames selected from {args.dataset_root} with start={args.start}")

    calib: Calibration = load_calibration(args.dataset_root)
    outputs: List[Path] = [args.output_mp4] + ([args.output_gif] if args.output_gif else [])
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        frames_dir = Path(tmp)
        for idx, fid in enumerate(tqdm(fids, desc="Rendering frames")):
            frame = load_frame(args.dataset_root, fid, args)
            vis = run_visibility(frame, calib, args)
            canvas = render_showcase(frame, vis)
            if not cv2.imwrite(str(frames_dir / f"frame_{idx:05d}.png"), canvas):
                raise IOError(f"Cannot write frame {idx} to {frames_dir}")

        pattern = str(frames_dir / "frame_%05d.png")
        print("Encoding mp4")
        encode_mp4(pattern, args.fps, args.output_mp4)
        if args.output_gif:
            print("Encoding gif")
            encode_gif(pattern, args.gif_fps, args.gif_width, args.output_gif)

    print(f"Frames rendered: {len(fids)} ({fids[0]} .. {fids[-1]})")
    for out in outputs:
        print(f"{out}  {out.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
