#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from common import VideoSink, add_frame_args, add_pipeline_args, list_frame_ids, load_calibration, load_frame, positive_int
from visibility_debug import add_render_args, render_visibility


def main() -> None:
    ap = argparse.ArgumentParser(description='Render the visibility_debug.py grid for every frame of a split into an mp4 video.')
    add_frame_args(ap, single_frame=False)
    add_render_args(ap)
    ap.add_argument("--output", type=Path, default=Path("videos/visibility.mp4"))
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--max-frames", type=positive_int, help="Stop after this many frames")
    ap.add_argument("--show", action="store_true", help="Live preview (Esc or q stops early)")
    add_pipeline_args(ap, visibility=True)
    args = ap.parse_args()

    frame_ids = list_frame_ids(args.dataset_root)[: args.max_frames]
    if not frame_ids:
        raise SystemExit(f"No frames found in {args.dataset_root / 'seg' / 'bev'}")

    calib = load_calibration(args.dataset_root)
    sink = VideoSink(args.output, args.fps)
    try:
        for fid in tqdm(frame_ids, desc="Rendering visibility video"):
            grid = render_visibility(load_frame(args.dataset_root, fid, args), calib, args, tuple(args.panel_size))
            sink.write(grid)
            if args.show:
                cv2.imshow("Visibility per camera", grid)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        sink.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
