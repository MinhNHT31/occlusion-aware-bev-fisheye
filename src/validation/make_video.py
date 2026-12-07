#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from common import VideoSink, add_frame_args, add_pipeline_args, list_frame_ids, load_calibration, load_frame, positive_int
from project_mei import render_projection


def main() -> None:
    ap = argparse.ArgumentParser(description='Render the project_mei.py grid for every frame of a split into an mp4 video.')
    add_frame_args(ap, single_frame=False)
    ap.add_argument("--output", type=Path, default=Path("videos/projection.mp4"))
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--panel-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    ap.add_argument("--max-frames", type=positive_int, help="Stop after this many frames")
    add_pipeline_args(ap, visibility=False)
    args = ap.parse_args()

    frame_ids = list_frame_ids(args.dataset_root)[: args.max_frames]
    if not frame_ids:
        raise SystemExit(f"No frames found in {args.dataset_root / 'seg' / 'bev'}")

    calib = load_calibration(args.dataset_root)
    sink = VideoSink(args.output, args.fps)
    try:
        for fid in tqdm(frame_ids, desc="Rendering projection video"):
            frame = load_frame(args.dataset_root, fid, args)
            sink.write(render_projection(frame, calib, args, tuple(args.panel_size)))
    finally:
        sink.close()


if __name__ == "__main__":
    main()
