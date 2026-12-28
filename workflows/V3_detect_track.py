"""Step V3 (optional, video): multi-animal detection boxes + within-clip track IDs.

Reads clips from <media_dir>/02_processed-video/ and writes, per clip, into <media_dir>/03_annotated-video/:
    <stem>_detections.csv, <stem>_tracks.csv, <stem>_detect_meta.json, <stem>_detect_overlay.mp4

Config-driven (Snakemake rule ``video_detect_all`` in video_analysis.smk):
    python workflows/V3_detect_track.py --config config.yaml --run-name <name>
where config.yaml has
    video_detect_runs:
      <name>:
        media_dir: <path relative to paths.local_private_media>
        videos: [<file.mp4>, ...]   # optional; omit to process every .mp4/.mov in 02_processed-video
        tz: Antarctica/McMurdo      # zone of the clock in the file names
        model: IDEA-Research/grounding-dino-tiny   # Hugging Face zero-shot detector
        prompt: penguin             # text prompt = what to box
        box_threshold: 0.3          # min box score kept
        text_threshold: 0.25        # min prompt-token score (Grounding DINO)
        nms_iou: 0.5                # duplicate-box suppression
        group_box_filter: true      # drop boxes enclosing >= 2 smaller boxes (a box around a huddle)
        detect_fps: 10              # frames per second sent to the detector
        batch_size: 4
        device: mps                 # mps | cuda | cpu
        iou_match: 0.3              # min IoU to continue a track
        high_score: 0.45            # detections >= this may start tracks; lower ones only extend tracks
        max_gap_s: 1.0              # a track survives this long unseen
        min_hits: 5                 # tracks with fewer detections are dropped (track_id -1)
        overlay: true
        overlay_alpha: 0.3          # box + label opacity in the overlay videos (V3 and V4)
        overlay_smooth_s: 0.5       # rolling-mean window for box positions in the overlays

Ad hoc, single clip (all detector/tracker settings from a config run, outputs to the sibling 03_annotated-video/):
    python workflows/V3_detect_track.py --config config.yaml --run-name <name> --video /path/to/clip.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pyologger.process_data.pose_vector import open_video, start_time_from_filename  # noqa: E402
from pyologger.process_data.video_detect_track import detect_and_track, write_detect_overlay  # noqa: E402
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402
from pyologger.utils.media_paths import annotated_dir_for, videos_for_run  # noqa: E402

RUN_PARAM_KEYS = (
    "model", "prompt", "box_threshold", "text_threshold", "nms_iou", "group_box_filter", "detect_fps",
    "batch_size", "device", "iou_match", "high_score", "max_gap_s", "min_hits", "tz", "overlay", "overlay_alpha",
    "overlay_smooth_s",
)


def process(video: Path, params: dict, force: bool) -> None:
    out_dir = annotated_dir_for(video)
    done = out_dir / f"{video.stem}_detections.csv"
    if done.is_file() and done.stat().st_mtime > video.stat().st_mtime and not force:
        overlay_path = out_dir / f"{video.stem}_detect_overlay.mp4"
        if params["overlay"] and not overlay_path.is_file():   # e.g. a run stopped while rendering
            det = pd.read_csv(done)
            fps = open_video(video)[1]
            t0 = start_time_from_filename(video.name).replace(tzinfo=ZoneInfo(params["tz"]))
            sample_fps = fps / np.median(np.diff(np.sort(det.frame.unique())))
            write_detect_overlay(video, det, out_dir, t0, sample_fps, params["overlay_alpha"],
                                 params["overlay_smooth_s"])
            print(f"[V3_detect_track] {video.name}: detections exist, re-made missing overlay")
            return
        print(f"[V3_detect_track] {video.name}: detections exist, skipping (--force to redo)")
        return
    det = detect_and_track(video, out_dir, **params)
    tracked = det[det.track_id >= 0]
    per_frame = tracked.groupby("frame").size()
    print(f"[V3_detect_track] {video.name}: {det.frame.nunique()} sampled frames, {len(det)} boxes, "
          f"{tracked.track_id.nunique()} tracks, median {per_frame.median() if len(per_frame) else 0:.0f} "
          f"tracked animals/frame -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="config.yaml with a video_detect_runs block")
    p.add_argument("--run-name", required=True, help="key under video_detect_runs")
    p.add_argument("--video", help="run only this clip (must be inside a 02_processed-video/ folder)")
    p.add_argument("--force", action="store_true", help="redo clips whose detections already exist")
    a = p.parse_args()
    cfg, _, _ = load_combined_config(config_path=a.config)
    runs = cfg["video_detect_runs"]
    if a.run_name not in runs:
        raise KeyError(f"video_detect_runs.{a.run_name} not found in {a.config}; available: {list(runs)}")
    run = runs[a.run_name]
    missing = [k for k in ("media_dir", *RUN_PARAM_KEYS) if k not in run]
    if missing:
        raise KeyError(f"video_detect_runs.{a.run_name} missing required keys {missing}")
    params = {k: run[k] for k in RUN_PARAM_KEYS}
    if a.video:
        process(Path(a.video), params, a.force)
        return
    media_dir = Path(cfg["paths"]["local_private_media"]) / run["media_dir"]
    for video in videos_for_run(media_dir, run.get("videos")):
        process(video, params, a.force)


if __name__ == "__main__":
    main()
