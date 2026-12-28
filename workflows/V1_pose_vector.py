"""Step V1 (optional, video): pose estimation -> body axes (forward/left/up), heading/pitch/roll + overlay video.

Reads clips from <media_dir>/02_processed-video/ and writes, per clip, into <media_dir>/03_annotated-video/:
    <stem>_pose_overlay.mp4, <stem>_pose_vector.csv, <stem>_keypoints.csv, <stem>_pose_meta.json

Config-driven (Snakemake rule ``video_pose_all``):
    python workflows/V1_pose_vector.py --config config.yaml --run-name <name>
where config.yaml has
    video_pose_runs:
      <name>:
        media_dir: <path relative to paths.local_private_media>
        organism: human            # preset in pyologger.process_data.pose_vector.PRESETS
        videos: [<file.mp4>, ...]  # optional; omit to process every .mp4/.mov in 02_processed-video
        stride: 1
        min_conf: 0.3
        smooth_frames: 5
        max_gap_frames: 10
        camera_pitch_deg: 0       # camera tilt below horizontal; heading/pitch/roll assume no camera roll
        overlay: true
        exclude_intervals_s:       # optional, reviewed by eye: video seconds whose pose is wrong
          <file.mp4>: [[0.0, 1.8]]

Ad hoc, single clip (outputs go to the sibling 03_annotated-video/):
    python workflows/V1_pose_vector.py --video /path/to/<media_dir>/02_processed-video/clip.mp4 --organism human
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

from pyologger.process_data.pose_vector import PRESETS, estimate_pose_vector  # noqa: E402
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402
from pyologger.utils.media_paths import annotated_dir_for, videos_for_run  # noqa: E402

RUN_PARAM_KEYS = (
    "organism", "stride", "min_conf", "smooth_frames", "max_gap_frames", "camera_pitch_deg", "overlay",
)


def process(video: Path, organism: str, stride: int, min_conf: float, smooth_frames: int, max_gap_frames: int,
            camera_pitch_deg: float, overlay: bool,
            exclude_intervals_s: list[tuple[float, float]] | None = None) -> None:
    out_dir = annotated_dir_for(video)
    df = estimate_pose_vector(video, organism=organism, out_dir=out_dir, stride=stride, min_conf=min_conf,
                              smooth=smooth_frames, max_gap=max_gap_frames, camera_pitch_deg=camera_pitch_deg,
                              overlay=overlay, exclude_intervals_s=exclude_intervals_s)
    valid = df.core_ux.notna().mean()
    oriented = df.heading_deg.notna().mean() if "heading_deg" in df else 0.0
    print(f"[V1_pose_vector] {video.name}: {len(df)} frames, {valid:.0%} with a core vector, "
          f"{oriented:.0%} with heading/pitch/roll -> {out_dir}")


def run_from_config(config_path: str, run_name: str) -> None:
    cfg, _, _ = load_combined_config(config_path=config_path)
    runs = cfg["video_pose_runs"]
    if run_name not in runs:
        raise KeyError(f"video_pose_runs.{run_name} not found in {config_path}; available: {list(runs)}")
    run = runs[run_name]
    missing = [k for k in ("media_dir", *RUN_PARAM_KEYS) if k not in run]
    if missing:
        raise KeyError(f"video_pose_runs.{run_name} missing required keys {missing}")
    media_dir = Path(cfg["paths"]["local_private_media"]) / run["media_dir"]
    exclusions = run.get("exclude_intervals_s") or {}  # optional: {video file name: [[start_s, end_s], ...]}
    for video in videos_for_run(media_dir, run.get("videos")):
        process(video, **{k: run[k] for k in RUN_PARAM_KEYS}, exclude_intervals_s=exclusions.get(video.name))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="config.yaml with a video_pose_runs block")
    p.add_argument("--run-name", help="key under video_pose_runs")
    p.add_argument("--video", help="single clip inside a 02_processed-video/ folder (ad hoc mode)")
    p.add_argument("--organism", choices=list(PRESETS), default="human")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--min-conf", type=float, default=0.3)
    p.add_argument("--smooth-frames", type=int, default=5)
    p.add_argument("--max-gap-frames", type=int, default=10)
    p.add_argument("--camera-pitch-deg", type=float, default=0.0, help="camera tilt below horizontal")
    p.add_argument("--no-overlay", action="store_true")
    a = p.parse_args()
    if a.video:
        process(Path(a.video), a.organism, a.stride, a.min_conf, a.smooth_frames, a.max_gap_frames,
                a.camera_pitch_deg, not a.no_overlay)
    elif a.config and a.run_name:
        run_from_config(a.config, a.run_name)
    else:
        p.error("pass either --video, or --config and --run-name")


if __name__ == "__main__":
    main()
