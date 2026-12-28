"""Step V4 (optional, video): name tracked animals from coloured marks (e.g. Coban on a shoulder).

Runs on the V3 outputs of a ``video_detect_runs`` entry that has an ``identity_constraints`` key: a dataset-specific
YAML (organisms, mark colour prototypes, max animals, assignment thresholds) given relative to the run's media_dir,
e.g. 03_annotated-video/penguin-ranch-2026_identity_constraints.yaml. Writes, per clip, into 03_annotated-video/:
    <stem>_identity.csv           V3 detections + chain_id, organism_id, name, id_source (mark | inferred), mark_seen
    <stem>_identity_chains.csv    one row per chain (tracks joined across camera jumps): votes per organism, name
    <stem>_identity_marks.csv     every mark blob matched to an organism (frame, position, colour distance)
    <stem>_identity_meta.json
    <stem>_identity_overlay.mp4   boxes coloured + labelled by individual; circles where a mark was seen

    python workflows/V4_identity.py --config config.yaml --run-name <name> [--video /path/to/clip.mp4]
Library: pyologger/process_data/video_identity.py (method in its module docstring).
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

from pyologger.process_data.video_identity import identify_clip, load_constraints  # noqa: E402
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402
from pyologger.utils.media_paths import annotated_dir_for, videos_for_run  # noqa: E402


def process(video: Path, constraints_path: Path, tz: str, overlay: bool, overlay_alpha: float,
            overlay_smooth_s: float) -> None:
    out_dir = annotated_dir_for(video)
    det_csv = out_dir / f"{video.stem}_detections.csv"
    if not det_csv.is_file():
        raise FileNotFoundError(f"{det_csv} missing: run step V3 first")
    det, chains = identify_clip(video, det_csv, out_dir, load_constraints(constraints_path), tz, overlay,
                                overlay_alpha, overlay_smooth_s)
    tracked = det[det.chain_id >= 0]
    per_name = tracked[tracked.name != ""].groupby(["name", "id_source"]).size()
    print(f"[V4_identity] {video.name}: {len(chains)} chains, {(tracked.name != '').mean():.0%} of tracked boxes "
          f"named ({', '.join(f'{n} {s}: {k}' for (n, s), k in per_name.items())}) -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True, help="key under video_detect_runs (with identity_constraints)")
    p.add_argument("--video", help="run only this clip (must be inside a 02_processed-video/ folder)")
    a = p.parse_args()
    cfg, _, _ = load_combined_config(config_path=a.config)
    run = cfg["video_detect_runs"][a.run_name]
    media_dir = Path(cfg["paths"]["local_private_media"]) / run["media_dir"]
    constraints = media_dir / run["identity_constraints"]
    videos = [Path(a.video)] if a.video else videos_for_run(media_dir, run.get("videos"))
    for video in videos:
        process(video, constraints, run["tz"], run["overlay"], run["overlay_alpha"], run["overlay_smooth_s"])


if __name__ == "__main__":
    main()
