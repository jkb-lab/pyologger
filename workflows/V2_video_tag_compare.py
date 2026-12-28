"""Step V2 (optional, video): merge V1 video orientation with the tag recorded at the same time.

For each clip of a ``video_pose_runs`` entry that has a ``tag`` block, reads the V1 table
(<media_dir>/03_annotated-video/<stem>_pose_vector.csv) and the deployment's data.pkl, and writes into
03_annotated-video/:
    <stem>_tag_merged.csv        per video frame: video + tag heading/pitch/roll, quaternions, differences
    <stem>_prh_compare.png       pitch / roll / heading, video vs tag
    <stem>_3d_compare.html       video + two posed 3D models (video pose, tag) + synced PRH strips
    <stem>_tag_compare_meta.json fitted offsets, agreement metrics, conventions

Config (inside a video_pose_runs entry):
    tag:
      dataset_id: <dataset folder under paths.local_private_data>
      deployment_id: <deployment folder>
      body_axes: {forward: "+z", left: "+x", up: "+y"}   # tag axes (after step 03) -> body FLU, head-forward
      static_window_s: 1.0        # low-pass for gravity / field direction
      time_offset_s: auto         # tag clock - video clock; 'auto' = min median |pitch difference|
      max_time_offset_s: 15
      model_glb: /path/to/model.glb   # glTF: +y head, +z chest, +x the model's left

    python workflows/V2_video_tag_compare.py --config config.yaml --run-name <name>
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pyologger.plot_data.video_tag_compare import (  # noqa: E402
    LEVEL_PITCH_DEG,
    plot_prh_comparison,
    write_3d_viewer,
)
from pyologger.process_data.pose_vector import start_time_from_filename  # noqa: E402
from pyologger.process_data.video_tag_sync import (  # noqa: E402
    apply_offsets,
    estimate_time_offset,
    fit_heading_roll_offsets,
    sample_tag,
    tag_orientation,
    three_quaternions,
    wrap180,
)
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402
from pyologger.utils.media_paths import ANNOTATED_VIDEO_DIR  # noqa: E402

TAG_KEYS = ("dataset_id", "deployment_id", "body_axes", "static_window_s", "time_offset_s", "max_time_offset_s",
            "model_glb")
OFFSET_STEP_S = 1 / 32
ANGLES = ("heading", "pitch", "roll")


def load_tag_signals(data_root: Path, dataset_id: str, deployment_id: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    pkl = data_root / dataset_id / deployment_id / "outputs" / "data.pkl"
    with open(pkl, "rb") as fh:
        data_pkl = pickle.load(fh)
    acc = data_pkl.signal_data["corrected_acc"].set_index("datetime")
    mag = data_pkl.signal_data["corrected_mag"].set_index("datetime")
    return acc, mag, data_pkl.deployment_info["Time Zone"]


def _nullable(a: np.ndarray, digits: int) -> list:
    return [None if np.isnan(v) else round(float(v), digits) for v in a]


def _quats(q: np.ndarray) -> list:
    return [None if np.isnan(row).any() else [round(float(v), 5) for v in row] for row in q]


def compare_clip(video_csv: Path, acc: pd.DataFrame, mag: pd.DataFrame, tz: str, tag_cfg: dict,
                 out_dir: Path) -> dict:
    stem = video_csv.name.removesuffix("_pose_vector.csv")
    video = pd.read_csv(video_csv)
    t0 = start_time_from_filename(video_csv.name)
    if t0 is None:
        raise ValueError(f"no YYYY-MM-DD_HH-MM-SS start time in {video_csv.name}")
    t0 = pd.Timestamp(t0).tz_localize(tz)
    video["datetime"] = t0 + pd.to_timedelta(video.time_s, unit="s")

    pad = pd.Timedelta(seconds=tag_cfg["max_time_offset_s"] + 5 + tag_cfg.get("context_seconds", 0))
    window = slice(video.datetime.iloc[0] - pad, video.datetime.iloc[-1] + pad)
    acc_w, mag_w = acc.loc[window], mag.loc[window]
    if len(acc_w) < 10:
        raise ValueError(f"tag has no data around {video.datetime.iloc[0]} - {video.datetime.iloc[-1]}")
    tag = tag_orientation(acc_w, mag_w, tag_cfg["body_axes"], tag_cfg["static_window_s"])

    if tag_cfg["time_offset_s"] == "auto":
        offset, med_err = estimate_time_offset(video, tag, tag_cfg["max_time_offset_s"], OFFSET_STEP_S)
        offset_source = f"auto: min median |pitch diff| = {med_err:.0f} deg"
    else:
        offset = float(tag_cfg["time_offset_s"])
        offset_source = "config"
    tag_times = pd.DatetimeIndex(video.datetime + pd.Timedelta(seconds=offset))
    h_off, r_off, n_level = fit_heading_roll_offsets(video, sample_tag(tag, tag_times))
    if not tag_cfg.get("fit_roll_offset", True):
        r_off = 0.0
    tag = apply_offsets(tag, h_off, r_off)
    tag_v = sample_tag(tag, tag_times)

    merged = pd.DataFrame({"time_s": video.time_s, "datetime_video": video.datetime, "datetime_tag": tag_times})
    for side, df in (("video", video), ("tag", tag_v.reset_index(drop=True))):
        for a in ANGLES:
            merged[f"{side}_{a}_deg"] = df[f"{a}_deg"].to_numpy()
        merged[[f"{side}_quat_{c}" for c in "xyzw"]] = df[[f"quat_{c}" for c in "xyzw"]].to_numpy()
    for a in ANGLES:
        diff = merged[f"video_{a}_deg"] - merged[f"tag_{a}_deg"]
        merged[f"diff_{a}_deg"] = diff if a == "pitch" else wrap180(diff)
    merged.to_csv(out_dir / f"{stem}_tag_merged.csv", index=False)

    level = ((merged.video_pitch_deg.abs() < LEVEL_PITCH_DEG) & (merged.tag_pitch_deg.abs() < LEVEL_PITCH_DEG))
    both = merged.video_pitch_deg.notna() & merged.tag_pitch_deg.notna()
    rmse = lambda d: float(np.sqrt(np.nanmean(np.square(d))))  # noqa: E731
    metrics = dict(
        frames=int(len(merged)), frames_with_both=int(both.sum()), frames_level=int(level.sum()),
        pitch_r=float(np.corrcoef(merged.video_pitch_deg[both], merged.tag_pitch_deg[both])[0, 1]),
        pitch_rmse_deg=rmse(merged.diff_pitch_deg[both]),
        roll_rmse_deg_level=rmse(merged.diff_roll_deg[level]),
        heading_rmse_deg_level=rmse(merged.diff_heading_deg[level]),
    )
    fitted = dict(time_offset_s=offset, time_offset_source=offset_source, heading_offset_deg=h_off,
                  roll_offset_deg=r_off, roll_offset_fitted=tag_cfg.get("fit_roll_offset", True),
                  frames_used_for_heading_roll_offsets=n_level)

    title = f"{stem}: video pose vs tag orientation"
    subtitle = (f"tag offset {offset:+.2f} s ({offset_source}); heading offset {h_off:+.0f} deg, roll offset "
                f"{r_off:+.0f} deg fitted; pitch r = {metrics['pitch_r']:.2f}, RMSE {metrics['pitch_rmse_deg']:.0f} deg")
    plot_prh_comparison(merged, out_dir / f"{stem}_prh_compare.png", title, subtitle)

    fps = 1.0 / float(np.median(np.diff(video.time_s)))
    tag_rel = (tag.index - t0).total_seconds().to_numpy()
    context = tag.copy()
    context.insert(0, "time_s", tag_rel)
    context.to_csv(out_dir / f"{stem}_tag_context.csv", index_label="datetime")
    payload = dict(
        title=title, subtitle=subtitle, fps=fps, time_offset_s=round(offset, 3),
        max_offset_s=float(tag_cfg["max_time_offset_s"]),
        offset_note=(f"Pitch is compared directly (no fitted rotation). Heading offset ({h_off:+.0f} deg = camera "
                     f"azimuth vs magnetic north) was fitted on {n_level} frames with |pitch| < {LEVEL_PITCH_DEG:.0f} deg where video and tag "
                     "pitch agree within 20 deg, at the fitted time offset; moving the slider does not refit them. "
                     "Video pose assumes a level camera. Outside the clip, only the tag model is shown. "
                     + ("Roll fitting disabled; calibrated roll is shown. " if not tag_cfg.get("fit_roll_offset", True)
                        else f"Roll offset {r_off:+.0f} deg was also fitted on those frames. ")
                     + ("Body axes use back-horizontal and head-up upright calibration references."
                        if tag_cfg.get("body_axes_reference") == "two_known_postures"
                        else "A single gravity reference does not determine the head axis; the declared body-axis mapping remains an assumption.")),
        video=dict(t=_nullable(video.time_s.to_numpy(), 4),
                   **{a[0]: _nullable(video[f"{a}_deg"].to_numpy(), 1) for a in ANGLES},
                   q=_quats(three_quaternions(video[[f"quat_{c}" for c in "xyzw"]].to_numpy()))),
        tag=dict(t=_nullable(tag_rel, 4), **{a[0]: _nullable(tag[f"{a}_deg"].to_numpy(), 1) for a in ANGLES},
                 q=_quats(three_quaternions(tag[[f"quat_{c}" for c in "xyzw"]].to_numpy()))),
    )
    write_3d_viewer(out_dir / f"{stem}_3d_compare.html", payload, Path(tag_cfg["model_glb"]),
                    f"{stem}_pose_overlay.mp4")

    meta = dict(video_csv=video_csv.name, tag=dict(tag_cfg), fitted=fitted, metrics=metrics,
                conventions=dict(body="forward = head direction, left, up = dorsal (FLU)",
                                 angles="aerospace intrinsic ZYX; standing = pitch +90, prone head-to-camera = 0",
                                 video_world="camera-relative, level camera assumed",
                                 tag_world="magnetic north rotated by heading_offset_deg into the camera frame"))
    (out_dir / f"{stem}_tag_compare_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return dict(fitted=fitted, metrics=metrics)


def run_from_config(config_path: str, run_name: str) -> None:
    cfg, _, _ = load_combined_config(config_path=config_path)
    run = cfg["video_pose_runs"][run_name]
    tag_cfg = run["tag"]
    missing = [k for k in TAG_KEYS if k not in tag_cfg]
    if missing:
        raise KeyError(f"video_pose_runs.{run_name}.tag missing required keys {missing}")
    out_dir = Path(cfg["paths"]["local_private_media"]) / run["media_dir"] / ANNOTATED_VIDEO_DIR
    csvs = ([out_dir / f"{Path(v).stem}_pose_vector.csv" for v in run["videos"]] if run.get("videos")
            else sorted(out_dir.glob("*_pose_vector.csv")))
    missing_csv = [str(c) for c in csvs if not c.is_file()]
    if missing_csv or not csvs:
        raise FileNotFoundError(f"run step V1 first; missing {missing_csv or out_dir}")
    acc, mag, tz = load_tag_signals(Path(cfg["paths"]["local_private_data"]), tag_cfg["dataset_id"],
                                    tag_cfg["deployment_id"])
    for csv in csvs:
        result = compare_clip(csv, acc, mag, tz, tag_cfg, out_dir)
        print(f"[V2_video_tag_compare] {csv.name}: {json.dumps(result, default=str)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True)
    a = p.parse_args()
    run_from_config(a.config, a.run_name)


if __name__ == "__main__":
    main()
