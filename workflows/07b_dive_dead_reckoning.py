"""Step 07b (optional): dead-reckoned 3D dive tracks for animals that dive from (and return to) a known point, e.g.
penguins diving from an ice hole, with a propeller speed sensor and no GPS.

Differs from step 07 (07_dead_reckoning.py), which takes its speed from GPS displacement: here speed comes from a
calibrated propeller, filled from the depth rate where the propeller is stalled or under-reads, and every dive is
anchored to the deployment location (the dive hole) at its first and last sample with tagtools fit_tracks.

Method (tagtools ports in pyologger/process_data/dead_reckoning.py):
  * A, M  = step-03 corrected_acc / corrected_mag (levelled tag frame) -> FRU with the mapping step 03 resolved
            (parameter_log 03_tagtoanimal_settings.animal_frame acc_to_fru / mag_to_fru), so pitch here = prh pitch.
  * forward axis in [north, east, up] = tagtools body_axes (cross products, no Euler angles; well defined in steep
    dives), rotated from magnetic to true north by the WMM declination at the deployment location (as step 03).
  * speed   = propeller counts / ``propeller_interval_s`` -> calibration (slope, intercept). Rejected when the
              propeller is stalled (0 counts) or reads below |dz/dt| - ``underread_tolerance_mps`` (impossible).
    fill    = |dz/dt| / |sin pitch| when |pitch| > ``steep_pitch_deg`` ("depth_rate_pitch");
              otherwise the median valid propeller speed in dives at shallow pitch ("assumed_typical").
  * track   = cumulative speed * forward axis / fs per dive (samples in ``imu_mask_events`` spans add no step),
              then fit_tracks with the anchor at the first and last valid sample (drift spread over the dive).
  * depth   = the step-01 depth signal (not integrated).

Outputs in <deployment>/outputs/dead_reckoning/:
    <run>_dive_track.csv    per output sample in dives: datetime, dive_id, anchored + raw northing/easting (m),
                            latitude/longitude (anchored), depth, speed + source, pitch/roll/heading (deg, true)
    <run>_dive_summary.csv  per dive: duration, depth, speed-source fractions, path, raw closure gap and drift
    <run>_meta.json         settings, declination, speed-fill validation against the working propeller
    <run>_dive_tracks.png   plan view (anchored) + per-dive closure drift

Config (config.yaml):
    dive_dead_reckoning_runs:
      <name>:
        dataset_id: ...
        deployment_id: ...
        fc_hz: 0.2                       # low-pass for body_axes (tagtools default)
        speed_signal: propeller
        propeller_interval_s: 0.25       # counts are per this interval
        propeller_calibration: {slope_mps_per_cps: ..., intercept_mps: ..., source: "..."}
        underread_tolerance_mps: 0.15
        steep_pitch_deg: 30
        imu_mask_events: [QC_raw_corrupt_imu]
        anchor: {location: deployment}   # or {location: <Location ID>} or {lat, lon}; see step 07
        output_hz: 4

    python workflows/07b_dive_dead_reckoning.py --config config.yaml --run-name <name>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pyologger.process_data.dead_reckoning import body_axes, fit_tracks, frame_to_fru, llf2lalo  # noqa: E402
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("dead_reckoning_step07", os.path.join(WORKFLOW_DIR, "07_dead_reckoning.py"))
step07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step07)

RUN_KEYS = ("dataset_id", "deployment_id", "fc_hz", "speed_signal", "propeller_interval_s",
            "propeller_calibration", "underread_tolerance_mps", "steep_pitch_deg", "imu_mask_events", "anchor",
            "output_hz")
PAD_S = 60.0              # IMU context either side of a dive so the body_axes low-pass has settled at the dive edges
MAX_PROP_GAP_S = 0.5      # a propeller sample further than this from an IMU sample = no propeller data there
SPEED_SOURCES = {0: "none", 1: "propeller", 2: "depth_rate_pitch", 3: "assumed_typical"}


def event_mask(times: pd.DatetimeIndex, events: pd.DataFrame, keys: list[str]) -> np.ndarray:
    """True for samples inside any state event with one of ``keys`` ([datetime, datetime + duration))."""
    t = times.asi8
    mask = np.zeros(len(t), bool)
    ev = events[events.key.isin(keys)]
    starts = pd.to_datetime(ev.datetime).dt.tz_convert(times.tz).astype("int64").to_numpy()
    ends = starts + (ev.duration.to_numpy(dtype=float) * 1e9).astype("int64")
    for a, b in zip(np.searchsorted(t, starts), np.searchsorted(t, ends)):
        mask[a:b] = True
    return mask


def on_grid(src: pd.Series, times: pd.DatetimeIndex, max_gap_s: float) -> np.ndarray:
    """Value of the latest ``src`` sample at or before each time, NaN when that sample is older than ``max_gap_s``."""
    k = np.searchsorted(src.index.asi8, times.asi8, side="right") - 1
    ok = k >= 0
    out = np.full(len(times), np.nan)
    age = (times.asi8[ok] - src.index.asi8[k[ok]]) / 1e9
    vals = src.to_numpy(dtype=float)[k[ok]]
    out[np.flatnonzero(ok)] = np.where(age <= max_gap_s, vals, np.nan)
    return out


def run(cfg: dict, run_name: str) -> dict:
    run_cfg = cfg["dive_dead_reckoning_runs"][run_name]
    missing = [k for k in RUN_KEYS if k not in run_cfg]
    if missing:
        raise KeyError(f"dive_dead_reckoning_runs.{run_name} missing required keys {missing}")
    if run_cfg["speed_signal"] != "propeller":
        raise ValueError(f"speed_signal must be 'propeller' (the only source implemented), got {run_cfg['speed_signal']!r}")
    data_root = Path(cfg["paths"]["local_private_data"])
    dp = step07.load_data_pkl(data_root, run_cfg["dataset_id"], run_cfg["deployment_id"])
    tz = dp.deployment_info["Time Zone"]

    acc = dp.signal_data["corrected_acc"].set_index("datetime")[["ax", "ay", "az"]]
    mag = dp.signal_data["corrected_mag"].set_index("datetime")[["mx", "my", "mz"]]
    if not acc.index.equals(mag.index):
        raise ValueError("corrected_acc and corrected_mag must share timestamps")
    times = acc.index.tz_convert(tz)
    fs = 1e9 / float(np.median(np.diff(times.asi8)))
    entries = json.loads((data_root / run_cfg["dataset_id"] / "parameter_log.json").read_text())
    frame = next(e for e in entries if e["deployment_id"] == run_cfg["deployment_id"])["03_tagtoanimal_settings"]["animal_frame"]
    A_all = frame_to_fru(acc.to_numpy(dtype=float), frame["acc_to_fru"])
    M_all = frame_to_fru(mag.to_numpy(dtype=float), frame["mag_to_fru"])
    imu_bad = event_mask(times, dp.event_data, run_cfg["imu_mask_events"])
    imu_ok = ~imu_bad & np.isfinite(A_all).all(1) & np.isfinite(M_all).all(1)

    depth_s = dp.signal_data["depth"].set_index("datetime")["depth"]
    depth_s.index = depth_s.index.tz_convert(tz)
    depth_fs = 1e9 / float(np.median(np.diff(depth_s.index.asi8)))
    dzdt_s = pd.Series(np.gradient(depth_s.to_numpy(dtype=float)) * depth_fs, index=depth_s.index)
    depth_t = (depth_s.index.asi8 - times.asi8[0]) / 1e9
    t_rel = (times.asi8 - times.asi8[0]) / 1e9
    depth = np.interp(t_rel, depth_t, depth_s.to_numpy(dtype=float), left=np.nan, right=np.nan)
    dzdt = np.interp(t_rel, depth_t, dzdt_s.to_numpy(), left=np.nan, right=np.nan)

    prop = dp.signal_data[run_cfg["speed_signal"]].set_index("datetime")[run_cfg["speed_signal"]]
    prop.index = prop.index.tz_convert(tz)
    counts = on_grid(prop, times, MAX_PROP_GAP_S)
    cal = run_cfg["propeller_calibration"]
    cps = counts / float(run_cfg["propeller_interval_s"])
    speed_prop_raw = np.where(cps > 0, cal["slope_mps_per_cps"] * cps + cal["intercept_mps"], np.nan)
    underread = np.isfinite(speed_prop_raw) & (speed_prop_raw < np.abs(dzdt) - run_cfg["underread_tolerance_mps"])
    speed_prop = np.where(underread, np.nan, speed_prop_raw)

    dives = dp.event_data[dp.event_data.key == "dive"].copy()
    dives["start"] = pd.to_datetime(dives.datetime).dt.tz_convert(tz)
    dives["end"] = dives.start + pd.to_timedelta(dives.duration.astype(float), unit="s")
    dives = dives.sort_values("start").reset_index(drop=True)
    if dives.empty:
        raise ValueError("no 'dive' events in event_data; run step 01 dive detection first")

    location_db = step07.load_location_db(data_root)
    anchor = step07.resolve_position(run_cfg["anchor"], dp.deployment_info, location_db)
    decl = step07.declination_deg(anchor[0], anchor[1], dives.start.iloc[0])
    dr = np.radians(decl)
    rot = np.array([[np.cos(dr), -np.sin(dr)], [np.sin(dr), np.cos(dr)]])
    steep = np.sin(np.radians(run_cfg["steep_pitch_deg"]))
    fc = run_cfg["fc_hz"]
    pad = int(round(PAD_S * fs))

    # pass 1: forward axis per dive (padded), and the shallow-pitch reference speed from the working propeller
    per_dive = []
    for d in dives.itertuples():
        s0, e0 = np.searchsorted(times.asi8, [d.start.value, d.end.value])
        if e0 - s0 < 2:
            raise ValueError(f"dive at {d.start} has {e0 - s0} IMU samples")
        a0, b0 = max(0, s0 - pad), min(len(times), e0 + pad)
        ok = imu_ok[a0:b0]
        if ok.sum() < 2:
            per_dive.append((s0, e0, None))
            continue
        fill = lambda X: pd.DataFrame(np.where(ok[:, None], X[a0:b0], np.nan)).interpolate(limit_direction="both").to_numpy()  # noqa: E731
        W = body_axes(fill(A_all), fill(M_all), fs, fc)
        fwd = W["x"][s0 - a0:e0 - a0].copy()
        fwd[:, :2] = fwd[:, :2] @ rot.T  # magnetic -> true north
        right = W["y"][s0 - a0:e0 - a0]
        per_dive.append((s0, e0, (fwd, right)))
    in_dive_shallow = np.concatenate([np.abs(v[0][:, 2]) <= steep for (_, _, v) in per_dive if v is not None])
    prop_in_dives = np.concatenate([speed_prop[s0:e0] for (s0, e0, v) in per_dive if v is not None])
    shallow_ref = float(np.nanmedian(prop_in_dives[in_dive_shallow]))
    if not np.isfinite(shallow_ref):
        raise ValueError("no valid propeller speed at shallow pitch in any dive; cannot set the assumed typical speed")

    # pass 2: speed with fill, tracks, anchoring
    step_out = max(1, int(round(fs / run_cfg["output_hz"])))
    rows, tracks, val_pred, val_obs = [], [], [], []
    for did, (d, (s0, e0, v)) in enumerate(zip(dives.itertuples(), per_dive), start=1):
        sl = slice(s0, e0)
        n = e0 - s0
        ok = imu_ok[sl].copy()
        if v is None:
            fwd = np.full((n, 3), np.nan)
            right = np.full((n, 3), np.nan)
        else:
            fwd, right = v
        sinp = fwd[:, 2]
        fill_speed = np.where(np.abs(sinp) > steep, np.abs(dzdt[sl]) / np.abs(sinp), shallow_ref)
        fill_src = np.where(np.abs(sinp) > steep, 2, 3)
        sp = speed_prop[sl]
        k_val = np.isfinite(sp) & ok & (np.abs(sinp) > steep) & np.isfinite(fill_speed)
        val_pred.append(fill_speed[k_val])
        val_obs.append(sp[k_val])
        src = np.where(np.isfinite(sp), 1, np.where(np.isfinite(fill_speed), fill_src, 0))
        src = np.where(ok, src, 0)
        speed = np.where(src == 1, sp, np.where(src >= 2, fill_speed, np.nan))
        step = np.where((src > 0)[:, None], speed[:, None] * fwd, 0.0) / fs
        D = np.cumsum(step[:, :2], axis=0)
        vk = np.flatnonzero(src > 0)
        if len(vk) >= 2 * fs:
            Dfit, _, _ = fit_tracks(np.zeros((2, 2)), np.array([vk[0], vk[-1]]) / fs, D, fs)
            gap = D[vk[-1]] - D[vk[0]]
            dur = (vk[-1] - vk[0]) / fs
        else:
            Dfit, gap, dur = np.full((n, 2), np.nan), np.full(2, np.nan), np.nan
        raw = D - (D[vk[0]] if len(vk) else 0.0)
        path = float(np.sum(np.linalg.norm(step[:, :2], axis=1)))
        # pitch / roll / true heading of the body axes (deg) for the viewer
        pitch = np.degrees(np.arcsin(np.clip(sinp, -1, 1)))
        heading = np.degrees(np.arctan2(fwd[:, 1], fwd[:, 0])) % 360
        roll = np.degrees(np.arcsin(np.clip(-right[:, 2], -1, 1)))
        k_out = np.arange(0, n, step_out)
        latlon = llf2lalo(Dfit[k_out], anchor)
        tracks.append(pd.DataFrame({
            "datetime": times[s0 + k_out], "dive_id": did,
            "northing_m": Dfit[k_out, 0], "easting_m": Dfit[k_out, 1],
            "raw_northing_m": raw[k_out, 0], "raw_easting_m": raw[k_out, 1],
            "latitude": latlon[:, 0], "longitude": latlon[:, 1], "depth_m": depth[s0 + k_out],
            "speed_mps": speed[k_out], "speed_source": [SPEED_SOURCES[int(x)] for x in src[k_out]],
            "pitch_deg": pitch[k_out], "roll_deg": roll[k_out], "heading_deg": heading[k_out],
            "imu_ok": ok[k_out]}))
        rows.append(dict(
            dive_id=did, start=d.start.isoformat(), duration_s=round(n / fs, 1),
            max_depth_m=round(float(np.nanmax(depth[sl])), 1),
            imu_masked_frac=round(float((~ok).mean()), 3),
            speed_from_propeller=round(float((src == 1).mean()), 3),
            speed_from_depth_rate=round(float((src == 2).mean()), 3),
            speed_assumed_typical=round(float((src == 3).mean()), 3),
            mean_speed_mps=round(float(np.nanmean(speed[src > 0])), 2) if (src > 0).any() else np.nan,
            horiz_path_m=round(path, 1), raw_closure_gap_m=round(float(np.linalg.norm(gap)), 1),
            raw_closure_ratio=round(float(np.linalg.norm(gap) / path), 3) if path > 0 else np.nan,
            drift_mps=round(float(np.linalg.norm(gap) / dur), 3) if np.isfinite(dur) and dur > 0 else np.nan,
            drift_toward_deg=round(float(np.degrees(np.arctan2(-gap[1], -gap[0])) % 360), 0) if np.isfinite(gap).all() else np.nan))

    summary = pd.DataFrame(rows)
    track = pd.concat(tracks, ignore_index=True)
    pred, obs = np.concatenate(val_pred), np.concatenate(val_obs)
    in_dive = np.concatenate([np.arange(s0, e0) for (s0, e0, _) in per_dive])
    spinning = np.isfinite(speed_prop_raw[in_dive])
    metrics = dict(
        n_dives=int(len(summary)), n_dives_with_track=int(summary.raw_closure_gap_m.notna().sum()),
        declination_deg=decl, fs_hz=fs, shallow_ref_mps=shallow_ref,
        in_dive_propeller_stalled_frac=float(np.mean(counts[in_dive] == 0)),
        in_dive_propeller_missing_frac=float(np.mean(np.isnan(counts[in_dive]))),
        in_dive_underread_frac_of_spinning=float(np.mean(underread[in_dive][spinning])) if spinning.any() else None,
        depth_rate_fill_vs_propeller=dict(n_samples=int(len(obs)), mae_mps=float(np.mean(np.abs(pred - obs))) if len(obs) else None,
                                          bias_mps=float(np.mean(pred - obs)) if len(obs) else None),
        median_raw_closure_ratio=float(summary.raw_closure_ratio.median()),
        median_drift_mps=float(summary.drift_mps.median()),
        mean_drift_toward_deg=float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(summary.drift_toward_deg.dropna()))))) % 360))
    src_counts = track.speed_source.value_counts(normalize=True)
    metrics["speed_source_frac_in_dives"] = {k: float(src_counts.get(k, 0.0)) for k in SPEED_SOURCES.values()}

    out_dir = data_root / run_cfg["dataset_id"] / run_cfg["deployment_id"] / "outputs" / "dead_reckoning"
    out_dir.mkdir(exist_ok=True)
    track.to_csv(out_dir / f"{run_name}_dive_track.csv", index=False)
    summary.to_csv(out_dir / f"{run_name}_dive_summary.csv", index=False)
    meta = dict(run=run_name, config=run_cfg, anchor_lat_lon=anchor.tolist(),
                declination_source=f"WMM at {anchor.tolist()} on {dives.start.iloc[0].date()}",
                method_note=("tagtools body_axes forward axis (true north) x speed, per dive; fit_tracks anchored at "
                             "the first and last valid sample; depth from the depth signal"),
                metrics=metrics)
    (out_dir / f"{run_name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    plot_dives(out_dir / f"{run_name}_dive_tracks.png", run_name, track, summary, metrics)
    return metrics


def plot_dives(path: Path, run_name: str, track: pd.DataFrame, summary: pd.DataFrame, metrics: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw=dict(width_ratios=[1.3, 1]), constrained_layout=True)
    sc = None
    for _, g in track.groupby("dive_id"):
        ax.plot(g.easting_m, g.northing_m, color=grid, lw=0.6, zorder=1)
        sc = ax.scatter(g.easting_m, g.northing_m, c=g.depth_m, s=1, cmap="viridis_r", vmin=0,
                        vmax=float(track.depth_m.max()), zorder=2, linewidths=0)
    ax.plot(0, 0, marker="*", ms=14, color=ink, ls="none", label="dive hole (anchor)")
    fig.colorbar(sc, ax=ax, label="depth (m)", shrink=0.8)
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("easting (m)", color=ink)
    ax.set_ylabel("northing (m)", color=ink)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title(f"{metrics['n_dives_with_track']} of {metrics['n_dives']} dives, anchored at the hole", color=ink, fontsize=11)
    s = summary.dropna(subset=["drift_mps"])
    bx.scatter(s.drift_toward_deg, s.drift_mps, s=14 + 0.1 * s.duration_s, color="#2a78d6", alpha=0.8, linewidths=0)
    bx.set_xlim(0, 360)
    bx.set_xticks(range(0, 361, 90))
    bx.set_xlabel("raw closure drift toward (deg true; size = dive duration)", color=ink)
    bx.set_ylabel("drift removed by anchoring (m/s)", color=ink)
    bx.set_title(f"median drift {metrics['median_drift_mps']:.2f} m/s; mean direction {metrics['mean_drift_toward_deg']:.0f} deg",
                 color=ink, fontsize=11)
    for a in (ax, bx):
        a.grid(True, color=grid, lw=0.8)
        a.tick_params(colors=muted)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle(f"{run_name}: speed from propeller {metrics['speed_source_frac_in_dives']['propeller']:.0%}, depth rate "
                 f"{metrics['speed_source_frac_in_dives']['depth_rate_pitch']:.0%}, assumed "
                 f"{metrics['shallow_ref_mps']:.2f} m/s {metrics['speed_source_frac_in_dives']['assumed_typical']:.0%}",
                 color=ink, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True)
    a = p.parse_args()
    cfg, _, _ = load_combined_config(config_path=a.config)
    print(f"[07b_dive_dead_reckoning] {a.run_name}: {json.dumps(run(cfg, a.run_name), default=str)}")


if __name__ == "__main__":
    main()
