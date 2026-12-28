"""Step 07 (optional): dead-reckoned track from tag heading + an external speed, georeferenced to a GPS fix.

Uses the tagtools ports in ``pyologger/process_data/dead_reckoning.py`` (htrack / ptrack / m2h / body_axes /
fix_offset_3d / lalo2llf). Generic: any deployment with accelerometer + magnetometer, a step-03 abar0, and a
location signal for the origin / speed. Writes into <deployment>/outputs/dead_reckoning/:
    <run>_track.csv     per tag sample: datetime, northing/easting (m), lat/lon, heading, speed; plus the
                        anchored (fit_tracks) track when anchors are given
    <run>_track.png     map (GPS, free-running DR, anchored DR) and heading vs GPS course
    <run>_meta.json     every setting and fitted value, agreement metrics

Config (config.yaml):
    dead_reckoning_runs:
      <name>:
        dataset_id: ...
        deployment_id: ...
        start_time: "2026-10-24 10:33:17+13:00"
        end_time: "2026-10-24 10:46:05+13:00"
        method: htrack                 # htrack (heading only, tagtools htrack) | ptrack (along body axis)
        fc_hz: 0.2                     # low-pass for heading (tagtools default 0.2 Hz)
        tag_axes_fru: {forward: "+x", right: "-y", up: "+z"}   # step-03 (levelled) tag axes -> FRU
        mag_axis_map: {x: "+y", y: "+x", z: "-z"}  # magnetometer axes in the accelerometer frame (null = same)
        mag_offset_window: null        # or {deployment_id, start_time, end_time}: tagtools fix_offset_3d there
        location_signal: location      # GPS: speed (and, if fitted, mounting yaw); also the comparison track
        speed_window_s: 10             # speed (and course) = GPS displacement over this centred window
        mounting_yaw: {deg: 0}         # tag forward axis -> direction of travel; 0 for an aligned tag, or
                                       # {fit_window: ["...", "..."], min_speed_mps: 0.5} to fit it to GPS course
        origin: {location: deployment} # or {lat: ..., lon: ...}; the track starts here at start_time
        anchors:                       # known positions; [] = free-running only. tagtools fit_tracks between them
          - {time: "...", location: deployment}   # or {time, location: <Location DB "Location ID">} or {time, lat, lon}

    Heading = tagtools m2h magnetic heading + declination + mounting yaw. Declination comes from the
    deployment location (the attachment procedure's Location record, ``deployment_info``) and the
    recording date, via the same MagneticFieldCalculator (WMM) as step 03; it never uses the GPS.

    python workflows/07_dead_reckoning.py --config config.yaml --run-name <name>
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

from pyologger.process_data.dead_reckoning import (  # noqa: E402
    AXIS_LETTERS,
    fit_tracks,
    fix_offset_3d,
    frame_to_fru,
    htrack,
    lalo2llf,
    llf2lalo,
    m2h,
    ptrack,
)
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402

RUN_KEYS = ("dataset_id", "deployment_id", "start_time", "end_time", "method", "fc_hz", "tag_axes_fru",
            "mag_axis_map", "mag_offset_window", "location_signal", "speed_window_s", "mounting_yaw", "origin",
            "anchors")
MAX_LEVELLING_RESIDUAL_G = 0.01
# magnetic disturbance flag: field strength more than this fraction away from the heading-fit-window median
# (Earth's field is constant over a walk; buildings, vehicles and steel change it and bend heading)
MAG_DISTURBANCE_FRAC = 0.25
# categorical slots 1 and 2 of the reference data-viz palette
DR_COLOUR, GPS_COLOUR, ANCHORED_COLOUR = "#2a78d6", "#eb6834", "#1baf7a"  # slots 1-3, validated all-pairs


# ---------------------------------------------------------------- inputs
def load_data_pkl(data_root: Path, dataset_id: str, deployment_id: str):
    with open(data_root / dataset_id / deployment_id / "outputs" / "data.pkl", "rb") as fh:
        return pickle.load(fh)


def step03_levelling(data_root: Path, dataset_id: str, deployment_id: str, data_pkl) -> np.ndarray:
    """The tag->animal rotation W of step 03 (pyologger.calibrate_data.tag2animal), rebuilt from the logged
    abar0 and checked against corrected_acc, so raw magnetometer data can be put in the same frame."""
    entries = json.loads((data_root / dataset_id / "parameter_log.json").read_text())
    entry = next(e for e in entries if e["deployment_id"] == deployment_id)
    abar = np.array([float(v) for v in entry["03_tagtoanimal_settings"]["abar0"].split(",")])
    abar /= np.linalg.norm(abar)
    p0, r0 = -np.arcsin(abar[0]), np.arctan2(abar[1], abar[2])
    rot_p = np.array([[np.cos(p0), 0, np.sin(p0)], [0, 1, 0], [-np.sin(p0), 0, np.cos(p0)]])
    rot_r = np.array([[1, 0, 0], [0, np.cos(r0), -np.sin(r0)], [0, np.sin(r0), np.cos(r0)]])
    W = (rot_p @ rot_r).T
    raw = data_pkl.signal_data["accelerometer"][["ax", "ay", "az"]].to_numpy()
    corrected = data_pkl.signal_data["corrected_acc"][["ax", "ay", "az"]].to_numpy()
    residual = np.abs(raw @ W - corrected).max()
    if residual > MAX_LEVELLING_RESIDUAL_G:
        raise ValueError(f"abar0 {abar} does not reproduce corrected_acc (max residual {residual:.3f} g); "
                         "rerun step 03 or check the parameter_log")
    return W


def remap_axes(X: np.ndarray, axis_map: dict[str, str] | None) -> np.ndarray:
    """New axis k = sign * old axis, e.g. {x: "+y", y: "+x", z: "-z"} (a sensor mounted rotated in the logger)."""
    if axis_map is None:
        return X
    cols = []
    for key in ("x", "y", "z"):
        spec = axis_map[key]
        cols.append((1.0 if spec[0] == "+" else -1.0) * X[:, AXIS_LETTERS[spec[1]]])
    out = np.column_stack(cols)
    if sorted(axis_map[k][1] for k in "xyz") != ["x", "y", "z"]:
        raise ValueError(f"mag_axis_map {axis_map} must use each axis once")
    return out


def gps_track(data_pkl, signal: str, tz: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    loc = data_pkl.signal_data[signal].copy()
    loc["datetime"] = pd.to_datetime(loc.datetime).dt.tz_convert(tz)
    loc = loc[(loc.datetime >= start) & (loc.datetime <= end)].reset_index(drop=True)
    if len(loc) < 3:
        raise ValueError(f"{signal} has {len(loc)} fixes in {start} - {end}")
    return loc


def displacement_rate(fix_t: np.ndarray, NE: np.ndarray, t: np.ndarray, window_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Speed (m/s) and course (rad, clockwise from north) at times t from the displacement between the
    linearly interpolated positions at t -+ window/2 (clipped to the fix span)."""
    lo = np.clip(t - window_s / 2, fix_t[0], fix_t[-1])
    hi = np.clip(t + window_s / 2, fix_t[0], fix_t[-1])
    d = np.column_stack([np.interp(hi, fix_t, NE[:, j]) - np.interp(lo, fix_t, NE[:, j]) for j in range(2)])
    dt = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.where(dt > 0, np.linalg.norm(d, axis=1) / dt, np.nan)
    return speed, np.arctan2(d[:, 1], d[:, 0])


def declination_deg(latitude: float, longitude: float, date: pd.Timestamp) -> float:
    """Magnetic declination (deg east) from the World Magnetic Model, as in step 03 (tag2animal)."""
    from magnetic_field_calculator import MagneticFieldCalculator
    result = MagneticFieldCalculator().calculate(latitude=latitude, longitude=longitude,
                                                 date=date.strftime("%Y-%m-%d"))
    return float(result["field-value"]["declination"]["value"])


def load_location_db(data_root: Path) -> pd.DataFrame:
    """Location DB from the Notion metadata snapshot that step 00 uses (00_Metadata/metadata_snapshot.pkl)."""
    with open(data_root / "00_Metadata" / "metadata_snapshot.pkl", "rb") as fh:
        return pickle.load(fh)["metadata_obj"].metadata["location_DB"]


def resolve_position(spec: dict, deployment_info: dict, location_db: pd.DataFrame) -> np.ndarray:
    """[lat, lon] from {location: deployment} (the attachment procedure's Location), {location: <Location ID>}
    (a Location DB record) or {lat, lon}."""
    if spec.get("location") == "deployment":
        return np.array([float(deployment_info["Deployment Latitude"]), float(deployment_info["Deployment Longitude"])])
    if "location" in spec:
        row = location_db[location_db["Location ID"] == spec["location"]]
        if len(row) != 1:
            raise ValueError(f"Location ID {spec['location']!r} matches {len(row)} Location DB records (need 1); "
                             "refresh the metadata snapshot after adding it in Notion")
        return row[["Latitude", "Longitude"]].to_numpy(dtype=float)[0]
    return np.array([float(spec["lat"]), float(spec["lon"])])


def circ_mean(a: np.ndarray) -> float:
    return float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


# ---------------------------------------------------------------- run
def run(cfg: dict, run_name: str, out_dir: Path | None = None) -> dict:
    run_cfg = cfg["dead_reckoning_runs"][run_name]
    missing = [k for k in RUN_KEYS if k not in run_cfg]
    if missing:
        raise KeyError(f"dead_reckoning_runs.{run_name} missing required keys {missing}")
    data_root = Path(cfg["paths"]["local_private_data"])
    dp = load_data_pkl(data_root, run_cfg["dataset_id"], run_cfg["deployment_id"])
    tz = dp.deployment_info["Time Zone"]
    start, end = pd.Timestamp(run_cfg["start_time"]), pd.Timestamp(run_cfg["end_time"])

    W = step03_levelling(data_root, run_cfg["dataset_id"], run_cfg["deployment_id"], dp)
    acc = dp.signal_data["accelerometer"].set_index("datetime")[["ax", "ay", "az"]]
    mag = dp.signal_data["magnetometer"].set_index("datetime")[["mx", "my", "mz"]]
    if not acc.index.equals(mag.index):
        raise ValueError("accelerometer and magnetometer must share timestamps")
    imported_remap = {m.get("axis_remap") and str(m["axis_remap"])
                      for m in dp.signal_info["magnetometer"]["metadata"].values()} - {None}
    if imported_remap and run_cfg["mag_axis_map"] is not None:
        raise ValueError(f"magnetometer axes were already remapped at import ({imported_remap}); "
                         "set mag_axis_map: null for this run")
    offset = np.zeros(3)
    if run_cfg["mag_offset_window"] is not None:
        w = run_cfg["mag_offset_window"]
        src = load_data_pkl(data_root, run_cfg["dataset_id"], w["deployment_id"])
        m = src.signal_data["magnetometer"].set_index("datetime")[["mx", "my", "mz"]]
        _, offset = fix_offset_3d(remap_axes(m.loc[w["start_time"]:w["end_time"]].to_numpy(), run_cfg["mag_axis_map"]))
    sel = (acc.index >= start) & (acc.index <= end)
    times = acc.index[sel]
    fs = 1e9 / float(np.median(np.diff(times.asi8)))
    A = frame_to_fru(acc.to_numpy()[sel] @ W, run_cfg["tag_axes_fru"])
    M = frame_to_fru((remap_axes(mag.to_numpy()[sel], run_cfg["mag_axis_map"]) + offset) @ W, run_cfg["tag_axes_fru"])

    gps = gps_track(dp, run_cfg["location_signal"], tz, start, end)
    location_db = load_location_db(data_root)
    origin = resolve_position(run_cfg["origin"], dp.deployment_info, location_db)
    gps_NE = lalo2llf(gps[["latitude", "longitude"]].to_numpy(), origin)
    t0 = times[0]
    fix_t = (gps.datetime - t0).dt.total_seconds().to_numpy()
    t = (times - t0).total_seconds().to_numpy()
    decl = declination_deg(origin[0], origin[1], start)
    speed, course = displacement_rate(fix_t, gps_NE, t, run_cfg["speed_window_s"])

    fc = run_cfg["fc_hz"]
    raw_heading = m2h(M, A, fs, fc)
    field = np.linalg.norm(M, axis=1)
    true_heading = raw_heading + np.radians(decl)
    my = run_cfg["mounting_yaw"]
    if "deg" in my:
        mount, fit_info = np.radians(my["deg"]), "config"
        field_ref = float(np.median(field))
    else:
        a, b = (pd.Timestamp(x) for x in my["fit_window"])
        k = (times >= a) & (times <= b) & (speed >= my["min_speed_mps"])
        if k.sum() < fs * 10:
            raise ValueError(f"only {k.sum()} samples moving >= {my['min_speed_mps']} m/s in the mounting-yaw fit window")
        mount = circ_mean(course[k] - true_heading[k])
        fit_info = f"GPS course over {a} - {b} ({k.sum() / fs:.0f} s moving)"
        field_ref = float(np.median(field[k]))
    h_off = np.radians(decl) + mount
    if run_cfg["method"] == "htrack":
        T, heading = htrack(A, M, speed, fs, fc, h_off)
    elif run_cfg["method"] == "ptrack":
        if h_off != 0:
            raise ValueError("ptrack has no heading offset input (declination / mounting yaw); use htrack")
        T, heading = ptrack(A, M, speed, fs, fc)[:, :2], raw_heading
    else:
        raise ValueError(f"method must be htrack|ptrack, got {run_cfg['method']!r}")
    T = T - T[0]  # georeference: the track starts at the origin at start_time
    latlon = llf2lalo(T, origin)
    anchored = None
    if run_cfg["anchors"]:
        anchor_t = np.array([(pd.Timestamp(a["time"]) - times[0]).total_seconds() for a in run_cfg["anchors"]])
        anchor_NE = lalo2llf(np.array([resolve_position(a, dp.deployment_info, location_db)
                                       for a in run_cfg["anchors"]]), origin)
        anchored, _, _ = fit_tracks(anchor_NE, anchor_t, T - T[0], fs)

    # agreement with the GPS track (which supplied only the origin, the speed and the heading offset)
    def errors(track: np.ndarray) -> np.ndarray:
        at_fix = np.column_stack([np.interp(fix_t, t, track[:, j]) for j in range(2)])
        return np.linalg.norm(at_fix - gps_NE, axis=1)

    err = errors(T)
    moving = speed >= 0.5
    field_rel = field / field_ref
    disturbed = np.abs(field_rel - 1) > MAG_DISTURBANCE_FRAC
    dh = np.angle(np.exp(1j * (np.unwrap(heading) - np.unwrap(course))))
    rate_r = float(np.corrcoef(np.gradient(np.unwrap(heading[moving])), np.gradient(np.unwrap(course[moving])))[0, 1])
    metrics = dict(
        duration_s=float(t[-1] - t[0]), gps_fixes=int(len(gps)),
        gps_path_m=float(np.sum(np.linalg.norm(np.diff(gps_NE, axis=0), axis=1))),
        dr_path_m=float(np.nansum(np.linalg.norm(np.diff(T, axis=0), axis=1))),
        end_error_m=float(err[-1]), max_error_m=float(err.max()), median_error_m=float(np.median(err)),
        heading_vs_course_median_abs_deg=float(np.degrees(np.median(np.abs(dh[moving])))),
        heading_rate_vs_course_rate_r=rate_r,
        mag_disturbed_fraction=float(disturbed.mean()),
        heading_vs_course_median_abs_deg_undisturbed=float(np.degrees(np.median(np.abs(dh[moving & ~disturbed]))))
        if (moving & ~disturbed).any() else None,
        heading_vs_course_median_abs_deg_disturbed=float(np.degrees(np.median(np.abs(dh[moving & disturbed]))))
        if (moving & disturbed).any() else None,
    )
    if anchored is not None:
        err_a = errors(anchored)
        metrics.update(anchored_median_error_m=float(np.median(err_a)), anchored_max_error_m=float(err_a.max()))

    out_dir = out_dir or data_root / run_cfg["dataset_id"] / run_cfg["deployment_id"] / "outputs" / "dead_reckoning"
    out_dir.mkdir(exist_ok=True)
    pd.DataFrame({"datetime": times, "t_s": t, "northing_m": T[:, 0], "easting_m": T[:, 1],
                  "latitude": latlon[:, 0], "longitude": latlon[:, 1], "heading_deg": np.degrees(heading) % 360,
                  "speed_mps": speed, "mag_field_rel": field_rel, "mag_disturbed": disturbed,
                  **({} if anchored is None else {
                      "anchored_northing_m": anchored[:, 0], "anchored_easting_m": anchored[:, 1],
                      "anchored_latitude": llf2lalo(anchored, origin)[:, 0],
                      "anchored_longitude": llf2lalo(anchored, origin)[:, 1]})}).to_csv(out_dir / f"{run_name}_track.csv", index=False)
    meta = dict(run=run_name, config=run_cfg, origin_lat_lon=origin.tolist(), origin_time=str(t0), fs_hz=fs,
                mag_offset_fix_offset_3d=offset.tolist(), declination_deg=decl,
                declination_source=f"WMM at deployment location {origin.tolist()} on {start.date()}",
                mounting_yaw_deg=float(np.degrees(mount)), mounting_yaw_source=fit_info, metrics=metrics,
                method_note="tagtools htrack: m2h magnetic heading + declination + mounting yaw, times speed")
    (out_dir / f"{run_name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    plot_track(out_dir / f"{run_name}_track.png", run_name, T, gps_NE, t, heading, course, moving, metrics,
               decl, float(np.degrees(mount)), disturbed, anchored, anchor_NE if anchored is not None else None)
    return dict(declination_deg=decl, mounting_yaw_deg=float(np.degrees(mount)), mag_offset=offset.round(3).tolist(),
                **metrics)


def plot_track(path: Path, run_name: str, T: np.ndarray, gps_NE: np.ndarray, t: np.ndarray, heading: np.ndarray,
               course: np.ndarray, moving: np.ndarray, metrics: dict, decl_deg: float, mount_deg: float,
               disturbed: np.ndarray, anchored: np.ndarray | None, anchor_NE: np.ndarray | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw=dict(width_ratios=[1, 1.3]),
                                 constrained_layout=True)
    ax.plot(gps_NE[:, 1], gps_NE[:, 0], color=GPS_COLOUR, lw=2, marker="o", ms=3, label="GPS (Garmin GPX)")
    ax.plot(T[:, 1], T[:, 0], color=DR_COLOUR, lw=2, label="Dead-reckoned, free-running (tag heading + GPS speed)")
    if anchored is not None:
        ax.plot(anchored[:, 1], anchored[:, 0], color=ANCHORED_COLOUR, lw=2,
                label="Dead-reckoned, anchored (fit_tracks)")
        ax.plot(anchor_NE[:, 1], anchor_NE[:, 0], marker="D", ms=7, color=ANCHORED_COLOUR, mec=ink, ls="none",
                label="Anchors (Location DB)")
    ax.plot(0, 0, marker="*", ms=16, color=ink, ls="none", label="Start: deployment location (Crary, McMurdoStation)")
    ax.plot(gps_NE[-1, 1], gps_NE[-1, 0], marker="s", ms=8, color=GPS_COLOUR, ls="none")
    ax.plot(T[-1, 1], T[-1, 0], marker="s", ms=8, color=DR_COLOUR, ls="none")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("easting (m)", color=ink)
    ax.set_ylabel("northing (m)", color=ink)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9)
    wrap = lambda a: np.where(np.abs(np.diff(a, prepend=a[0])) > 180, np.nan, a)  # noqa: E731
    deg = lambda a: (np.degrees(a) + 360) % 360  # noqa: E731
    bx.plot(t, wrap(np.where(moving, deg(course), np.nan)), color=GPS_COLOUR, lw=2, label="GPS course")
    bx.plot(t, wrap(deg(heading)), color=DR_COLOUR, lw=1.5,
            label=f"Tag heading (declination {decl_deg:+.1f}, mounting yaw {mount_deg:+.0f} deg)")
    bx.fill_between(t, 0, 360, where=disturbed, color=grid, alpha=0.8, lw=0, step="mid")
    bx.set_ylim(0, 360)
    bx.set_yticks(range(0, 361, 90))
    bx.set_xlabel("time since start (s)", color=ink)
    bx.set_ylabel("heading, clockwise from north (deg)", color=ink)
    bx.legend(loc="upper right", frameon=False, fontsize=9)
    bx.text(0.01, 0.01, f"shaded: magnetic field strength differs > {MAG_DISTURBANCE_FRAC:.0%} from the heading-fit "
            "window (heading less reliable)", transform=bx.transAxes, color=muted, fontsize=8)
    for a in (ax, bx):
        a.grid(True, color=grid, lw=0.8)
        a.tick_params(colors=muted)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(grid)
    anchored_txt = (f"; anchored median {metrics['anchored_median_error_m']:.0f} m, max "
                    f"{metrics['anchored_max_error_m']:.0f} m" if "anchored_median_error_m" in metrics else "")
    fig.suptitle(f"{run_name}: free-running end error {metrics['end_error_m']:.0f} m, median "
                 f"{metrics['median_error_m']:.0f} m{anchored_txt}\n"
                 f"path DR {metrics['dr_path_m']:.0f} m vs GPS {metrics['gps_path_m']:.0f} m; "
                 f"|heading - course| median {metrics['heading_vs_course_median_abs_deg']:.0f} deg",
                 color=ink, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", required=True)
    a = p.parse_args()
    cfg, _, _ = load_combined_config(config_path=a.config)
    print(f"[07_dead_reckoning] {a.run_name}: {json.dumps(run(cfg, a.run_name), default=str)}")


if __name__ == "__main__":
    main()
