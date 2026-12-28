"""
Heartbeat Review (Dash)
-----------------------
One page for manually reviewing step-05 heartbeats on full-resolution ECG, with the broad-bandpass
and smoothed detection signals of step 05 underneath. Auto and manual marks are drawn as separate layers
(manual ring outside the auto ring), so you can see where your review agrees with the detector.

Hover the ECG: the nearest beat is ringed and a hint says what a click or key does to it.
  click                  auto beat -> manual (confirmed) -> removed -> manual ...; empty ECG: add a beat at the ringed peak
  K / M                  accept or confirm / remove the hovered beat;   J / L  nudge it to the previous / next peak
  hold A                 confirm brush: every auto-accepted beat the circle touches becomes manual ([ / ] size)
  Space / Shift+Space    confirm the page's unmarked kept beats, mark it reviewed, next page (sliver of overlap) / back
  G                      pick up where I left off: the end of the run of manual beats from the view's left edge
  U ... U, Shift+U       mark ECG unusable from here to there (U on a suggested gap accepts it) / remove a span
  <- / -> , swipe        pan half a window;  1 / 2 / 3  window = 10 s / 30 s / 2 min
  = / -                  temporary zoom to 5 s at the cursor / back to the previous view (stackable)
  Z / S / C              undo / save annotations / copy the change list (annotations also autosave)
  Esc                    cancel a gap start; give the keys back from a focused field

Edits are applied in the browser at once and sent to the server in the background (assets/review.js),
so a click never waits for a redraw. The server journals every edit to outputs/heartbeat_review_journal.pkl.
The durable record is 01_raw-data/{deployment}_01_GUI_Notes.xlsx: DataReader.import_notes re-attaches it
in step 00, so the review survives regenerating data.pkl (see pyologger.process_data.beat_review).

Run (root EcoViz_DiveDB venv, CWD pyologger/), then pick dataset -> deployment -> Load in the top bar:
    ../venv/bin/python dash/hr_review/hr_review_app.py [--dataset D --deployment X] [--model m.joblib] [--port 8503]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import re
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ClientsideFunction, Dash, Input, Output, Patch, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots
from plotly_resampler import FigureResampler, MinMaxLTTB

_PYOLOGGER_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PYOLOGGER_ROOT))

from pyologger.process_data import beat_model as bm  # noqa: E402
from pyologger.process_data import beat_review as br  # noqa: E402
from pyologger.process_data.peak_detect import DETECTION_DEFAULTS, filter_stages, highpass_filter_chunked  # noqa: E402
from pyologger.calibrate_data.zoc import find_dives  # noqa: E402
from pyologger.utils.chunk_manager import load_chunks  # noqa: E402
from pyologger.utils.folder_manager import load_configuration  # noqa: E402
from pyologger.utils.param_manager import ParamManager  # noqa: E402

# ── palette (dark-blue theme shared with peak_detect_app / mini-dash; signal colours from color_mappings.json)
THEME = {"paper": "#0a2b42", "plot": "#08263a", "text": "#d1e5fa", "muted": "#8eb0cb",
         "grid": "rgba(115,169,196,0.18)", "zero": "rgba(255,255,255,0.2)"}
COLORS = {
    "kept_auto": "#4caf50",      # heartbeat_auto_detect_accepted (step 05)
    "kept_suggested": "#19c3c3", # heartbeat_auto_detect_suggested
    "kept_manual": "#2196f3",    # heartbeat_manual_ok
    "rej_auto": "#f44336",       # heartbeat_auto_detect_rejected
    "rej_manual": "#d060a0",     # heartbeat_manual_reject
    "suggest": "#ff9800",        # model: missed beat
    "doubt": "#FFD000",          # model: doubtful kept beat
    "reviewed": "rgba(170, 240, 170, 0.10)",
    "qc": "rgba(255, 138, 128, 0.16)",
    "raw_gap": "rgba(142, 176, 203, 0.18)",
    "unusable": "rgba(255, 82, 82, 0.30)",   # ECG unusable (manual); step-05 suggestions use "qc"
    "dive": "rgba(108, 161, 195, 0.28)",   # ECG blanked at import (corrupted logger pages)
    "view": "rgba(149, 204, 254, 0.35)",
    "checked": "#00e5ff",        # overview: depth dots where beats were manually kept; HR row: manual HR line
}
SIGNAL_COLORS = json.load(open(_PYOLOGGER_ROOT / "color_mappings.json"))
DEPTH_COLOR = "#6CA1C3"  # light depth tone (streamlit color_mapping); color_mappings depth #1c3d51 vanishes on navy
BROAD_COLOR = "#c9a0ff"
DETECT_COLOR = "#ffb86b"

WINDOWS_S = {"1": 10, "2": 30, "3": 120}
ZOOM_S = 5.0                     # "=": temporary zoom to this many seconds around the cursor; "-" goes back
MARKER_LANE_FRAC = 0.10         # "markers in a lane": ECG-row markers sit this fraction of the view's ECG range above its max
ECG_HP_HZ = 1.0                  # display-only high-pass of the ECG row (checkbox, on by default); the model,
                                 # snapping and the filter rows always use the raw ECG
MAX_MARKER_VIEW_S = 180          # beyond this, markers and filter rows are hidden and HR is binned
CLICK_BEAT_TOL_S = 0.12          # a click this close to a beat acts on it instead of adding one
SNAP_RADIUS_S = 0.25             # click-to-add looks for R peaks this far either side
NUDGE_MAX_S = 0.30               # J / L move a beat at most this far
CAND_MIN_DIST_S = 0.04           # candidate R peaks (snap / nudge targets) are at least this far apart
EDIT_TOL_NS = int(0.002e9)       # the browser sends beat times as local ms floats; match within 2 ms
VIEW_PAD_S = 10                  # beats / filter context fetched beyond the view
FILTER_MAX_POINTS = 6000         # min-max decimation of the filter rows
SUGGEST_P, DOUBT_P = 0.8, 0.2
RETRAIN_EVERY = 5
JOURNAL_DEBOUNCE_S = 1.0
MAX_TRAIN_PER_CLASS = 20_000
OVERVIEW_BIN_S = 10
AUTO_LAYER = {"accepted": "kept_auto", "suggested": "kept_suggested", "rejected": "rej_auto"}
MANUAL_LAYER = {"ok": "kept_manual", "reject": "rej_manual"}
MARKER_TRACES = ["kept_auto", "kept_suggested", "kept_manual", "rej_auto", "rej_manual", "suggest", "doubt"]
# figure trace order: 0 ECG (row 1, resampled) | markers (row 1) | HR (row 4) | broad BP (row 2) |
# detection (row 3) | hover ring (row 1). review.js relies on these indices via view-data["traces"].
TR = {"ecg": 0, **{k: 1 + i for i, k in enumerate(MARKER_TRACES)}}
TR.update(hr_manual=len(TR), hr=len(TR) + 1, broad=len(TR) + 2, detect=len(TR) + 3,
          dots_broad=len(TR) + 4, dots_detect=len(TR) + 5, depth=len(TR) + 6, ring=len(TR) + 7)
DOT_ROWS = {"dots_broad": "broad", "dots_detect": "detect"}   # beat dots on the two filter rows
DOT_STACK_FRAC = 0.12            # a second mark at the same beat sits this fraction of the row's range higher
SIGNAL_ROWS = 3                  # ECG, broad bandpass, detection signal; row 4 is HR
HR_CONTEXT = 5                   # the HR row spans this many view widths, centred on the view
PAGE_OVERLAP_FRAC = 0.15         # Space: the next page keeps this much of the old page at its left edge ...
PAGE_OVERLAP_MAX_FRAC = 0.5      # ... extended to hold the last 2 kept beats seen, but never past half a page
# Row domains (paper y, top row first). The wider gap above HR leaves room for row 3's time labels
# and the dashed connectors from the view edges to the HR row's matching band.
ROW_DOMAINS = [(0.58, 1.0), (0.435, 0.56), (0.29, 0.415), (0.0, 0.21)]   # ECG, broad, detect, HR (+ depth on y5)
CONNECTOR_TOP = 0.25             # just below row 3's tick labels
HR_BAND_FILL = "rgba(149, 204, 254, 0.13)"
HR_ROW_BG = "rgba(255, 255, 255, 0.035)"
FILTER_ARGS = {  # filter_stages() argument <- step-05 config key
    "broad_lowcut": "BROAD_LOW_CUTOFF", "broad_highcut": "BROAD_HIGH_CUTOFF",
    "narrow_lowcut": "NARROW_LOW_CUTOFF", "narrow_highcut": "NARROW_HIGH_CUTOFF", "filter_order": "FILTER_ORDER",
    "spike_threshold": "SPIKE_THRESHOLD", "smooth_sec_multiplier": "SMOOTH_SEC_MULTIPLIER",
    "window_size_multiplier": "WINDOW_SIZE_MULTIPLIER", "normalization_noise": "NORMALIZATION_NOISE",
    "enable_bandpass": "enable_bandpass", "enable_spike_removal": "enable_spike_removal",
    "enable_absolute": "enable_absolute", "enable_smoothing": "enable_smoothing",
    "enable_normalization": "enable_normalization",
}
DETECTION_KEYS = list(FILTER_ARGS.values()) + ["PEAK_HEIGHT", "DETECTION_DERIVATIVE_CHANNELS"]

LOCK = threading.RLock()
S: dict = {}   # single-user review state for the loaded deployment, filled by load()
APP = {"gen": 0, "loading": "", "loaded": ""}   # survives reloads: load generation, progress text, loaded name
DEPLOYMENT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_[a-z]+-\d+", re.IGNORECASE)


# ── loading ──────────────────────────────────────────────────────────────────

def _first_channel(df: pd.DataFrame) -> str:
    return next(c for c in df.columns if c != "datetime")


def _detection_params(pm: ParamManager) -> tuple[dict, list[tuple[int, int, dict]]]:
    """Step-05 filter / threshold settings (config value, else DETECTION_DEFAULTS, as step 05 resolves them)
    and the per-chunk overrides as (start, end UTC ns, override)."""
    raw = pm.get_from_config(DETECTION_KEYS, section="hr_peak_detection_settings")
    base = {k: raw[k] if raw[k] is not None else DETECTION_DEFAULTS[k] for k in DETECTION_KEYS}
    chunks = []
    for c in load_chunks(pm) or []:
        if c.get("params_override"):
            s, e = (pd.Timestamp(c[k]).tz_convert("UTC").value for k in ("start", "end"))
            chunks.append((s, e, {k: v for k, v in c["params_override"].items() if v is not None}))
    return base, chunks


CACHE_VERSION = 1
AUTOSAVE_S = 30             # annotations autosave this long after the last unsaved change (and on every Space / G)
MIN_GAP_S = 0.2             # shortest ECG-unusable span the U key will create
DIVE_MIN_DEPTH_M = 2.0      # a dive: >= this far below the local surface level ...
DIVE_MIN_DURATION_S = 10.0  # ... for at least this long
SURFACE_WINDOW_S = 1800     # local surface level = rolling 5th percentile of depth over this window


def _cache_paths(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    return out_dir / "hr_review_cache.npz", out_dir / "hr_review_cache_events.pkl"


def _pkl_stamp(pkl_path: pathlib.Path) -> list[int]:
    st = pkl_path.stat()
    return [int(st.st_mtime_ns), int(st.st_size)]


def read_cache(out_dir: pathlib.Path, pkl_path: pathlib.Path) -> dict | None:
    """The app's slice of data.pkl (ECG, depth, events, tz) if the cache was built from this exact data.pkl."""
    npz_path, ev_path = _cache_paths(out_dir)
    if not (npz_path.exists() and ev_path.exists()):
        return None
    z = np.load(npz_path)
    meta = json.loads(str(z["meta"]))
    if meta["version"] != CACHE_VERSION or meta["pkl_stamp"] != _pkl_stamp(pkl_path):
        return None
    ecg_t = (np.arange(meta["ecg_n"], dtype=np.int64) * meta["ecg_dt"] + meta["ecg_t0"]) if "ecg_t" not in z else z["ecg_t"]
    return {"tz": meta["tz"], "fs": meta["fs"], "depth_key": meta["depth_key"], "ecg_t": ecg_t, "ecg_y": z["ecg_y"],
            "depth_t": z["depth_t"], "depth_y": z["depth_y"], "events": pd.read_pickle(ev_path)}


def write_cache(out_dir: pathlib.Path, pkl_path: pathlib.Path, src: dict) -> None:
    """Store the app's slice of data.pkl; a regular ECG clock is stored as start + step (no time array)."""
    npz_path, ev_path = _cache_paths(out_dir)
    meta = {"version": CACHE_VERSION, "pkl_stamp": _pkl_stamp(pkl_path), "tz": src["tz"], "fs": src["fs"],
            "depth_key": src["depth_key"]}
    arrays = {"ecg_y": src["ecg_y"], "depth_t": src["depth_t"], "depth_y": src["depth_y"]}
    d = np.diff(src["ecg_t"])
    if len(d) and (d == d[0]).all():
        meta.update(ecg_t0=int(src["ecg_t"][0]), ecg_dt=int(d[0]), ecg_n=len(src["ecg_t"]))
    else:
        arrays["ecg_t"] = src["ecg_t"]
    tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    src["events"].to_pickle(ev_path)
    os.replace(tmp, npz_path)   # written last: a half-written cache never validates


def source_from_pkl(data_pkl) -> dict:
    ecg_df = data_pkl.signal_data["ecg"]
    depth_key = next(k for k in ("depth", "pressure") if k in data_pkl.signal_data)
    dd = data_pkl.signal_data[depth_key]
    return {"tz": data_pkl.deployment_info["Time Zone"], "fs": float(data_pkl.signal_info["ecg"]["sampling_frequency"]),
            "depth_key": depth_key, "ecg_t": br.utc_ns(ecg_df["datetime"]),
            "ecg_y": ecg_df[_first_channel(ecg_df)].to_numpy(np.float32),
            "depth_t": br.utc_ns(dd["datetime"]), "depth_y": dd[_first_channel(dd)].to_numpy(np.float64),
            "events": data_pkl.event_data}


def dive_spans(depth_t: np.ndarray, depth_y: np.ndarray, tz: str) -> list[tuple[int, int]]:
    """Dives for shading the depth row: depth relative to a rolling surface level (5th percentile over
    SURFACE_WINDOW_S, so an un-zeroed sensor still works), then step 01's find_dives on that at 1 Hz."""
    s = pd.Series(depth_y, index=pd.to_datetime(depth_t, utc=True)).resample("1s").mean().interpolate(limit=30)
    s = s.dropna()
    if len(s) < 60:
        return []
    surface = s.rolling(SURFACE_WINDOW_S, center=True, min_periods=60).quantile(0.05)
    rel = (s - surface).to_numpy()
    dives = find_dives(depth_series=np.nan_to_num(rel), datetime_data=pd.Series(s.index),
                       min_depth_threshold=DIVE_MIN_DEPTH_M, sampling_rate=1, duration_threshold=DIVE_MIN_DURATION_S)
    if dives.empty:
        return []
    return br.merge_spans(list(zip(dives["start_time"].map(lambda x: x.value).tolist(),
                                   dives["end_time"].map(lambda x: x.value).tolist())))


def load(dataset: str, deployment: str, model_path: str | None) -> None:
    _, data_dir, _, _ = load_configuration()
    dep_dir = next(p for p in sorted(pathlib.Path(data_dir, dataset).iterdir())
                   if p.is_dir() and (p.name == deployment or p.name.startswith(deployment + "_")))
    out_dir = dep_dir / "outputs"
    pkl_path = out_dir / "data.pkl"
    src, data_pkl = read_cache(out_dir, pkl_path), None
    if src is None:
        APP["loading"] = (f"loading {deployment}: reading data.pkl (large records take minutes; the fast cache "
                          f"built now makes the next load take seconds) ...")
        print(f"Loading {pkl_path} ...", flush=True)
        with open(pkl_path, "rb") as f:
            data_pkl = pickle.load(f)
        src = source_from_pkl(data_pkl)
        write_cache(out_dir, pkl_path, src)
    tz, fs = src["tz"], src["fs"]
    t_utc = src["ecg_t"]
    offsets = {pd.Timestamp(int(x), tz="UTC").tz_convert(tz).utcoffset() for x in (t_utc[0], t_utc[-1])}
    if len(offsets) != 1:
        raise ValueError(f"UTC offset changes inside the ECG ({offsets}); this app plots one fixed local offset")
    off_ns = int(offsets.pop().total_seconds() * 1e9)
    ecg = bm.EcgArrays(t=t_utc, y=src["ecg_y"], fs=fs)

    gui_path = br.gui_notes_path(dep_dir, deployment)
    hand_path = br.hand_notes_path(dep_dir, deployment)
    hand = None
    if hand_path.exists():
        h = br.read_note_times(hand_path, tz)
        hand = h.loc[h["key"].isin([br.MANUAL_OK, br.MANUAL_REJECT]), ["key", "t"]].reset_index(drop=True)

    # Auto beats come from data.pkl; the manual layer from the newest annotations: unsaved journal edits,
    # else the saved annotation files (00_Notes + 01_GUI_Notes, as step 00 imports them), else data.pkl.
    # So annotations saved without rewriting data.pkl, or a step-05 re-run, never hide manual work.
    events = src["events"]
    auto_ev = events[~events["key"].isin(br.MANUAL_KEYS)]
    journal = out_dir / "heartbeat_review_journal.pkl"
    saved_at = gui_path.stat().st_mtime if gui_path.exists() else pkl_path.stat().st_mtime
    restored = journal.exists() and journal.stat().st_mtime > saved_at
    if restored:
        with open(journal, "rb") as f:
            j = pickle.load(f)
        manual_ev = br.manual_event_rows(j["beats"], j["reviewed"], tz, unusable=j.get("unusable", []))
        manual_source = "unsaved session edits (journal)"
    elif gui_path.exists():
        manual_ev = br.manual_events_from_notes(dep_dir, deployment, tz)
        manual_source = f"annotations ({gui_path.name})"
    else:
        manual_ev = events[events["key"].isin(br.MANUAL_KEYS)]
        manual_source = "data.pkl"
    cols = ["key", "datetime", "duration", "type"]
    beats = br.build_beat_table(pd.concat([auto_ev[cols], manual_ev[cols]], ignore_index=True))
    reviewed = br.reviewed_spans_from_events(manual_ev)
    unusable = br.spans_from_events(manual_ev, br.UNUSABLE)
    notes = br.attach_notes(beats["t"].to_numpy(), br.read_change_notes(gui_path, tz))
    if restored and "notes" in j:   # journals written before the change list existed have no notes
        notes = br.attach_notes(beats["t"].to_numpy(), pd.DataFrame(
            [(tt, w, at) for tt, (w, at) in j["notes"].items()], columns=["t", "what", "at"]))

    kept_t = beats.loc[br.kept_mask(beats), "t"].to_numpy()
    if model_path:
        model = bm.BeatModel.load(model_path)
    else:
        pol = bm.estimate_polarity(ecg, kept_t)
        model = bm.BeatModel(polarity=pol, template=bm.build_template(ecg, kept_t, pol), fs=fs)

    pm = ParamManager(deployment_folder=str(dep_dir), deployment_id=deployment)
    hr = pm.get_from_config(["MAX_HR_BPM", "MIN_RR_SEC"], section="hr_peak_detection_settings")
    hr = {k: v if v is not None else DETECTION_DEFAULTS[k] for k, v in hr.items()}
    det_base, det_chunks = _detection_params(pm)
    APP["loading"] = f"loading {deployment}: {ECG_HP_HZ:g} Hz high-pass of the ECG and dive detection ..."
    ecg_hp = highpass_filter_chunked(ecg.y, fs, ECG_HP_HZ)
    depth_key = src["depth_key"]

    S.update(dict(
        dataset=dataset, deployment=deployment, out_dir=out_dir, pkl_path=pkl_path, journal=journal,
        gui_path=gui_path, hand=hand, notes=notes, token=object(),
        data_pkl=data_pkl, tz=tz, off_ns=off_ns, ecg=ecg, beats=beats, reviewed=reviewed, unusable=unusable,
        qc=br.qc_unusable_spans(events), raw_gaps=br.raw_gap_spans(events),
        model=model, max_hr_bpm=float(hr["MAX_HR_BPM"]),
        det_base=det_base, det_chunks=det_chunks, ecg_hp=ecg_hp, ecg_hp_on=True,
        depth_t=src["depth_t"], depth_y=src["depth_y"], depth_key=depth_key,
        dives=dive_spans(src["depth_t"], src["depth_y"], tz),
        ov_depth=overview_depth(pd.DataFrame({"datetime": pd.to_datetime(src["depth_t"], utc=True).tz_convert(tz),
                                              depth_key: src["depth_y"]})),
        undo=[], edits_since_train=0, window_s=WINDOWS_S["1"], zoom_stack=[],
        save_status="", notes_status="", restored=restored, manual_source=manual_source,
        marker_lane=True, dirty=False, last_save=time.time(), saving=False,
        applied_id=0, training=False, retrain_again=False, journal_dirty=False, journal_running=False,
    ))
    # Beats a step-05 re-run put into ECG that was already checked (would show as HR spikes): mark them removed.
    stray = br.stray_auto_beats(S["beats"], S["reviewed"], min_rr_ns=int(float(hr["MIN_RR_SEC"]) * 1e9))
    if len(stray):
        g = EditGroup()
        for i in stray.tolist():
            g.mark(i, False, "removed: re-detected auto beat inside checked ECG")
        g.commit()
        S["dirty"] = True
    S["load_note"] = (f"removed {len(stray)} re-detected auto beats inside checked ECG (Z undoes)" if len(stray) else "")
    t0 = max(int(kept_t[0]), int(ecg.t[0])) if len(kept_t) else int(ecg.t[0])   # hand-entered beats can precede the ECG
    S["view"] = (t0 - int(2e9), t0 + int((S["window_s"] - 2) * 1e9))
    print(f"Loaded: {len(ecg.t):,} ECG samples @ {fs:g} Hz ({'cache' if data_pkl is None else 'data.pkl'}), "
          f"{len(beats):,} candidate beats, {len(S['dives']):,} dives, {len(notes):,} logged changes, "
          f"{len(stray)} stray re-detected beats removed; "
          f"manual layer from {manual_source}{' (restored unsaved journal)' if restored else ''}", flush=True)


# ── dataset / deployment discovery ──────────────────────────────────────────

def data_dir() -> pathlib.Path:
    return pathlib.Path(load_configuration()[1])


def deployments_with_pkl(dataset: str) -> list[str]:
    """Deployment IDs in a dataset that have outputs/data.pkl (folder suffixes like _Music are dropped)."""
    out = []
    for p in sorted((data_dir() / dataset).iterdir()):
        m = DEPLOYMENT_RE.match(p.name)
        if p.is_dir() and m and (p / "outputs" / "data.pkl").exists():
            out.append(m.group(0))
    return list(dict.fromkeys(out))   # a suffixed folder and its step-00 symlink are the same deployment


def datasets_with_pkl() -> list[str]:
    return [d.name for d in sorted(data_dir().iterdir())
            if d.is_dir() and not d.name.startswith(("00_", ".")) and deployments_with_pkl(d.name)]


def load_worker(dataset: str, deployment: str, model_path: str | None) -> None:
    """Background load: swaps in the new deployment and bumps APP['gen'] so the page redraws."""
    with LOCK:
        APP["loading"] = f"loading {deployment} (reading data.pkl; large records take a few minutes) ..."
        S.clear()
        try:
            load(dataset, deployment, model_path)
            S["fig"] = build_main_figure()
        except Exception as exc:  # surfaced in the status line; the traceback goes to the terminal
            S.clear()
            APP["loading"] = ""
            APP["loaded"] = f"failed to load {deployment}: {type(exc).__name__}: {exc}"
            raise
        APP["loaded"] = f"{dataset} / {deployment}" + (f" · {S['load_note']}" if S.get("load_note") else "")
        APP["loading"] = ""
        APP["gen"] += 1


# ── time helpers ─────────────────────────────────────────────────────────────
# The plot's x axis is local wall-clock time drawn as if it were UTC. Everything plotted uses date strings
# (plotly.js does not place epoch-ms numbers on a date axis); view data for review.js carries the same
# instants as local epoch milliseconds (floats) so the browser can do arithmetic on them.

def to_local_str(t_ns: np.ndarray) -> list[str]:
    return pd.to_datetime(np.asarray(t_ns, np.int64) + S["off_ns"]).strftime("%Y-%m-%d %H:%M:%S.%f").tolist()


def to_local_ms(t_ns: np.ndarray) -> list[float]:
    return ((np.asarray(t_ns, np.int64) + S["off_ns"]) / 1e6).tolist()


def ms_to_local_str(ms: list[float]) -> list[str]:
    """Local epoch ms (view data) -> plot date strings, millisecond precision."""
    return pd.to_datetime(np.round(np.asarray(ms, float)).astype(np.int64), unit="ms").strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3].tolist()


def x_to_ns(x: str | float) -> int:
    """Plot x (local date string or local epoch ms) -> UTC ns."""
    if isinstance(x, (int, float)):
        return int(round(x * 1e6)) - S["off_ns"]
    return int(pd.Timestamp(x).value - S["off_ns"])


def clock(t_ns: int) -> str:
    return pd.Timestamp(t_ns + S["off_ns"]).strftime("%m-%d %H:%M:%S.%f")[:-3]


# ── review state & edits ─────────────────────────────────────────────────────

def _beat_label(row: dict) -> str:
    return {"accepted": "auto beat", "suggested": "gap-fill beat", "rejected": "rejected beat", "": "manual beat"}[row["auto"]]


class EditGroup:
    """One user action: beat ops + change notes, undone together."""

    def __init__(self) -> None:
        self.ops: list[tuple] = []
        self.notes: list[tuple[int, tuple[str, str] | None]] = []
        self.stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def note(self, t: int, what: str) -> None:
        self.notes.append((t, S["notes"].get(t)))
        S["notes"][t] = (what, self.stamp)

    def mark(self, i: int, kept: bool, what: str) -> None:
        S["beats"], op = br.mark_beat(S["beats"], i, kept)
        self.ops.append(op)
        self.note(int(op[1]["t"]), what)

    def keep_at(self, t: int, what: str) -> int:
        """Keep the beat at t (restoring an existing candidate there, else adding one). Returns its time."""
        i = br.find_beat(S["beats"], t, EDIT_TOL_NS)
        if i is None:
            S["beats"], op = br.add_beat(S["beats"], t)
            self.ops.append(op)
            self.note(t, what)
            return t
        t_hit = int(S["beats"]["t"].iat[i])
        self.mark(i, True, what)
        return t_hit

    def commit(self) -> None:
        if self.ops:
            S["undo"].append(self)


def _is_kept(i: int) -> bool:
    return bool(br.kept_mask(S["beats"].iloc[i:i + 1])[0])


def apply_edit(e: dict) -> str:
    """Apply one browser edit (see review.js makeEdit). Returns a status line."""
    g = EditGroup()
    op = e["op"]
    if op == "confirm":      # A brush stroke: auto-accepted beats without a manual mark become manual ok
        n = 0
        for x in e["ts"]:
            i = br.find_beat(S["beats"], x_to_ns(x), EDIT_TOL_NS)
            if i is not None and S["beats"]["manual"].iat[i] == "" and S["beats"]["auto"].iat[i] == "accepted":
                g.mark(i, True, "confirmed auto beat (A brush)")
                n += 1
        g.commit()
        return f"confirmed {n} auto beats as manual"
    t = x_to_ns(e["t"])
    if op == "add":
        t_snap = int(S["ecg"].t[S["ecg"].index_of(np.array([t]))[0]])
        t_click = x_to_ns(e["click"])
        t_new = g.keep_at(t_snap, f"added (click snapped {(t_snap - t_click) / 1e6:+.0f} ms)")
        msg = f"added beat at {clock(t_new)}"
    else:
        i = br.find_beat(S["beats"], t, EDIT_TOL_NS)
        if i is None:
            return f"edit not applied: no beat at {clock(t)} on the server (reload the view)"
        row = S["beats"].iloc[i].to_dict()
        kept_now = _is_kept(i)
        if op == "toggle":   # click cycle: auto-kept -> manual ok -> removed -> manual ok ...
            op = "accept" if (kept_now and row["manual"] == "") or not kept_now else "remove"
        if op == "remove":
            g.mark(i, False, f"removed {_beat_label(row)}")
            msg = f"removed beat at {clock(row['t'])}"
        elif op == "accept":
            g.mark(i, True, f"accepted {_beat_label(row)}" if not kept_now else f"confirmed {_beat_label(row)}")
            msg = f"accepted beat at {clock(row['t'])}"
        elif op == "move":
            t2 = int(S["ecg"].t[S["ecg"].index_of(np.array([x_to_ns(e["t2"])]))[0]])
            g.mark(i, False, f"moved to {clock(t2)} ({(t2 - row['t']) / 1e6:+.0f} ms)")
            g.keep_at(t2, f"moved from {clock(row['t'])} ({(t2 - row['t']) / 1e6:+.0f} ms)")
            msg = f"moved beat {clock(row['t'])} -> {clock(t2)}"
        else:
            raise ValueError(f"unknown edit op {op!r}")
    g.commit()
    return msg


def apply_pending(queue: dict | None) -> str | None:
    """Apply browser edits not yet applied (ids are increasing). Returns the last status line, if any."""
    msg = None
    for e in (queue or {}).get("edits", []):
        if e["id"] <= S["applied_id"]:
            continue
        msg = apply_edit(e)
        S["applied_id"] = e["id"]
        after_edit()
    return msg


def undo() -> None:
    if not S["undo"]:
        return
    g = S["undo"].pop()
    for op in reversed(g.ops):
        if op[0] == "reviewed":
            S["reviewed"] = op[1]
        elif op[0] == "unusable":
            S["unusable"] = op[1]
        else:
            S["beats"] = br.revert(S["beats"], op)
    for t, prev in reversed(g.notes):
        if prev is None:
            S["notes"].pop(t, None)
        else:
            S["notes"][t] = prev


def after_edit() -> None:
    S["dirty"] = True
    S["edits_since_train"] += 1
    if S["edits_since_train"] >= RETRAIN_EVERY:
        retrain_async()
    schedule_journal()


# ── background work: journal (debounced) and model retraining ──────────────

def schedule_journal() -> None:
    S["journal_dirty"] = True
    if not S["journal_running"]:
        S["journal_running"] = True
        threading.Thread(target=_journal_worker, args=(S["token"],), daemon=True).start()


def _journal_worker(token: object) -> None:
    while True:
        time.sleep(JOURNAL_DEBOUNCE_S)
        with LOCK:
            if S.get("token") is not token:
                return
            if not S["journal_dirty"]:
                S["journal_running"] = False
                return
            payload = {"beats": S["beats"].copy(), "reviewed": list(S["reviewed"]), "unusable": list(S["unusable"]),
                       "notes": dict(S["notes"]), "at": datetime.now().isoformat()}
            path = S["journal"]
            S["journal_dirty"] = False
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(payload, f)
        os.replace(tmp, path)


def training_set(beats: pd.DataFrame, reviewed: list[tuple[int, int]], ecg: bm.EcgArrays,
                 model: bm.BeatModel) -> tuple[np.ndarray, np.ndarray]:
    t = beats["t"].to_numpy()
    kept = br.kept_mask(beats)
    rev = br.in_spans(t, reviewed)
    manual = beats["manual"].to_numpy()
    pos = t[(manual == "ok") | (rev & kept)]
    neg = t[(manual == "reject") | (rev & (beats["auto"].to_numpy() == "rejected") & (manual == ""))]
    rng = np.random.default_rng(0)
    pos = rng.choice(pos, min(len(pos), MAX_TRAIN_PER_CLASS), replace=False) if len(pos) else pos
    neg = rng.choice(neg, min(len(neg), MAX_TRAIN_PER_CLASS), replace=False) if len(neg) else neg
    x = bm.features(ecg, np.r_[pos, neg].astype(np.int64), t[kept], model.polarity, model.template)
    return x, np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]


def retrain_async() -> None:
    if S["training"]:
        S["retrain_again"] = True
        return
    S["training"], S["retrain_again"], S["edits_since_train"] = True, False, 0
    threading.Thread(target=_retrain_worker, args=(S["token"],), daemon=True).start()


def _retrain_worker(token: object) -> None:
    try:
        with LOCK:
            if S.get("token") is not token:
                return
            beats, reviewed, ecg, model, dep = S["beats"].copy(), list(S["reviewed"]), S["ecg"], S["model"], S["deployment"]
        x, y = training_set(beats, reviewed, ecg, model)
        model.fit(x, y, dep)
    finally:
        with LOCK:
            if S.get("token") is token:
                S["training"] = False
                if S["retrain_again"]:
                    retrain_async()


# ── saving (background): data.pkl and the durable GUI notes file ─────────────

def _gui_rows_snapshot() -> pd.DataFrame:
    return br.gui_note_rows(S["beats"], S["reviewed"], S["notes"], S["tz"], S["hand"], unusable=S["unusable"])


def autosave_now() -> None:
    """Save the annotations in the background unless a save is already running (call with LOCK held)."""
    if S["saving"]:
        return
    S["saving"] = True
    threading.Thread(target=save_annotations, daemon=True).start()


def save_annotations() -> None:
    """S / autosave: write the annotations (01_GUI_Notes.xlsx). data.pkl is not touched."""
    with LOCK:
        S["saving"] = True
        rows, path = _gui_rows_snapshot(), S["gui_path"]
        S["dirty"] = False                        # edits from here on make it dirty again
    try:
        n = br.write_gui_notes(path, rows)
    except Exception as exc:  # reported in the UI; traceback to the terminal
        with LOCK:
            S["save_status"] = f"annotations NOT saved: {type(exc).__name__}: {exc}"
            S["dirty"], S["saving"] = True, False
        raise
    with LOCK:
        S["save_status"] = f"saved {datetime.now():%H:%M:%S}"
        S["notes_status"] = f"annotations: {path.parent.name}/{path.name} ({n:,} rows)"
        S["last_save"], S["saving"] = time.time(), False


def rewrite_pkl() -> None:
    """Rewrite data.pkl's manual heartbeat layer from the annotations (no backup copy: only annotations change).
    Written to a temp file then swapped in, so the disk briefly needs room for a second data.pkl."""
    with LOCK:
        S["pkl_status"] = "rewriting data.pkl ..."
        data_pkl, pkl = S["data_pkl"], S["pkl_path"]
    if data_pkl is None:                          # loaded from the fast cache: read data.pkl now
        with LOCK:
            S["pkl_status"] = "rewriting data.pkl: reading it first (minutes for a large record) ..."
        with open(pkl, "rb") as f:
            data_pkl = pickle.load(f)
    with LOCK:
        beats, reviewed, unusable = S["beats"].copy(), list(S["reviewed"]), list(S["unusable"])
        data_pkl.event_data = br.replace_manual_events(data_pkl.event_data, beats, reviewed, S["tz"],
                                                       unusable=unusable)
        S["pkl_status"] = "rewriting data.pkl: writing ..."
    save_annotations()
    pkl, tmp = S["pkl_path"], S["pkl_path"].with_suffix(".pkl.tmp")
    try:
        with open(tmp, "wb") as f:
            pickle.dump(data_pkl, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, pkl)
        write_cache(S["out_dir"], pkl, source_from_pkl(data_pkl))   # keep the fast cache valid
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        with LOCK:
            S["pkl_status"] = f"data.pkl NOT rewritten: {type(exc).__name__}: {exc}"
        raise
    with LOCK:
        S["pkl_status"] = f"data.pkl rewritten {datetime.now():%H:%M:%S}"


# ── change list ──────────────────────────────────────────────────────────────

def change_log_text() -> str:
    """Changes that are part of the current manual layer, newest first: edit time, beat time, what."""
    b = S["beats"]
    live = set(b.loc[b["manual"] != "", "t"].tolist())
    items = sorted(((at, t, what) for t, (what, at) in S["notes"].items() if t in live), reverse=True)
    head = (f"# HR review changes: {S['dataset']} / {S['deployment']} ({len(items)} beats changed, "
            f"{len(S['unusable'])} ECG-unusable spans)")
    lines = [f"{at}  beat {clock(t)}  {what}" for at, t, what in items]
    gaps = [f"ECG unusable {clock(s)} – {clock(e)} ({(e - s) / 1e9:.1f} s)" for s, e in S["unusable"]]
    return "\n".join([head, "# edited at           beat time (local)        change", *lines,
                      *(["# ECG-unusable spans"] + gaps if gaps else [])])


# ── figures ──────────────────────────────────────────────────────────────────

def _marker_groups(v: pd.DataFrame) -> dict[str, np.ndarray]:
    """Two independent layers: the detector's status (auto) and the reviewer's mark (manual), so a beat
    the review confirmed shows its auto ring inside the manual ring (mirrored in review.js desired())."""
    auto, manual = v["auto"].to_numpy(), v["manual"].to_numpy()
    return {
        "kept_auto": auto == "accepted",
        "kept_suggested": auto == "suggested",
        "kept_manual": manual == "ok",
        "rej_auto": auto == "rejected",
        "rej_manual": manual == "reject",
    }


def ecg_display() -> np.ndarray:
    """The ECG as drawn in row 1 (raw, or the 1 Hz high-pass); markers sit on this."""
    return S["ecg_hp"] if S["ecg_hp_on"] else S["ecg"].y


def lane_y(t0: int, t1: int) -> float | None:
    """y of the marker lane above the ECG in view (None when markers sit on the signal)."""
    if not S["marker_lane"]:
        return None
    i0, i1 = np.searchsorted(S["ecg"].t, [t0, t1])
    seg = ecg_display()[i0:i1]
    if not len(seg) or np.isnan(seg).all():
        return None
    hi, lo = float(np.nanmax(seg)), float(np.nanmin(seg))
    return round(hi + MARKER_LANE_FRAC * max(hi - lo, 1e-9), 4)


def _y_at(t: np.ndarray) -> list[float]:
    return ecg_display()[S["ecg"].index_of(t)].astype(float).tolist() if len(t) else []


def _row_values(sig: dict | None, row: str, t_ns: np.ndarray) -> list:
    """Filter-row value at each time (None where the row is not drawn), for placing beat dots."""
    if sig is None or sig[row] is None or not len(sig["t"]):
        return [None] * len(t_ns)
    v = np.interp(t_ns, sig["t"], sig[row])
    inside = (t_ns >= sig["t"][0]) & (t_ns <= sig["t"][-1])
    return [round(float(x), 4) if ok else None for x, ok in zip(v, inside)]


def _stack_step(sig: dict | None, row: str) -> float:
    if sig is None or sig[row] is None or not len(sig[row]):
        return 0.0
    return float(DOT_STACK_FRAC * (np.nanmax(sig[row]) - np.nanmin(sig[row])))


def view_data(t0: int, t1: int, sig: dict | None) -> dict:
    """What review.js needs to edit the view without the server: beats (with context), candidate R peaks
    with model scores, model doubts / suggestions, and the trace layout."""
    h0, h1 = hr_window(t0, t1)
    base = {"active": False, "applied_id": S["applied_id"], "traces": TR, "rows": SIGNAL_ROWS,
            "markers": MARKER_TRACES, "colors": COLORS, "view": to_local_ms(np.array([t0, t1])),
            "hr_view": to_local_ms(np.array([h0, h1])), "lane_y": lane_y(t0, t1),
            "qc": [to_local_ms(np.array(sp)) for sp in S["qc"] if sp[1] >= t0 and sp[0] <= t1],
            "unusable": [to_local_ms(np.array(sp)) for sp in S["unusable"] if sp[1] >= t0 and sp[0] <= t1],
            "tol": {"click_ms": CLICK_BEAT_TOL_S * 1e3, "snap_ms": SNAP_RADIUS_S * 1e3, "nudge_ms": NUDGE_MAX_S * 1e3}}
    if (t1 - t0) / 1e9 > MAX_MARKER_VIEW_S:
        return base
    b, ecg, model = S["beats"], S["ecg"], S["model"]
    pad = int(VIEW_PAD_S * 1e9)
    v = b[(b["t"] >= h0 - pad) & (b["t"] <= h1 + pad)]   # the whole HR window, so the browser can redraw HR
    vt = v["t"].to_numpy()
    all_kept = b.loc[br.kept_mask(b), "t"].to_numpy()
    in_view = (vt >= t0) & (vt <= t1)
    vk = vt[br.kept_mask(v) & in_view]
    doubt = vk[model.score(bm.features(ecg, vk, all_kept, model.polarity, model.template)) < DOUBT_P]
    cand = bm.candidate_peaks(ecg, t0 - int(1e9), t1 + int(1e9), model.polarity, CAND_MIN_DIST_S)
    cp = model.score(bm.features(ecg, cand, all_kept, model.polarity, model.template))
    far = br.nearest_dist(vt, cand) > 0.15e9          # not already a candidate beat
    sug = cand[(cp > SUGGEST_P) & far & (cand >= t0) & (cand <= t1)]
    return {**base, "active": True,
            "beats": {"t": to_local_ms(vt), "y": _y_at(vt), "auto": v["auto"].tolist(), "manual": v["manual"].tolist(),
                      "broad": _row_values(sig, "broad", vt), "detect": _row_values(sig, "detect", vt)},
            "cands": {"t": to_local_ms(cand), "y": _y_at(cand), "p": np.round(cp, 3).tolist(),
                      "broad": _row_values(sig, "broad", cand), "detect": _row_values(sig, "detect", cand)},
            "stack": {"broad": _stack_step(sig, "broad"), "detect": _stack_step(sig, "detect")},
            "dot_rows": DOT_ROWS,
            "doubt": to_local_ms(doubt), "suggest": {"t": to_local_ms(sug), "y": _y_at(sug)}}


def dots_from_view_data(vd: dict) -> dict[str, dict[str, list]]:
    """Beat dots for the two filter rows (mirrored in review.js desired()): per beat in view, the auto mark
    then the manual mark, each a small ● (kept) or × (rejected / removed) in its marker colour; a second
    mark on the same beat is stacked one step higher."""
    out = {tr: {"x": [], "y": [], "color": [], "symbol": []} for tr in DOT_ROWS}
    if not vd["active"]:
        return out
    t0, t1 = vd["view"]
    b = vd["beats"]
    for i, t in enumerate(b["t"]):
        if t < t0 or t > t1:
            continue
        layers = [AUTO_LAYER[b["auto"][i]]] if b["auto"][i] else []
        layers += [MANUAL_LAYER[b["manual"][i]]] if b["manual"][i] else []
        for tr, row in DOT_ROWS.items():
            y = b[row][i]
            if y is None:
                continue
            for k, layer in enumerate(layers):
                d = out[tr]
                d["x"].append(t); d["y"].append(y + k * vd["stack"][row])
                d["color"].append(COLORS[layer]); d["symbol"].append("circle" if layer.startswith("kept") else "x")
    for d in out.values():
        d["x"] = ms_to_local_str(d["x"])
    return out


def markers_from_view_data(vd: dict) -> dict[str, tuple[list, list]]:
    """Marker trace data (date strings) for the patch, from the same view data review.js redraws from."""
    out = {k: ([], []) for k in MARKER_TRACES}
    if not vd["active"]:
        return out
    t0, t1 = vd["view"]
    bt = np.array(vd["beats"]["t"])
    v = pd.DataFrame({"auto": vd["beats"]["auto"], "manual": vd["beats"]["manual"]})
    y = np.array(vd["beats"]["y"])
    if vd["lane_y"] is not None:                 # all ECG-row markers on one line above the trace
        y = np.full(len(y), vd["lane_y"])
    inside = (bt >= t0) & (bt <= t1)
    for k, m in _marker_groups(v).items():
        out[k] = (ms_to_local_str(bt[m & inside]), y[m & inside].tolist())
    sy = vd["suggest"]["y"] if vd["lane_y"] is None else [vd["lane_y"]] * len(vd["suggest"]["y"])
    out["suggest"] = (ms_to_local_str(vd["suggest"]["t"]), sy)
    dt = np.array(vd["doubt"])
    out["doubt"] = (ms_to_local_str(dt), y[np.searchsorted(bt, dt)].tolist() if len(dt) else [])
    return out


def hr_window(t0: int, t1: int) -> tuple[int, int]:
    """HR row range: HR_CONTEXT view widths centred on the view, so the view is its middle 1/HR_CONTEXT."""
    c, half = (t0 + t1) // 2, (t1 - t0) * HR_CONTEXT // 2
    return c - half, c + half


def hr_y_range(hr: list) -> list[float]:
    """HR row y range from the bulk of the data: a few double-counted beats (RR of a fraction of a second)
    would otherwise autoscale to hundreds of bpm and flatten the trace. Points above it are clipped."""
    v = np.array([x for x in hr if x is not None], float)
    top = 1.4 * np.percentile(v, 95) if len(v) else S["max_hr_bpm"]
    return [0.0, float(min(max(top, 10.0), S["max_hr_bpm"]))]


def view_depth(t0: int, t1: int) -> tuple[list[str], list]:
    """Depth over the HR window (min-max decimated, so a whole-record view stays light)."""
    i0, i1 = np.searchsorted(S["depth_t"], [t0, t1])
    tt, yy = _decimate_pair(S["depth_t"][i0:i1], S["depth_y"][i0:i1])
    return to_local_str(tt), [None if np.isnan(v) else round(float(v), 3) for v in yy]


def view_hr(t0: int, t1: int, manual: bool = False) -> tuple[list[str], list]:
    """HR for the HR row: from all kept beats, or (manual=True) only across verified manual-to-manual RRs."""
    b = S["beats"]
    kept = br.kept_mask(b)
    kt = b.loc[kept, "t"].to_numpy()
    ok = b.loc[kept, "manual"].to_numpy() == "ok"
    pad = int(VIEW_PAD_S * 1e9)
    w = (kt >= t0 - pad) & (kt <= t1 + pad)
    kt, ok = kt[w], ok[w]
    ok &= ~br.in_spans(kt, S["unusable"])          # no verified HR across ECG marked unusable
    t, hr = br.manual_hr(kt, ok) if manual else br.instantaneous_hr(kt)
    inside = (t >= t0) & (t <= t1)       # padding above only supplies the RR before the first beat in view
    t, hr = t[inside], hr[inside]
    if (t1 - t0) / 1e9 > HR_CONTEXT * MAX_MARKER_VIEW_S and len(t):
        s = pd.Series(hr, index=pd.to_datetime(t)).resample(f"{OVERVIEW_BIN_S}s").median().dropna()
        t, hr = s.index.asi8, s.to_numpy()
    return to_local_str(t), [None if np.isnan(v) else round(float(v), 1) for v in hr]   # None splits the line


def detection_params_at(t: int) -> dict:
    p = dict(S["det_base"])
    for s, e, override in S["det_chunks"]:
        if s <= t <= e:
            p.update(override)
    return p


def _decimate_pair(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= FILTER_MAX_POINTS:
        return t, y
    bins = FILTER_MAX_POINTS // 2
    k = -(-len(y) // bins)                       # ceil: the last bin takes the remainder (none dropped)
    yy = np.pad(y, (0, bins * k - len(y)), mode="edge").reshape(bins, k)
    base = np.arange(bins) * k
    idx = np.unique(np.minimum(np.r_[base + yy.argmin(axis=1), base + yy.argmax(axis=1)], len(y) - 1))
    return t[idx], y[idx]


def view_filters(t0: int, t1: int) -> tuple[dict[str, tuple[list, list]], dict, dict | None]:
    """Step-05 broad bandpass and detection signal for the view (computed with context padding, then
    cropped and min-max decimated). Returns traces, the params used, and the full-resolution cropped
    signals {t (UTC ns), broad (None if bandpass is off), detect} for placing beat dots (None if not drawn)."""
    empty = {"broad": ([], []), "detect": ([], [])}
    p = detection_params_at((t0 + t1) // 2)
    if (t1 - t0) / 1e9 > MAX_MARKER_VIEW_S:
        return empty, p, None
    ecg = S["ecg"]
    pad = int(VIEW_PAD_S * 1e9)
    i0, i1 = np.searchsorted(ecg.t, [t0 - pad, t1 + pad])
    if i1 - i0 < int(ecg.fs):
        return empty, p, None
    st = filter_stages(ecg.y[i0:i1].astype(np.float64), ecg.fs, **{a: p[k] for a, k in FILTER_ARGS.items()})
    t = ecg.t[i0:i1]
    keep = (t >= t0) & (t <= t1)
    det_key = "normalized" if p["enable_normalization"] else "smoothed"
    rows = [("detect", st[det_key])]
    if p["enable_bandpass"]:                 # off: step 05 has no broad bandpass; the row title says so
        rows.append(("broad", st["broad_bandpass"]))
    out = {"broad": ([], [])}
    full = {"t": t[keep], "broad": None}
    for name, sig in rows:
        full[name] = np.asarray(sig)[keep]
        tt, yy = _decimate_pair(t[keep], full[name])
        out[name] = (to_local_str(tt), np.round(yy, 4).tolist())
    return out, p, full


def hr_context_shapes(t0: int, t1: int) -> list[dict]:
    """Make the HR row's wider time scale obvious: tinted row background, the band matching the view above,
    and dashed connectors from the view's edges down to that band."""
    h_bottom, h_top = ROW_DOMAINS[3]
    a, z = to_local_str(np.array([t0, t1]))
    lo = (HR_CONTEXT - 1) / (2 * HR_CONTEXT)                    # band edges in x-domain fraction (0.4 / 0.6)
    line = dict(color="#95ccfe", width=1, dash="dash")
    return [
        dict(type="rect", xref="paper", yref="paper", x0=0, x1=1, y0=h_bottom, y1=h_top,
             fillcolor=HR_ROW_BG, line_width=0, layer="below"),
        dict(type="rect", xref="x4", yref="paper", x0=a, x1=z, y0=h_bottom, y1=h_top,
             fillcolor=HR_BAND_FILL, line=dict(color="#95ccfe", width=1), layer="below"),
        dict(type="line", xref="paper", yref="paper", x0=0, x1=lo, y0=CONNECTOR_TOP, y1=h_top, line=line),
        dict(type="line", xref="paper", yref="paper", x0=1, x1=1 - lo, y0=CONNECTOR_TOP, y1=h_top, line=line),
    ]


def span_shapes(t0: int, t1: int, params: dict) -> list[dict]:
    shapes = hr_context_shapes(t0, t1)
    h0, h1 = hr_window(t0, t1)
    for spans, color in ((S["reviewed"], COLORS["reviewed"]), (S["qc"], COLORS["qc"]), (S["raw_gaps"], COLORS["raw_gap"]),
                         (S["unusable"], COLORS["unusable"])):
        manual_gap = spans is S["unusable"]
        for s, e in spans:
            for xref, (w0, w1), (y0, y1) in (("x", (t0, t1), (ROW_DOMAINS[2][0], 1)),
                                            ("x4", (h0, h1), ROW_DOMAINS[3])):
                if e >= w0 and s <= w1:
                    a, z = to_local_str(np.array([max(s, w0), min(e, w1)]))
                    shapes.append(dict(type="rect", xref=xref, yref="paper", x0=a, x1=z, y0=y0, y1=y1,
                                       fillcolor=color, layer="below",
                                       line=dict(color="#ff5252", width=1, dash="dot") if manual_gap else dict(width=0)))
    for s, e in S["dives"]:                       # dives shaded behind HR + depth in the bottom row
        if e >= h0 and s <= h1:
            a, z = to_local_str(np.array([max(s, h0), min(e, h1)]))
            shapes.append(dict(type="rect", xref="x4", yref="paper", x0=a, x1=z, y0=ROW_DOMAINS[3][0],
                               y1=ROW_DOMAINS[3][1], fillcolor=COLORS["dive"], line_width=0, layer="below"))
    seam = S.get("page_seam")
    if seam is not None and t0 < seam < t1:      # where the unseen part of this page begins (Space paging)
        x = to_local_str(np.array([seam]))[0]
        shapes.append(dict(type="line", xref="x", yref="paper", x0=x, x1=x, y0=ROW_DOMAINS[2][0], y1=1,
                           line=dict(color="#95ccfe", width=1.5, dash="dash"),
                           label=dict(text=" new ▸", textposition="end", textangle=0, yanchor="top", xanchor="left",
                                      font=dict(size=11, color="#95ccfe"))))
    channels = params["DETECTION_DERIVATIVE_CHANNELS"]
    if params["enable_normalization"] and "normalized" in (channels if isinstance(channels, list) else [channels]):
        shapes.append(dict(type="line", xref="x3 domain", yref="y3", x0=0, x1=1, y0=params["PEAK_HEIGHT"],
                           y1=params["PEAK_HEIGHT"], line=dict(color=THEME["muted"], width=1, dash="dot")))
    return shapes


def ecg_title() -> str:
    return f"ECG ({ECG_HP_HZ:g} Hz HP)" if S["ecg_hp_on"] else "ECG (raw)"


def build_main_figure() -> FigureResampler:
    ecg = S["ecg"]
    fig = FigureResampler(
        make_subplots(rows=4, cols=1, shared_xaxes=False,     # rows 1-3 matched; HR row has its own 5x wider axis
                      specs=[[{}], [{}], [{}], [{"secondary_y": True}]]),   # ... and depth on a second y axis (y5)
        default_n_shown_samples=4000, default_downsampler=MinMaxLTTB(), show_mean_aggregation_size=False,
        create_overview=False,
    )
    x = (ecg.t + S["off_ns"]).view("datetime64[ns]")
    fig.add_trace(go.Scattergl(name="ECG", line=dict(color=SIGNAL_COLORS["ecg"], width=1), hoverinfo="skip",
                               showlegend=False), hf_x=x, hf_y=ecg_display(), row=1, col=1)
    styles = {
        "kept_auto": dict(symbol="circle-open", size=13, width=2),
        "kept_suggested": dict(symbol="circle-open", size=13, width=2),
        "kept_manual": dict(symbol="circle-open", size=21, width=2.5),   # outside the 13 px auto ring
        "rej_auto": dict(symbol="x-thin-open", size=10, width=2),
        "rej_manual": dict(symbol="x-thin-open", size=17, width=3),
        "suggest": dict(symbol="diamond-open", size=14, width=2),
        "doubt": dict(symbol="circle-open", size=28, width=1.5),
    }
    names = {"kept_auto": "auto: accepted", "kept_suggested": "auto: gap fill", "kept_manual": "manual: kept",
             "rej_auto": "auto: rejected", "rej_manual": "manual: removed", "suggest": "model: missed?",
             "doubt": "model: doubtful"}
    for k in MARKER_TRACES:
        st = styles[k]
        fig.add_trace(go.Scattergl(x=[], y=[], mode="markers", name=names[k], hoverinfo="skip",
                                   marker=dict(color=COLORS[k], symbol=st["symbol"], size=st["size"],
                                               line=dict(color=COLORS[k], width=st["width"]))),
                      row=1, col=1)
    # manual HR first, so the all-beats HR line is drawn on top of it
    fig.add_trace(go.Scattergl(x=[], y=[], mode="lines", name="manual HR (verified)", showlegend=False,
                               connectgaps=False, hoverinfo="x+y", line=dict(color=COLORS["checked"], width=5)),
                  row=4, col=1)
    fig.add_trace(go.Scattergl(x=[], y=[], mode="lines+markers", name="HR (bpm)", showlegend=False,
                               line=dict(color=SIGNAL_COLORS["heart_rate"], width=1.5),
                               marker=dict(size=4, color=SIGNAL_COLORS["heart_rate"]), hoverinfo="x+y"),
                  row=4, col=1)
    fig.add_trace(go.Scattergl(x=[], y=[], mode="lines", name="broad bandpass", showlegend=False, hoverinfo="skip",
                               line=dict(color=BROAD_COLOR, width=1)), row=2, col=1)
    fig.add_trace(go.Scattergl(x=[], y=[], mode="lines", name="detection signal", showlegend=False, hoverinfo="skip",
                               line=dict(color=DETECT_COLOR, width=1.2)), row=3, col=1)
    for tr, row in DOT_ROWS.items():
        fig.add_trace(go.Scattergl(x=[], y=[], mode="markers", name=f"beats ({row})", showlegend=False,
                                   hoverinfo="skip", marker=dict(size=7, line=dict(width=1.5))),
                      row=2 if row == "broad" else 3, col=1)
    fig.add_trace(go.Scattergl(x=[], y=[], mode="lines", name=S["depth_key"], showlegend=False, hoverinfo="x+y",
                               line=dict(color=DEPTH_COLOR, width=1.5)), row=4, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=[], y=[], mode="markers", name="hovered", showlegend=False, hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=26, color="#ffffff", line=dict(width=4))),
                  row=1, col=1)
    fig.update_layout(
        paper_bgcolor=THEME["paper"], plot_bgcolor=THEME["plot"], font=dict(color=THEME["text"], size=12),
        margin=dict(l=60, r=60, t=10, b=30), height=860, hovermode="closest", hoverdistance=20,
        dragmode="zoom", uirevision="keep", clickmode="none",
        legend=dict(orientation="h", y=1.03, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
    )
    # Explicit date type: markers, HR and filter rows send local epoch-ms numbers, which would otherwise
    # autotype the shared axis as linear and hide everything plotted against the ECG's date strings.
    fig.update_xaxes(type="date", gridcolor=THEME["grid"])
    fig.update_yaxes(gridcolor=THEME["grid"], fixedrange=False, zerolinecolor=THEME["zero"], zerolinewidth=1)
    for r, dom in enumerate(ROW_DOMAINS, start=1):
        fig.update_yaxes(domain=list(dom), row=r, col=1)
    fig.update_yaxes(domain=list(ROW_DOMAINS[3]), row=4, col=1, secondary_y=True)
    fig.update_xaxes(matches="x", showticklabels=False, row=2, col=1)
    fig.update_xaxes(matches="x", showticklabels=False, row=1, col=1)
    fig.update_xaxes(matches="x", showticklabels=True, row=3, col=1)
    fig.update_xaxes(fixedrange=True, showticklabels=True, row=4, col=1, gridcolor="rgba(115,169,196,0.10)",
                     tickfont=dict(color=THEME["muted"]), linecolor="#95ccfe", showline=True)
    fig.update_yaxes(title_text=ecg_title(), row=1, col=1)
    fig.update_yaxes(title_text="broad BP" if S["det_base"]["enable_bandpass"] else "broad BP (off)", row=2, col=1)
    det = "smoothed (norm.)" if S["det_base"]["enable_normalization"] else "smoothed"
    fig.update_yaxes(title_text=det, row=3, col=1)
    fig.update_yaxes(title_text=f"HR (bpm)<br><sup>{HR_CONTEXT}× wider</sup>", row=4, col=1)
    fig.update_yaxes(title_text=f"{S['depth_key']} (dives shaded)", autorange="reversed", row=4, col=1, secondary_y=True,
                     showgrid=False, zeroline=False, title_font=dict(color=DEPTH_COLOR), tickfont=dict(color=DEPTH_COLOR))
    return fig


def main_patch(programmatic: bool) -> tuple[Patch, dict]:
    t0, t1 = S["view"]
    a, z = to_local_str(np.array([t0, t1]))
    p = S["fig"].construct_update_data_patch({"xaxis.range[0]": a, "xaxis.range[1]": z})
    if not isinstance(p, Patch):
        p = Patch()
    p["layout"]["yaxis"]["title"]["text"] = ecg_title()
    if programmatic:
        for sfx in ("", "2", "3"):
            p["layout"][f"xaxis{sfx}"]["range"] = [a, z]
            p["layout"][f"yaxis{sfx}"]["autorange"] = True
    h0, h1 = hr_window(t0, t1)
    p["layout"]["xaxis4"]["range"] = to_local_str(np.array([h0, h1]))   # derived from the view, always reset
    p["data"][TR["depth"]]["x"], p["data"][TR["depth"]]["y"] = view_depth(h0, h1)
    p["layout"]["yaxis5"]["autorange"] = "reversed"
    filt, params, sig = view_filters(t0, t1)
    vd = view_data(t0, t1, sig)
    for tr, d in dots_from_view_data(vd).items():
        p["data"][TR[tr]]["x"], p["data"][TR[tr]]["y"] = d["x"], d["y"]
        p["data"][TR[tr]]["marker"]["color"], p["data"][TR[tr]]["marker"]["symbol"] = d["color"], d["symbol"]
    for k, (x, y) in markers_from_view_data(vd).items():
        p["data"][TR[k]]["x"] = x
        p["data"][TR[k]]["y"] = y
    hx, hy = view_hr(h0, h1)
    p["data"][TR["hr"]]["x"], p["data"][TR["hr"]]["y"] = hx, hy
    p["data"][TR["hr_manual"]]["x"], p["data"][TR["hr_manual"]]["y"] = view_hr(h0, h1, manual=True)
    p["layout"]["yaxis4"]["autorange"] = False
    p["layout"]["yaxis4"]["range"] = hr_y_range(hy)
    for k in ("broad", "detect"):
        p["data"][TR[k]]["x"], p["data"][TR[k]]["y"] = filt[k]
    p["data"][TR["ring"]]["x"] = []
    p["data"][TR["ring"]]["y"] = []
    p["layout"]["shapes"] = span_shapes(t0, t1, params)
    return p, vd


def overview_depth(depth_df: pd.DataFrame) -> pd.Series:
    """Depth binned to OVERVIEW_BIN_S for the overview (and the manual-beat dots placed on it)."""
    return depth_df.set_index("datetime")[_first_channel(depth_df)].resample(f"{OVERVIEW_BIN_S}s").mean().dropna()


def build_overview() -> go.Figure:
    ds = S["ov_depth"]
    b = S["beats"]
    t, hr = br.instantaneous_hr(b.loc[br.kept_mask(b), "t"].to_numpy())
    hs = pd.Series(hr, index=pd.to_datetime(t)).resample(f"{OVERVIEW_BIN_S}s").median().dropna()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scattergl(x=ds.index.tz_localize(None), y=ds.values, name=S["depth_key"], hoverinfo="x+y",
                               line=dict(color=DEPTH_COLOR, width=1)), secondary_y=False)
    fig.add_trace(go.Scattergl(x=to_local_str(hs.index.asi8), y=hs.values, name="HR", mode="markers",
                               marker=dict(size=2, color=SIGNAL_COLORS["heart_rate"]), hoverinfo="x+y"),
                  secondary_y=True)
    mx, my = overview_checked()
    fig.add_trace(go.Scattergl(x=mx, y=my, name="manually kept beats", mode="markers", hoverinfo="x",
                               marker=dict(size=7, color=COLORS["checked"], line=dict(width=0))),
                  secondary_y=False)
    fig.update_layout(paper_bgcolor=THEME["paper"], plot_bgcolor=THEME["plot"], font=dict(color=THEME["text"], size=11),
                      margin=dict(l=60, r=50, t=8, b=24), height=150, showlegend=False, hovermode="x",
                      dragmode=False, uirevision="keep")
    fig.update_yaxes(autorange="reversed" if S["depth_key"] == "depth" else True, gridcolor=THEME["grid"],
                     title_text=S["depth_key"], secondary_y=False)
    fig.update_yaxes(range=[0, S["max_hr_bpm"]], gridcolor="rgba(0,0,0,0)", title_text="HR",
                     secondary_y=True)
    fig.update_xaxes(gridcolor=THEME["grid"], fixedrange=True)
    fig.update_layout(shapes=overview_shapes())
    return fig


OV_CHECKED_TRACE = 2   # depth line 0, HR 1, manually-kept dots 2


def overview_checked() -> tuple[list[str], list[float]]:
    """One dot on the depth profile per overview bin that holds a manually kept beat (heartbeat_manual_ok),
    so the overview shows where the ECG has been checked by hand."""
    b = S["beats"]
    t = b.loc[b["manual"].to_numpy() == "ok", "t"].to_numpy()
    if not len(t):
        return [], []
    bin_ns = int(OVERVIEW_BIN_S * 1e9)
    centers = np.unique(t // bin_ns) * bin_ns + bin_ns // 2
    dt, dy = S["ov_depth"].index.tz_convert("UTC").as_unit("ns").asi8, S["ov_depth"].to_numpy()
    j = np.clip(np.searchsorted(dt, centers), 1, len(dt) - 1)
    j = np.where(np.abs(dt[j - 1] - centers) <= np.abs(dt[j] - centers), j - 1, j)
    return to_local_str(centers), dy[j].astype(float).tolist()


def overview_patch() -> Patch:
    p = Patch()
    p["layout"]["shapes"] = overview_shapes()
    x, y = overview_checked()
    p["data"][OV_CHECKED_TRACE]["x"] = x
    p["data"][OV_CHECKED_TRACE]["y"] = y
    return p


def overview_shapes() -> list[dict]:
    shapes = []
    for s, e in S["reviewed"]:
        a, z = to_local_str(np.array([s, e]))
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=a, x1=z, y0=0.93, y1=1.0,
                           fillcolor=COLORS["kept_auto"], line_width=0))
    a, z = to_local_str(np.array(S["view"]))
    shapes.append(dict(type="rect", xref="x", yref="paper", x0=a, x1=z, y0=0, y1=1,
                       fillcolor=COLORS["view"], line=dict(color="#95ccfe", width=1)))
    return shapes


# ── navigation ───────────────────────────────────────────────────────────────

def set_view_center(t: int, width_s: float) -> None:
    half = int(width_s * 1e9 / 2)
    S["view"] = (t - half, t + half)


def page_overlap_ns(end: int, width: int) -> int:
    """How much of the page ending at ``end`` to keep on the next one: PAGE_OVERLAP_FRAC of the page,
    widened to include the last two kept beats before ``end`` (so an RR of context is always visible)."""
    b = S["beats"]
    kt = b.loc[br.kept_mask(b), "t"].to_numpy()
    kt = kt[(kt < end) & (kt >= end - int(width * PAGE_OVERLAP_MAX_FRAC))]
    need = end - int(kt[-2]) + int(0.2e9) if len(kt) >= 2 else 0     # 0.2 s margin before the 2nd-last beat
    return min(max(int(width * PAGE_OVERLAP_FRAC), need), int(width * PAGE_OVERLAP_MAX_FRAC))


def page_forward() -> float:
    """Next page: starts ``overlap`` before the old page's end; the seam marks where new data begins."""
    a0, a1 = S["view"]
    w = a1 - a0
    ov = page_overlap_ns(a1, w)
    S["view"] = (a1 - ov, a1 - ov + w)
    S["page_seam"] = a1
    return ov / 1e9


def confirm_page_and_review() -> int:
    """Space: every kept beat on the page with no manual mark becomes a manual beat (so the screen shows what is
    saved), except inside ECG-unusable spans; then the page is marked reviewed. One undo step. Returns the count."""
    a0, a1 = S["view"]
    b = S["beats"]
    t = b["t"].to_numpy()
    todo = np.flatnonzero(br.kept_mask(b) & (b["manual"].to_numpy() == "") & (t >= a0) & (t <= a1)
                          & ~br.in_spans(t, S["unusable"]))
    g = EditGroup()
    for i in todo.tolist():
        g.mark(i, True, "confirmed (page reviewed)")
    g.ops.append(("reviewed", list(S["reviewed"])))
    S["reviewed"] = br.merge_spans(S["reviewed"] + [S["view"]])
    g.commit()
    S["dirty"] = True
    retrain_async()
    schedule_journal()
    return len(todo)


def _span_at(spans: list[tuple[int, int]], t: int) -> tuple[int, int] | None:
    return next(((s, e) for s, e in spans if s <= t <= e), None)


def apply_gap(req: dict) -> str:
    """U key (review.js): add an ECG-unusable span, accept a suggested one (step-05 QC_unusable_ecg), or remove one."""
    if req["id"] <= S.get("gap_applied", 0):
        return no_update
    S["gap_applied"] = req["id"]
    g = EditGroup()
    g.ops.append(("unusable", list(S["unusable"])))
    if req["op"] == "add":
        s, e = sorted((x_to_ns(req["t0"]), x_to_ns(req["t1"])))
        if e - s < MIN_GAP_S * 1e9:
            return f"ECG-unusable span not added: shorter than {MIN_GAP_S:g} s"
        S["unusable"] = br.merge_spans(S["unusable"] + [(s, e)])
        msg = f"marked ECG unusable {clock(s)} – {clock(e)}"
    elif req["op"] == "accept":
        span = _span_at(S["qc"], x_to_ns(req["t"]))
        if span is None:
            return "no suggested ECG gap under the cursor"
        S["unusable"] = br.merge_spans(S["unusable"] + [span])
        msg = f"accepted suggested gap {clock(span[0])} – {clock(span[1])} as ECG unusable"
    elif req["op"] == "remove":
        span = _span_at(S["unusable"], x_to_ns(req["t"]))
        if span is None:
            return "no ECG-unusable span under the cursor"
        S["unusable"] = [x for x in S["unusable"] if x != span]
        msg = f"removed ECG-unusable span {clock(span[0])} – {clock(span[1])}"
    else:
        raise ValueError(f"unknown gap op {req['op']!r}")
    g.commit()
    S["dirty"] = True
    schedule_journal()
    return msg


def resume_point(start: int) -> tuple[int, int] | None:
    """(last manually kept beat, first unchecked kept beat or -1) of the verified run at or after ``start``:
    skip unchecked kept beats up to the first manual one, then follow consecutive manual beats forward
    (removed beats are not kept, so they do not break the run). None if no manual beat follows ``start``."""
    b = S["beats"]
    kept = br.kept_mask(b)
    kt = b.loc[kept, "t"].to_numpy()
    ok = (b.loc[kept, "manual"].to_numpy() == "ok") | br.in_spans(kt, S["unusable"])   # unusable ECG counts as done
    i0 = int(np.searchsorted(kt, start))
    first = np.flatnonzero(ok[i0:])
    if not len(first):
        return None
    i = i0 + int(first[0])
    gap = np.flatnonzero(~ok[i:])
    if not len(gap):
        return int(kt[-1]), -1
    k = i + int(gap[0])
    return int(kt[k - 1]), int(kt[k])


def pick_up() -> str:
    """Jump to the end of the verified run from the view's left edge, laid out like a Space page turn."""
    r = resume_point(S["view"][0])
    if r is None:
        return f"no manually kept beats after {clock(S['view'][0])}"
    last, nxt = r
    w = S["view"][1] - S["view"][0]
    end = last + (min(int(0.25 * (nxt - last)), int(1e9)) if nxt > 0 else int(0.2e9))   # seam just after the last checked beat
    ov = page_overlap_ns(end, w)
    S["view"] = (end - ov, end - ov + w)
    S["page_seam"] = end
    tail = f"; next unchecked beat {clock(nxt)}" if nxt > 0 else "; no unchecked beats after it"
    return f"picked up after the last manual beat in this run, {clock(last)}{tail}"


def page_back() -> float:
    a0, a1 = S["view"]
    w = a1 - a0
    ov = int(w * PAGE_OVERLAP_FRAC)            # keep a sliver of the current page at the right edge
    S["view"] = (a0 - w + ov, a0 + ov)
    S["page_seam"] = a0             # the edge of the page you came from
    return ov / 1e9


# ── layout ───────────────────────────────────────────────────────────────────

HIDDEN_BUTTONS = ["k-left", "k-right", "k-review", "k-undo", "k-save", "k-w1", "k-w2", "k-w3", "k-log",
                  "k-back", "k-resume"]


def key_table(rows: list[tuple[str, str]]) -> html.Table:
    return html.Table(className="keys", children=[
        html.Tr([html.Td(html.Kbd(k)), html.Td(v)]) for k, v in rows])


def legend_row(color: str, glyph: str, text: str) -> html.Div:
    return html.Div([html.Span(glyph, style={"color": color, "width": "22px", "display": "inline-block"}), text],
                    className="legend-row")


def blank_figure(text: str, height: int) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(paper_bgcolor=THEME["paper"], plot_bgcolor=THEME["plot"], height=height,
                      font=dict(color=THEME["muted"]), xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=10, r=10, t=10, b=10),
                      annotations=[dict(text=text, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")])
    return fig


def make_layout(dataset: str | None, deployment: str | None) -> html.Div:
    datasets = datasets_with_pkl()
    return html.Div(className="app", children=[
        html.Div(className="main", children=[
            html.Div(className="topbar", children=[
                html.Span("Heartbeat review", className="title"),
                dcc.Dropdown(id="dd-dataset", options=datasets, value=dataset, placeholder="dataset",
                             clearable=False, className="dd dd-wide"),
                dcc.Dropdown(id="dd-deployment", options=deployments_with_pkl(dataset) if dataset else [],
                             value=deployment, placeholder="deployment", clearable=False, className="dd"),
                html.Button("Load", id="b-load", n_clicks=0, className="btn primary"),
                html.Span("⌨ review keys active", id="keys-state", className="keys-state",
                          title="Keys drive the review unless a text field has focus; Esc returns them"),
                html.Div([html.Div(id="load-info", className="subtitle"),
                          html.Div(id="status", className="status")], className="status-col"),
                html.Div(className="actions", children=[
                    html.Button("Undo (Z)", id="b-undo", n_clicks=0, className="btn"),
                    html.Button("Save annotations (S)", id="b-save", n_clicks=0, className="btn primary",
                                title="Writes the annotations file (01_raw-data/…_01_GUI_Notes.xlsx); data.pkl is unchanged"),
                ]),
            ]),
            dcc.Graph(id="overview", figure=blank_figure("", 150), config={"displayModeBar": False},
                      style={"height": "150px"}),
            html.Div(className="graph-wrap", children=[
                dcc.Graph(id="graph", figure=blank_figure("Pick a dataset and deployment, then Load", 860),
                          config={"scrollZoom": False, "displaylogo": False, "doubleClick": False,
                                  "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]},
                          style={"height": "860px"}),
                html.Div(id="hover-line", className="hover-line"),
                html.Div(id="hover-line-hr", className="hover-line"),
                html.Div(id="gap-start", className="gap-start"),
                html.Div(id="a-brush", className="a-brush"),
                html.Div(id="hover-hint", className="hover-hint"),
            ]),
        ]),
        html.Div(className="sidebar", children=[
            html.Div(className="card", children=[
                html.Div("Review", className="card-title"),
                html.Button("✓ Confirm page → next (Space)", id="b-review", n_clicks=0, className="btn primary wide",
                            title="Confirm every unmarked kept beat on this page as manual (outside ECG-unusable spans), "
                                  "mark the page reviewed and open the next one, keeping a sliver of this page at the left; "
                                  "a dashed 'new ▸' line marks where unseen data starts. Shift+Space goes back."),
                html.Button("⏭ Pick up where I left off (G)", id="b-resume", n_clicks=0, className="btn wide",
                            title="From the left edge of the view, follow the run of manually kept beats and open a "
                                  "page at its end: the first kept beat you have not checked yet"),
                html.Div("Window", className="field-label"),
                dcc.RadioItems(id="window", options=[{"label": f"{v} s", "value": k} for k, v in WINDOWS_S.items()],
                               value="1", inline=True, className="radios"),
                dcc.Checklist(id="ecg-hp", options=[{"label": f"{ECG_HP_HZ:g} Hz high-pass ECG (display)", "value": "hp"}],
                              value=["hp"], className="checks"),
                dcc.Checklist(id="marker-lane", options=[{"label": "Markers in a lane above the ECG", "value": "lane"}],
                              value=["lane"], className="checks"),
                html.Div(id="counts", className="small counts"),
            ]),
            html.Div(className="card", children=[
                html.Div("Changes", className="card-title"),
                html.Pre(id="change-log", className="change-log"),
                html.Button("Copy list + save annotations (C)", id="b-log", n_clicks=0, className="btn wide"),
                html.Div(id="notes-info", className="hint"),
            ]),
            html.Div(className="card", children=[
                html.Div("Keys", className="card-title"),
                html.Div("Hover a beat: it gets a ring and a hint says what happens.", className="hint top"),
                key_table([
                    ("click", "auto beat → manual · manual → removed · removed → manual"),
                    ("click empty ECG", "add a beat at the ringed peak"),
                    ("K / M", "accept or confirm / remove the hovered beat"),
                    ("J / L", "nudge it to the previous / next peak"),
                    ("hold A", "confirm brush: green beats it touches turn manual ([ / ] size)"),
                    ("Space", "confirm the page's beats, mark it reviewed, next page"),
                    ("U … U", "mark ECG unusable from here to there (U on a suggested gap accepts it)"),
                    ("Shift+U", "remove the ECG-unusable span under the cursor"),
                    ("Shift+Space", "previous page"),
                    ("G", "pick up where I left off"),
                    ("click HR row", "jump to that time (if it is off this page)"),
                    ("← / → · swipe", "pan half a window"),
                    ("1 / 2 / 3", "window 10 s / 30 s / 2 min"),
                    ("= / -", "zoom to 5 s at the cursor / back to the previous view"),
                    ("Z · S · C", "undo · save annotations · copy changes"),
                    ("Esc", "cancel a gap start · give keys back from a field"),
                ]),
                html.Div(className="legend", children=[
                    legend_row(COLORS["kept_auto"], "○", "auto: accepted"),
                    legend_row(COLORS["kept_suggested"], "○", "auto: gap fill"),
                    legend_row(COLORS["rej_auto"], "×", "auto: rejected"),
                    legend_row(COLORS["kept_manual"], "◯", "manual: kept (ring outside the auto mark)"),
                    legend_row(COLORS["rej_manual"], "✕", "manual: removed"),
                    legend_row(COLORS["checked"], "━", "HR row: manual HR (verified RRs only)"),
                    legend_row(COLORS["checked"], "●", "overview: stretches with manual beats"),
                    legend_row("#95ccfe", "▭", f"HR row band: this page ({HR_CONTEXT}× wider axis)"),
                    legend_row("#8eb0cb", "▮", "ECG blanked (corrupted raw page)"),
                    legend_row("#ff8a80", "▮", "suggested ECG gap (step 05; U accepts)"),
                    legend_row("#ff5252", "▯", "ECG unusable (manual)"),
                    legend_row(DEPTH_COLOR, "━", "HR row, right axis: depth (dives shaded)"),
                ]),
            ]),
            html.Div(className="card", children=[
                html.Div("Beat model", className="card-title"),
                html.Div(id="model-info", className="small model-info"),
                html.Button("Save model", id="b-save-model", n_clicks=0, className="btn wide",
                            title="Save the beat model (.joblib) to seed review of another recording with --model"),
            ]),
            html.Div(className="card", children=[
                html.Div("data.pkl", className="card-title"),
                html.Button("Rewrite data.pkl with annotations", id="b-rewrite-pkl", n_clicks=0, className="btn wide",
                            title="Copies the saved annotations into data.pkl's event_data (no backup). Needed before "
                                  "re-running steps that read data.pkl (e.g. 05's manually_derived_hr, 06 export); "
                                  "the review itself only needs Save annotations."),
                html.Div("Annotations autosave (every Space / G and 30 s after a change). Rewrite data.pkl only "
                         "before running pipeline steps on it.", className="hint"),
            ]),
        ]),
        dcc.Interval(id="tick", interval=1000),
        dcc.Store(id="init", data=0),
        dcc.Store(id="gen", data=0),
        dcc.Store(id="refresh", data=0),
        dcc.Store(id="view-data"),
        dcc.Store(id="edit-queue", data={"edits": []}),
        dcc.Store(id="gap-req", data={"id": 0}),
        dcc.Store(id="jump-req"),
        dcc.Store(id="zoom-req"),
        dcc.Store(id="edit-ack", data=0),
        dcc.Store(id="cs-sink-1"),
        dcc.Store(id="cs-sink-2"),
        html.Div([html.Button(id=i, n_clicks=0, style={"display": "none"}) for i in HIDDEN_BUTTONS]),
    ])


# ── app & callbacks ──────────────────────────────────────────────────────────

MODEL_ARG: dict = {"path": None}   # --model, applied to every load
app = Dash(__name__, title="Heartbeat review", assets_folder=str(pathlib.Path(__file__).with_name("assets")))


def model_text() -> list:
    m = S["model"]
    if m.trained:
        coef = " · ".join(f"{k} {v:+.2f}" for k, v in m.coefficients().items())
        head = f"trained on {m.n_pos:,} beats / {m.n_neg:,} non-beats (fit acc {m.cv_accuracy:.2f})"
    else:
        head = (f"heuristic (template + prominence + RR fit) until ≥{bm.MIN_LABELS_PER_CLASS} beats and "
                f"non-beats are labelled ({m.n_pos} / {m.n_neg} so far)")
        coef = ""
    busy = " · retraining …" if S["training"] else ""
    return [html.Div(head + busy), html.Div(coef, className="hint"), html.Div(f"R polarity {m.polarity:+.0f}", className="hint")]


def counts_text() -> list:
    b = S["beats"]
    kept = br.kept_mask(b)
    total = (S["ecg"].t[-1] - S["ecg"].t[0]) / 1e9
    rev = sum(e - s for s, e in S["reviewed"]) / 1e9
    return [html.Div(f"{int(kept.sum()):,} kept beats"),
            html.Div(f"{int((b['manual'] == 'ok').sum()):,} manual ok · {int((b['manual'] == 'reject').sum()):,} removed"),
            html.Div(f"reviewed {rev / 60:.1f} min ({100 * rev / total:.2f} % of record)"),
            html.Div(f"{len(S['undo'])} undoable edits this session", className="hint")]


def side_panels() -> tuple:
    return model_text(), counts_text(), change_log_text()


@app.callback(
    Output("graph", "figure"), Output("overview", "figure"), Output("status", "children"),
    Output("model-info", "children"), Output("counts", "children"),
    Output("change-log", "children"), Output("view-data", "data"),
    Input("graph", "relayoutData"), Input("overview", "clickData"),
    Input("b-review", "n_clicks"), Input("b-undo", "n_clicks"), Input("window", "value"),
    Input("k-left", "n_clicks"), Input("k-right", "n_clicks"),
    Input("k-review", "n_clicks"), Input("k-back", "n_clicks"), Input("k-undo", "n_clicks"),
    Input("b-resume", "n_clicks"), Input("k-resume", "n_clicks"), Input("ecg-hp", "value"), Input("marker-lane", "value"),
    Input("k-w1", "n_clicks"), Input("k-w2", "n_clicks"), Input("k-w3", "n_clicks"),
    Input("gap-req", "data"), Input("jump-req", "data"), Input("zoom-req", "data"),
    Input("init", "data"), Input("refresh", "data"),
    State("edit-queue", "data"),
)
def route(relayout, ov_click, *rest):
    queue = rest[-1]
    trig = ctx.triggered_id
    msg = no_update
    programmatic = True
    if APP["loading"] or not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        pending_msg = apply_pending(queue)   # browser edits still in flight are applied before anything else
        if trig in (None, "init", "refresh"):
            pass  # first render: fill markers, HR, filters and the resampled ECG for the starting view
        elif trig == "graph":
            programmatic = False
            if not relayout:
                raise PreventUpdate
            keys = [k for k in relayout if k.startswith("xaxis") and not k.startswith("xaxis4")]   # HR axis follows the view
            if any(k.endswith("autorange") for k in keys):          # HR / depth axes follow the view
                S["view"] = (int(S["ecg"].t[0]), int(S["ecg"].t[-1]))
                programmatic = True
            else:
                r0 = next((relayout[k] for k in keys if k.endswith("range[0]")), None)
                r1 = next((relayout[k] for k in keys if k.endswith("range[1]")), None)
                if r0 is None and any(k.endswith(".range") for k in keys):
                    r0, r1 = relayout[next(k for k in keys if k.endswith(".range"))]
                if r0 is None:
                    raise PreventUpdate
                S["view"] = (x_to_ns(r0), x_to_ns(r1))
        elif trig == "overview":
            set_view_center(x_to_ns(ov_click["points"][0]["x"]), S["window_s"])
        elif trig in ("b-review", "k-review"):
            a0, a1 = S["view"]
            n = confirm_page_and_review()
            overlap = page_forward()
            autosave_now()
            msg = (f"confirmed {n} beats · marked {clock(a0)} – {clock(a1)} reviewed · "
                   f"next page ({overlap:.1f} s overlap)")
        elif trig == "zoom-req":
            req = ctx.inputs["zoom-req.data"]
            if req["op"] == "in":
                S["zoom_stack"].append(S["view"])
                set_view_center(x_to_ns(req["t"]), ZOOM_S)
                msg = f"zoomed to {ZOOM_S:g} s around {clock(x_to_ns(req['t']))} (- goes back)"
            elif S["zoom_stack"]:
                S["view"] = S["zoom_stack"].pop()
                msg = "back to the previous view"
            else:
                msg = "no zoom to go back from"
        elif trig == "jump-req":
            tj = x_to_ns(ctx.inputs["jump-req.data"]["t"])
            if S["view"][0] <= tj <= S["view"][1]:
                msg = f"{clock(tj)} is already on this page"
            else:
                set_view_center(tj, S["window_s"])
                msg = f"jumped to {clock(tj)}"
        elif trig == "gap-req":
            msg = apply_gap(ctx.inputs["gap-req.data"])
        elif trig == "ecg-hp":
            S["ecg_hp_on"] = "hp" in (ctx.inputs["ecg-hp.value"] or [])
            S["fig"].hf_data[0]["y"] = ecg_display()   # documented plotly-resampler way to swap a trace's data
            msg = f"ECG row: {ecg_title()}"
        elif trig == "marker-lane":
            S["marker_lane"] = "lane" in (ctx.inputs["marker-lane.value"] or [])
            msg = "markers in a lane above the ECG" if S["marker_lane"] else "markers on the ECG peaks"
        elif trig in ("b-resume", "k-resume"):
            msg = pick_up()
            autosave_now()
        elif trig == "k-back":
            overlap = page_back()
            msg = f"previous page ({overlap:.1f} s overlap)"
        elif trig in ("b-undo", "k-undo"):
            undo()
            S["dirty"] = True
            schedule_journal()
            msg = "undone"
        elif trig in ("k-left", "k-right"):
            w = S["view"][1] - S["view"][0]
            step = w // 2 * (1 if trig == "k-right" else -1)
            S["view"] = (S["view"][0] + step, S["view"][1] + step)
        elif trig in ("window", "k-w1", "k-w2", "k-w3"):
            key = ctx.inputs["window.value"] if trig == "window" else trig[-1]
            S["window_s"] = WINDOWS_S[key]
            set_view_center((S["view"][0] + S["view"][1]) // 2, S["window_s"])
        if msg is no_update and pending_msg:
            msg = pending_msg
        patch, vd = main_patch(programmatic)
        return (patch, overview_patch(), msg, *side_panels(), vd)


@app.callback(
    Output("edit-ack", "data"), Output("status", "children", allow_duplicate=True),
    Output("overview", "figure", allow_duplicate=True),
    Output("model-info", "children", allow_duplicate=True),
    Output("counts", "children", allow_duplicate=True), Output("change-log", "children", allow_duplicate=True),
    Input("edit-queue", "data"), prevent_initial_call=True,
)
def _edits(queue):
    """Browser edits (review.js) arrive here; the browser has already redrawn, so only text panels return."""
    if APP["loading"] or not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        msg = apply_pending(queue)
        p = Patch()
        p["data"][OV_CHECKED_TRACE]["x"], p["data"][OV_CHECKED_TRACE]["y"] = overview_checked()
        return (S["applied_id"], msg or no_update, p, *side_panels())


@app.callback(Output("status", "children", allow_duplicate=True), Input("b-save", "n_clicks"),
              Input("k-save", "n_clicks"), State("edit-queue", "data"), prevent_initial_call=True)
def _save(_a, _b, queue):
    if not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        apply_pending(queue)
        if S["saving"]:
            return "a save is already running"
        autosave_now()
    return f"saving annotations to {S['gui_path'].name} (data.pkl unchanged)"


@app.callback(Output("status", "children", allow_duplicate=True), Input("b-rewrite-pkl", "n_clicks"),
              State("edit-queue", "data"), prevent_initial_call=True)
def _rewrite_pkl(_, queue):
    if not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        apply_pending(queue)
        if S.get("pkl_status", "").startswith("rewriting"):
            return "data.pkl is already being rewritten"
        S["pkl_status"] = "rewriting data.pkl ..."
    threading.Thread(target=rewrite_pkl, daemon=True).start()
    return "rewriting data.pkl with the annotations in the background (a few minutes for a large record)"


@app.callback(Output("status", "children", allow_duplicate=True), Input("b-log", "n_clicks"),
              Input("k-log", "n_clicks"), State("edit-queue", "data"), prevent_initial_call=True)
def _write_notes(_a, _b, queue):
    """C: review.js copies the change list to the clipboard; here the annotations are saved too."""
    if not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        apply_pending(queue)
        autosave_now()
    return f"change list copied · saving annotations to {S['gui_path'].name}"


@app.callback(Output("status", "children", allow_duplicate=True), Input("b-save-model", "n_clicks"),
              prevent_initial_call=True)
def _save_model(_):
    if not S.get("fig"):
        raise PreventUpdate
    with LOCK:
        path = S["out_dir"] / f"heartbeat_model_{S['deployment']}_{datetime.now():%Y-%m-%d_%H-%M}.joblib"
        S["model"].save(str(path))
    return f"model saved: {path}"


@app.callback(Output("b-save", "children"), Output("load-info", "children"),
              Output("notes-info", "children"),
              Output("graph", "figure", allow_duplicate=True), Output("overview", "figure", allow_duplicate=True),
              Output("gen", "data"), Output("refresh", "data"),
              Input("tick", "n_intervals"), State("gen", "data"), prevent_initial_call=True)
def _tick(_, seen_gen):
    if APP["loading"]:
        return no_update, APP["loading"], no_update, no_update, no_update, no_update, no_update
    if S.get("fig"):
        with LOCK:
            if S["dirty"] and not S["saving"] and time.time() - S["last_save"] >= AUTOSAVE_S:
                autosave_now()
    save = S.get("save_status", "")
    notes = ""
    if S.get("gui_path"):
        notes = S.get("notes_status") or f"annotations: {S['gui_path'].parent.name}/{S['gui_path'].name}"
        if S["dirty"]:
            notes += " · unsaved changes (autosave)"
        pkl_t = datetime.fromtimestamp(S["pkl_path"].stat().st_mtime)
        notes += f" · data.pkl: {S.get('pkl_status') or f'last written {pkl_t:%m-%d %H:%M}'}"
    labels = ("Save annotations (S)" + (f" · {save}" if save else ""), APP["loaded"], notes)
    if APP["gen"] != seen_gen and S.get("fig"):
        with LOCK:
            a, z = to_local_str(np.array(S["view"]))
            w = to_local_str(np.array(hr_window(*S["view"])))
            S["fig"].update_layout(xaxis_range=[a, z], xaxis2_range=[a, z], xaxis3_range=[a, z],
                                   xaxis4_range=w)
            return (*labels, S["fig"], build_overview(), APP["gen"], APP["gen"])
    return (*labels, no_update, no_update, no_update, no_update)


@app.callback(Output("dd-deployment", "options"), Output("dd-deployment", "value"),
              Input("dd-dataset", "value"), State("dd-deployment", "value"), prevent_initial_call=True)
def _deployments(dataset, current):
    deps = deployments_with_pkl(dataset)
    return deps, current if current in deps else None


@app.callback(Output("status", "children", allow_duplicate=True), Input("b-load", "n_clicks"),
              State("dd-dataset", "value"), State("dd-deployment", "value"), prevent_initial_call=True)
def _load(_, dataset, deployment):
    if not dataset or not deployment:
        return "pick a dataset and a deployment first"
    if APP["loading"]:
        return "already loading, please wait"
    threading.Thread(target=load_worker, args=(dataset, deployment, MODEL_ARG["path"]), daemon=True).start()
    return f"loading {deployment} ..."


# browser-side state (assets/review.js): new view data from the server, and acknowledgements of edits
app.clientside_callback(ClientsideFunction("hrv", "onViewData"), Output("cs-sink-1", "data"), Input("view-data", "data"))
app.clientside_callback(ClientsideFunction("hrv", "onAck"), Output("cs-sink-2", "data"), Input("edit-ack", "data"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="preselect (and with --deployment, auto-load) a dataset")
    ap.add_argument("--deployment", help="preselect and auto-load a deployment")
    ap.add_argument("--model", help="beat model .joblib saved by this app (e.g. from another deployment)")
    ap.add_argument("--port", type=int, default=8503)
    args = ap.parse_args()
    MODEL_ARG["path"] = args.model
    app.layout = make_layout(args.dataset, args.deployment)
    if args.dataset and args.deployment:
        threading.Thread(target=load_worker, args=(args.dataset, args.deployment, args.model), daemon=True).start()
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    app.run(port=args.port, debug=False)


if __name__ == "__main__":
    main()
