"""
Peak Detection Review (Dash)
----------------------------
Step-by-step review of HR / stroke peak detection on full-rate data:

  1  Load data      dataset + deployment (saved settings load with it)
  2  Choose window  signal/channel, start + length (slider or typed), Prev/Next
  3  Run            detection + the pipeline's cleanup on that window
  4  Tune           sensitivity sliders (left = stricter, right = more sensitive);
                    with Auto-update on, every change re-runs the window
  5  Save           write the settings to the deployment's parameter_log.json

The "Where beats were lost" chart counts beats through each criterion in the order the
pipeline applies them, next to an independent standard QRS detector (wfdb XQRS), so the
criterion to loosen is obvious. Plots use plot_tag_data_interactive (color_mappings.json)
with plotly-resampler, so the 256 Hz ECG stays zoomable. Settings keys, defaults, cleanup
and markers are shared with streamlit/pages/6_peak_detect.py and step 05
(pyologger.process_data.peak_review / hr_cleanup). Nothing here writes data.pkl.
The previous 7-stage app is dash/peak_detect_app/app_staged.py.

Run (root EcoViz_DiveDB venv):
    cd pyologger
    ../venv/bin/python dash/peak_detect_app/app.py [--port 8502]
"""
import argparse
import copy
import math
import os
import pathlib
import pickle
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.signal import butter, sosfiltfilt
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

_PYOLOGGER_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PYOLOGGER_ROOT))

from pyologger.plot_data.plotter import plot_tag_data_interactive  # noqa: E402
from pyologger.process_data.peak_detect import peak_detect, process_rate  # noqa: E402
from pyologger.process_data.peak_review import (  # noqa: E402
    ACTIVE_BEAT_KEYS,
    DETECTION_PARAM_KEYS,
    base_default_events,
    beat_waterfall,
    build_event_overlays,
    checkbox_config,
    collect_setting_usage,
    default_plot_signals,
    get_pipeline_default_params,
    hr_cleanup_checkbox_config,
    hr_cleanup_config,
    marker_key_entries,
    match_beats,
    review_heartbeat_cleanup,
    safe_bool,
    slider_config,
    upsert_heartbeat_cleanup_events,
    validate_filter_params,
    xqrs_reference,
)
from pyologger.process_data.sampling import calculate_sampling_frequency  # noqa: E402
from pyologger.utils.folder_manager import load_configuration  # noqa: E402
from pyologger.utils.param_manager import ParamManager  # noqa: E402

_config, DATA_DIR, COLOR_MAPPING_PATH, _ = load_configuration()

DERIVATIVE_OPTIONS = ["normalized", "smoothed", "narrow_bandpass", "broad_bandpass", "spikeless", "raw"]
CONFLICT_MODES = {"legacy": None, "regularity": "regularity"}
# Rate-detection signals process_rate / cleanup create for the run window (not in data.pkl yet).
DERIVED_SIGNALS = {
    "heart_rate": ["heart_rate", "hr_broad_bandpass", "hr_narrow_bandpass", "hr_smoothed", "hr_normalized", "heart_rate_fixed"],
    "stroke_rate": ["stroke_rate", "sr_broad_bandpass", "sr_narrow_bandpass", "sr_smoothed", "sr_normalized"],
}
RUN_EVENT_KEYS = {
    "heart_rate": ["heartbeat_auto_detect_accepted", "heartbeat_auto_detect_rejected",
                   "heartbeat_auto_detect_cleanup_rejected", "heartbeat_auto_detect_suggested", "heartbeat_auto_detect_gap",
                   "QC_usable_ecg", "QC_unusable_ecg"],
    "stroke_rate": ["strokebeat_auto_detect_accepted", "strokebeat_auto_detect_rejected"],
}

BEAT_MARKER_KEYS = {
    "heart_rate": ["heartbeat_auto_detect_accepted", "heartbeat_auto_detect_rejected",
                   "heartbeat_auto_detect_cleanup_rejected", "heartbeat_auto_detect_suggested"],
    "stroke_rate": ["strokebeat_auto_detect_accepted", "strokebeat_auto_detect_rejected"],
}

# Plain background shading for QC: muted green (usable) stays in the background, red (unusable) stands out.
QC_SHADING = {"QC_usable_ecg": "rgba(80, 160, 95, 0.18)", "QC_unusable_ecg": "rgba(225, 70, 60, 0.30)"}
# State events as a plain background rectangle behind the traces (the plotter's default is a
# thick line through the middle of the row).
STATE_BACKGROUND = {"shade_mode": "all_y", "draw_line": False}
OTHER_STATE_OPACITY = 0.15  # dive, HR gap, ...: colours from color_mappings.json can be fully opaque

DURATION_SLIDER_MAX_MIN = 30
MARK_SPACINGS_SEC = (60, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400)
TIME_FMT = "%Y-%m-%d %H:%M:%S"
XQRS_TOLERANCE_SEC = 0.1
ECG_DISPLAY_HIGHPASS_HZ = 1.0
DISPLAY_FILTER_PAD = pd.Timedelta(seconds=5)  # filter a little beyond the window to avoid edge effects

# Numeric settings: (key, label, slider_lo, slider_hi, step, sensitive_side, scale, help).
# sensitive_side: "low" = lower values keep more beats (slider reversed so right = more
# sensitive); "high" = higher values keep more beats; None = no sensitivity direction.
# scale: "log" (values spanning decades), "log1p" (log10(1 + v), for ranges starting at 0) or
# "lin" (signed / small integer settings; `step` applies). Ticks follow a 1-2-5 series and
# Shift-drag snaps to 1-2-3-5. Ranges are practical bounds; the number box accepts any value.
DETECTION_SPEC = [
    ("PEAK_HEIGHT", "Peak threshold (normalized trace)", -2.0, 3.0, 0.05, "low", "lin",
     "Candidates must rise above this on the normalized detection trace."),
    ("PEAK_DISTANCE_SEC", "Minimum peak spacing (s)", 0.05, 2.0, None, "low", "log",
     "Closer candidates are merged into one (keeps the later)."),
    ("MIN_PEAK_HEIGHT", "Minimum peak height (smoothed)", 0.0, 1000.0, None, "low", "log1p",
     "Detected peaks lower than this on the smoothed trace are rejected."),
    ("MAX_PEAK_HEIGHT", "Maximum peak height (smoothed)", 100.0, 1_000_000.0, None, "high", "log",
     "Detected peaks higher than this (artefact spikes) are rejected."),
]
CLEANUP_SPEC = [
    ("ANTI_DOUBLE_GAP_FACTOR", "Conflict gap factor (× local RR)", 0.2, 1.0, None, "low", "log",
     "Two beats closer than this × the local RR are treated as one heartbeat; one is removed."),
    ("HR_JUMP_FRAC", "HR jump tolerance (fraction)", 0.1, 5.0, None, "high", "log",
     "HR rising by more than this is cleaned as an extra beat; HR falling by more than this "
     "triggers the missed-beat fill (so lower values also add more fills)."),
    ("MIN_RR_SEC", "Minimum RR interval (s)", 0.1, 2.0, None, "low", "log",
     "Intervals shorter than this are invalid (HR left blank)."),
    ("MAX_HR_BPM", "Maximum HR (bpm)", 30.0, 400.0, None, "high", "log", "Upper HR clip."),
    ("MIN_HR_BPM", "Minimum HR (bpm)", 0.0, 100.0, None, "low", "log1p", "Lower HR clip."),
]
ADVANCED_SPEC = [
    ("BROAD_LOW_CUTOFF", "Broad band low cut (Hz)", 0.05, 20.0, None, None, "log", ""),
    ("BROAD_HIGH_CUTOFF", "Broad band high cut (Hz)", 1.0, 200.0, None, None, "log", ""),
    ("NARROW_LOW_CUTOFF", "Narrow band low cut (Hz)", 0.1, 50.0, None, None, "log", ""),
    ("NARROW_HIGH_CUTOFF", "Narrow band high cut (Hz)", 1.0, 200.0, None, None, "log", ""),
    ("FILTER_ORDER", "Filter order", 1, 8, 1, None, "lin", ""),
    ("SPIKE_THRESHOLD", "Spike threshold", 10, 5000, None, None, "log", ""),
    ("SMOOTH_SEC_MULTIPLIER", "Smoothing window (s)", 0.01, 5.0, None, None, "log", ""),
    ("WINDOW_SIZE_MULTIPLIER", "Normalization window (s)", 0.1, 50.0, None, None, "log", ""),
    ("NORMALIZATION_NOISE", "Normalization std floor", 1e-10, 0.5, None, None, "log", ""),
    ("SEARCH_RADIUS_SEC", "Peak refinement radius (s)", 0.01, 2.0, None, None, "log", ""),
    ("ANTI_DOUBLE_ROLLING_WINDOW_SEC", "Local RR window (s)", 1.0, 120.0, None, None, "log", ""),
]
NUMERIC_SPEC = {row[0]: row for row in DETECTION_SPEC + CLEANUP_SPEC + ADVANCED_SPEC}
_SHARED_NUMERIC = {key for _, key, *_ in slider_config + hr_cleanup_config}
assert set(NUMERIC_SPEC) == _SHARED_NUMERIC, f"slider spec out of sync with peak_review: {set(NUMERIC_SPEC) ^ _SHARED_NUMERIC}"

COLORS = {"total": "#8eb0cb", "loss": "#eb6834", "gain": "#1bc6c6", "reference": "#95ccfe", "ink": "#b8d4ee"}
# Main timeseries: white plot on the dark-blue page (signal colours read best on white).
PLOT_LIGHT = {"paper": "#ffffff", "plot": "#ffffff", "text": "#1f2933", "muted": "#52514e", "grid": "#e6e5e1",
              "control": "#eef1f4", "active": "#c7d7e6"}
# Summary chart / placeholders: colours shared with dash/integrated (dark-blue theme).
FIG_THEME = {"paper": "#0a2b42", "plot": "#08263a", "text": "#d1e5fa", "muted": "#8eb0cb",
             "grid": "rgba(115,169,196,0.18)", "control": "#182c3d", "active": "#286591"}

# Single-user local app: the loaded deployment and the current resampler figure live here.
# "view" = the x-range currently shown (local wall-clock strings, as plotted); "window" = last run's (t0, t1).
STATE: dict = {"data_pkl": None, "param_manager": None, "fig": None, "t_origin": None, "span_sec": None,
               "has_run": False, "view": None, "window": None}


def section_for(mode: str) -> str:
    return "hr_peak_detection_settings" if mode == "heart_rate" else "stroke_peak_detection_settings"


def list_datasets() -> list[str]:
    return sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and not d.startswith("00_"))


def list_deployments(dataset: str) -> list[str]:
    root = os.path.join(DATA_DIR, dataset)
    return sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "outputs", "data.pkl")))


def resolved_params(mode: str) -> dict:
    """Saved deployment params, with pipeline defaults filling missing keys (as step 05 does)."""
    saved = STATE["param_manager"].get_from_config(variable_names=DETECTION_PARAM_KEYS, section=section_for(mode))
    params = get_pipeline_default_params(mode)
    params.update({k: v for k, v in saved.items() if v is not None})
    params.setdefault("DETECTION_DERIVATIVE_CHANNELS", ["normalized"])
    params.setdefault("HR_CONFLICT_RESOLUTION", saved.get("HR_CONFLICT_RESOLUTION"))
    return params


# ── slider <-> value mapping ─────────────────────────────────────────────────
SNAP_MANTISSAS = (1, 2, 3, 5, 10)
TICK_MANTISSAS = (1, 2, 5)
POS_STEP = 0.005  # slider resolution in log10 units


def highpassed_window(d, signal: str, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """Display-only copy of `signal` around the window with a zero-phase Butterworth high-pass
    (removes baseline wander so QRS complexes stand out). data.pkl and detection are untouched."""
    df = d.signal_data[signal]
    part = df[(df["datetime"] >= t0 - DISPLAY_FILTER_PAD) & (df["datetime"] < t1 + DISPLAY_FILTER_PAD)].copy()
    fs = float(d.signal_info.get(signal, {}).get("sampling_frequency") or calculate_sampling_frequency(part["datetime"].head()))
    sos = butter(2, ECG_DISPLAY_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    for col in [c for c in part.columns if c != "datetime"]:
        part[col] = sosfiltfilt(sos, part[col].to_numpy(dtype=float))
    return part.reset_index(drop=True)


BEAT_MARKER_NAMES = {"detected (accepted)", "detected (rejected by detector)", "rejected by cleanup",
                     "added by cleanup (kept)", "stroke (accepted)", "stroke (rejected)"}


def place_beat_markers(fig) -> None:
    """Put beat markers just above each row's robust top (99.5th percentile of the plotted data).

    The plotter uses the row's maximum over the run window, so a single artefact spike (or the
    raw ECG range when the display high-pass is on) lifts every marker far above the trace."""
    hf = getattr(fig, "_hf_data", {})
    rows: dict[str, list[np.ndarray]] = {}
    for trace in fig.data:
        if trace.name in BEAT_MARKER_NAMES or trace.uid not in hf:
            continue
        y = np.asarray(hf[trace.uid]["y"], dtype=float)
        if y.size and np.isfinite(y).any():
            rows.setdefault(trace.yaxis or "y", []).append(y[np.isfinite(y)])
    for trace in fig.data:
        if trace.name not in BEAT_MARKER_NAMES or (trace.yaxis or "y") not in rows:
            continue
        values = np.concatenate(rows[trace.yaxis or "y"])
        lo, hi = np.percentile(values, [0.5, 99.5])
        level = hi + 0.08 * max(hi - lo, 1e-9)
        n = len(trace.x) if trace.x is not None else 0
        trace.y = np.full(n, level)
        if trace.uid in hf:  # resampled markers: keep the stored copy in step for later zooms
            hf[trace.uid]["y"] = np.full(len(hf[trace.uid]["y"]), level)


def to_pos(key: str, value: float) -> float:
    """Slider position: log10 / log10(1+v) / linear by scale, negated when lower = more sensitive."""
    _, _, _, _, _, side, scale, _ = NUMERIC_SPEC[key]
    value = float(value)
    if scale == "log":
        pos = math.log10(max(value, 1e-12))
    elif scale == "log1p":
        pos = math.log10(1 + max(value, 0.0))
    else:
        pos = value
    return -pos if side == "low" else pos


def nice_value(value: float) -> float:
    """Nearest 'round' number: 1, 2, 3, 5 x 10^k (sign kept), compared in log space."""
    if value == 0:
        return 0.0
    mag = abs(value)
    exp = math.floor(math.log10(mag))
    choices = [m * 10 ** exp for m in SNAP_MANTISSAS]
    best = min(choices, key=lambda c: abs(math.log10(c) - math.log10(mag)))
    return math.copysign(float(f"{best:.6g}"), value)


def from_pos(key: str, pos: float, snap: bool = False) -> float:
    """Value for a slider position; 3 significant figures, or a round 1-2-3-5 value when snapping."""
    _, _, _, _, step, side, scale, _ = NUMERIC_SPEC[key]
    pos = -pos if side == "low" else pos
    if scale == "log":
        value = 10 ** pos
    elif scale == "log1p":
        value = max(10 ** pos - 1, 0.0)
        if value < 0.5:
            return 0.0
    else:
        value = pos
    if snap:
        value = nice_value(value)
    if scale == "lin" and step:
        value = round(round(value / step) * step, 10)
        return int(value) if isinstance(step, int) else value
    return float(f"{value:.3g}")


def nice_ticks(key: str, max_ticks: int = 6) -> list[float]:
    """Readable ticks: an even 1-2-5 step for linear sliders; 1-2-5 values (plus 0) for log ones,
    keeping the values nearest both ends and thinning the rest by on-slider spacing."""
    _, _, lo, hi, _, _, scale, _ = NUMERIC_SPEC[key]
    if scale == "lin":
        raw = (hi - lo) / (max_ticks - 1)
        exp = math.floor(math.log10(raw))
        step = min((m * 10 ** exp for m in (1, 2, 5, 10) if m * 10 ** exp >= raw), default=10 ** (exp + 1))
        first = math.ceil(lo / step) * step
        return [float(f"{first + i * step:.6g}") for i in range(int((hi - first) / step + 1e-9) + 1)]
    cands = {m * 10.0 ** k for k in range(-10, 7) for m in TICK_MANTISSAS}
    if scale == "log1p":
        cands.add(0.0)
    cands = sorted((float(f"{c:.6g}") for c in cands if lo <= c <= hi), key=lambda v: to_pos(key, v))
    if len(cands) <= 2:
        return cands
    p_lo, p_hi = sorted((to_pos(key, lo), to_pos(key, hi)))
    min_gap = (p_hi - p_lo) / max_ticks
    kept = [cands[0], cands[-1]]
    for c in cands[1:-1]:
        if all(abs(to_pos(key, c) - to_pos(key, k)) >= min_gap for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda v: to_pos(key, v))


def mark_key(pos: float):
    """Dash drops slider marks whose keys are integer-valued floats (e.g. 3.0); use ints for those."""
    return int(pos) if float(pos).is_integer() else pos


def blank_figure(message: str, theme: dict = FIG_THEME) -> dict:
    return {"layout": {"xaxis": {"visible": False}, "yaxis": {"visible": False},
                       "paper_bgcolor": theme["paper"], "plot_bgcolor": theme["paper"],
                       "annotations": [{"text": message, "showarrow": False, "font": {"size": 13, "color": theme["muted"]}}]}}


def apply_plot_theme(fig) -> None:
    """White main-plot styling (plot_tag_data_interactive's light layout, made consistent)."""
    t = PLOT_LIGHT
    fig.update_layout(hoverlabel={"namelength": -1}, paper_bgcolor=t["paper"], plot_bgcolor=t["plot"],
                      font={"color": t["text"]}, legend={"font": {"color": t["text"]}},
                      title={"font": {"color": t["text"]}})
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["grid"], tickfont={"color": t["muted"]})
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["grid"], tickfont={"color": t["muted"]})
    for trace in fig.data:
        if trace.mode and "markers" in trace.mode and trace.opacity == 0.5:
            trace.opacity = 0.95
            trace.marker.line = {"color": "#ffffff", "width": 0.6}
            # Reason on top (it was truncated after the timestamp), time underneath.
            trace.hovertemplate = "<b>%{fullData.name}</b><br>%{x|%H:%M:%S.%L}<extra></extra>"
    for name in [k for k in fig.layout.to_plotly_json() if k.startswith("xaxis")]:
        axis = fig.layout[name]
        if axis.rangeselector and axis.rangeselector.buttons:
            axis.rangeselector.update(bgcolor=t["control"], activecolor=t["active"], font={"color": t["text"]})
        if axis.rangeslider and axis.rangeslider.visible:
            axis.rangeslider.update(bgcolor="#f6f7f8", bordercolor=t["grid"])


def fmt(value: float) -> str:
    return f"{value:.0e}" if 0 < abs(value) < 1e-3 or abs(value) >= 1e5 else f"{value:g}"


def setting_row(key: str) -> html.Div:
    _, label, lo, hi, step, side, scale, help_text = NUMERIC_SPEC[key]
    p_lo, p_hi = sorted((to_pos(key, lo), to_pos(key, hi)))
    marks = {mark_key(round(to_pos(key, v), 6)): fmt(v) for v in nice_ticks(key)}
    return html.Div([
        html.Div([html.Img(src=app.get_asset_url(f"icons/{key}.png"), className="param-icon", title=help_text, alt=""),
                  html.Div([html.Span(label), html.Span(key, className="param-key")], className="param-name",
                           title=help_text),
                  dcc.Input(id={"type": "num", "key": key}, type="number", step="any", debounce=True,
                            style={"width": "80px"})],
                 className="setting-head"),
        # Limits rounded like the mark keys, or end ticks can fall a hair outside the range and vanish.
        html.Div([
            dcc.Slider(id={"type": "psl", "key": key}, min=mark_key(round(p_lo, 6)), max=mark_key(round(p_hi, 6)),
                       step=(step if scale == "lin" else POS_STEP),
                       marks=marks, updatemode="mouseup", value=mark_key(round(p_lo, 6))),
            html.Div(id={"type": "pop", "key": key}, className="pop-strip"),  # overlaid on the rail (CSS)
        ], className="slider-wrap"),
    ], className="setting")


def checklist(config: list) -> list:
    return [dcc.Checklist(id={"type": "chk", "key": key}, options=[{"label": f" {label}", "value": key}],
                          value=[], className="small") for label, key in config]


def step_card(number: str, title: str, children: list, hint: str = "") -> html.Div:
    return html.Div([
        html.Div([html.Span(number, className="step-num"), html.Span(title)], className="card-title"),
        html.Div(hint, className="hint") if hint else None,
        *children,
    ], className="card")


def field(text: str) -> html.Label:
    return html.Label(text, className="field-label")


# ── layout ────────────────────────────────────────────────────────────────────
app = Dash(__name__, title="Peak detection review", assets_folder=str(pathlib.Path(__file__).parent / "assets_review"))

sidebar = html.Div([
    html.H3("Peak detection review"),
    step_card("1", "Load data", [
        field("Dataset"), dcc.Dropdown(id="dataset", options=list_datasets()),
        field("Deployment"), dcc.Dropdown(id="deployment"),
        html.Button("Load deployment", id="load", className="wide", style={"marginTop": "8px"}),
        html.Div(id="load-status", className="small", style={"marginTop": "4px"}),
    ], "Saved detection settings for the deployment load with it."),
    step_card("2", "Choose window", [
        dcc.RadioItems(id="mode", options=[{"label": " heart rate", "value": "heart_rate"},
                                           {"label": " stroke rate", "value": "stroke_rate"}],
                       value="heart_rate", inline=True, className="small"),
        html.Div([html.Div([field("Signal"), dcc.Dropdown(id="signal")]),
                  html.Div([field("Channel"), dcc.Dropdown(id="channel")])], className="row"),
        field("Start (local time)"),
        dcc.Slider(id="win-start-slider", min=0, max=1, step=1, value=0, marks=None, updatemode="mouseup"),
        dcc.Input(id="win-start", type="text", debounce=True, placeholder="YYYY-MM-DD HH:MM:SS", style={"width": "100%"}),
        field("Length (min)"),
        dcc.Slider(id="win-min-slider", min=0.1, max=DURATION_SLIDER_MAX_MIN, step=0.1, value=2,
                   marks={m: str(m) for m in (1, 5, 10, 20, 30)}, updatemode="mouseup"),
        # step="any": with a numeric step, Dash sends None for typed values off the step grid.
        dcc.Input(id="win-min", type="number", value=2, min=0, step="any", debounce=True, style={"width": "100%"}),
        html.Div([html.Button("◀ Prev window", id="prev"), html.Button("Next window ▶", id="next")],
                 className="row", style={"marginTop": "6px"}),
    ], "Drag to get close, then type an exact time if needed."),
    step_card("3", "Run", [
        html.Button("Run detection", id="run", className="primary wide"),
        dcc.Checklist(id="auto", options=[{"label": " Auto-update when settings or window change", "value": "on"}],
                      value=["on"], className="small", style={"marginTop": "6px"}),
        dcc.Checklist(id="use-xqrs", options=[{"label": " Compare with standard QRS detector (XQRS)", "value": "on"}],
                      value=["on"], className="small"),
        dcc.Checklist(id="ecg-hp", options=[{"label": f" High-pass ECG ({ECG_DISPLAY_HIGHPASS_HZ:g} Hz, display only)",
                                             "value": "on"}],
                      value=[], className="small"),
        html.Details([
            html.Summary("Plot options"),
            field("Signals to plot"), dcc.Dropdown(id="plot-signals", multi=True),
            field("Events to plot"), dcc.Dropdown(id="plot-events", multi=True),
        ]),
    ]),
    step_card("4", "Tune sensitivity", [
        html.Div([html.Span("◀ stricter"), html.Span("more sensitive ▶")], className="ends ends-top"),
        html.Div(id="species-key", className="species-key"),
        html.Div("Detection", className="subhead"),
        *[setting_row(row[0]) for row in DETECTION_SPEC],
        html.Div("Cleanup (heart rate)", className="subhead"),
        *[setting_row(row[0]) for row in CLEANUP_SPEC],
        field("Conflict resolution"),
        dcc.Dropdown(id="conflict-mode", options=list(CONFLICT_MODES), clearable=False),
        *checklist(hr_cleanup_checkbox_config),
        html.Details([
            html.Summary("Advanced signal conditioning"),
            html.Div([*[setting_row(row[0]) for row in ADVANCED_SPEC],
                      *checklist(checkbox_config),
                      field("Detection inputs"),
                      dcc.Dropdown(id="derivatives", options=DERIVATIVE_OPTIONS, multi=True)],
                     style={"marginTop": "6px"}),
        ]),
    ], "Hover an icon or name for what a setting does. Dots on a slider: values other deployments of this type "
       "use, coloured by species (bigger = more deployments; hover for details)."),
    step_card("5", "Save", [
        html.Div([html.Button("Reload saved", id="reload"),
                  html.Button("Save settings", id="save", style={"fontWeight": "bold"})], className="row"),
        html.Div(id="save-status", className="small", style={"marginTop": "4px"}),
    ], "Writes this deployment's settings in parameter_log.json (data.pkl is not changed)."),
], className="sidebar")

main = html.Div([
    html.Div(id="run-status", className="status", children="Load a deployment, choose a window, then Run detection."),
    html.Div([
        html.Div([dcc.Graph(id="waterfall", config={"displayModeBar": False}, style={"height": "300px"},
                            figure=blank_figure("Run detection to see where beats were lost")),
                  html.Div(id="xqrs-summary", className="xqrs")],
                 className="chart-card", style={"flex": "3", "minWidth": 0}),
        html.Div(id="marker-key", className="key-panel"),
    ], className="summary-row"),
    html.Div(dcc.Graph(id="graph", style={"height": "70vh"}, config={"scrollZoom": False, "responsive": True},  # wheel/pinch/keys: assets_review/gestures.js
                       figure=blank_figure("Signals appear here after Run detection", PLOT_LIGHT)), className="chart-card plot-card"),
], className="main")

app.layout = html.Div([sidebar, main, dcc.Store(id="shift-held", data=False)], className="app")  # Shift: gestures.js


# ── callbacks: loading ────────────────────────────────────────────────────────
@app.callback(Output("deployment", "options"), Input("dataset", "value"))
def _deployments(dataset):
    return list_deployments(dataset) if dataset else []


@app.callback(
    Output("load-status", "children"), Output("signal", "options"), Output("signal", "value"),
    Output("win-start-slider", "max"), Output("win-start-slider", "marks"),
    Input("load", "n_clicks"), State("dataset", "value"), State("deployment", "value"), State("mode", "value"),
    prevent_initial_call=True,
)
def _load(_, dataset, deployment, mode):
    if not (dataset and deployment):
        raise PreventUpdate
    folder = os.path.join(DATA_DIR, dataset, deployment)
    with open(os.path.join(folder, "outputs", "data.pkl"), "rb") as f:
        STATE["data_pkl"] = pickle.load(f)
    STATE["param_manager"] = ParamManager(deployment_folder=folder, deployment_id=deployment)
    STATE["has_run"] = False
    STATE["view"], STATE["window"] = None, None
    signals = sorted(STATE["data_pkl"].signal_data)
    default = "ecg" if mode == "heart_rate" and "ecg" in signals else signals[0]
    dt = pd.to_datetime(STATE["data_pkl"].signal_data[default]["datetime"])
    tz = STATE["data_pkl"].deployment_info["Time Zone"]
    STATE["t_origin"] = dt.iloc[0].tz_convert(tz)
    STATE["span_sec"] = int((dt.iloc[-1] - dt.iloc[0]).total_seconds())
    return (f"Loaded {deployment} ✓", signals, default, STATE["span_sec"],
            slider_marks(STATE["t_origin"], STATE["span_sec"]))


def slider_marks(origin: pd.Timestamp, span_sec: int) -> dict:
    """At most ~8 HH:MM marks on round local-time boundaries."""
    spacing = next((s for s in MARK_SPACINGS_SEC if span_sec / s <= 8), MARK_SPACINGS_SEC[-1])
    marks = {}
    t = origin.ceil(f"{spacing}s")
    while (t - origin).total_seconds() <= span_sec:
        marks[int((t - origin).total_seconds())] = t.strftime("%H:%M")
        t += pd.Timedelta(seconds=spacing)
    return marks


@app.callback(Output("channel", "options"), Output("channel", "value"), Input("signal", "value"))
def _channels(signal):
    if not signal or STATE["data_pkl"] is None:
        return [], None
    cols = [c for c in STATE["data_pkl"].signal_data[signal].columns if c != "datetime"]
    return cols, (signal if signal in cols else cols[0])


@app.callback(
    Output("plot-signals", "options"), Output("plot-signals", "value"),
    Output("plot-events", "options"), Output("plot-events", "value"),
    Input("load-status", "children"), Input("mode", "value"), State("signal", "value"),
)
def _plot_selectors(_status, mode, signal):
    """Same defaults/saved choices as the Streamlit page (settings.peak_detect_default_*_<mode>)."""
    d, pm = STATE["data_pkl"], STATE["param_manager"]
    if d is None:
        raise PreventUpdate
    sig_options = sorted(set(d.signal_data) | set(DERIVED_SIGNALS[mode]))
    saved = pm.get_from_config(
        [f"peak_detect_default_signals_{mode}", f"peak_detect_default_events_{mode}"], section="settings"
    )
    signals = [x for x in (saved.get(f"peak_detect_default_signals_{mode}") or []) if x in sig_options]
    signals = signals or default_plot_signals(mode, signal or "ecg", sig_options)
    ev_options = sorted(set(d.event_data["key"].dropna().astype(str)) | set(RUN_EVENT_KEYS[mode]))
    events = [k for k in base_default_events if k in ev_options]
    events += [k for k in ev_options if "breath" in k.lower() or "dive" in k.lower()]
    events += [k for k in (saved.get(f"peak_detect_default_events_{mode}") or []) if k in ev_options]
    return sig_options, signals, ev_options, sorted(set(events))


@app.callback(
    Output({"type": "num", "key": ALL}, "value"), Output({"type": "chk", "key": ALL}, "value"),
    Output("derivatives", "value"), Output("conflict-mode", "value"),
    Input("load-status", "children"), Input("reload", "n_clicks"), Input("mode", "value"),
    State({"type": "num", "key": ALL}, "id"), State({"type": "chk", "key": ALL}, "id"),
)
def _fill_params(_status, _reload, mode, num_ids, chk_ids):
    if STATE["param_manager"] is None:
        raise PreventUpdate
    params = resolved_params(mode)
    nums = [params.get(i["key"]) for i in num_ids]
    chks = [[i["key"]] if safe_bool(params.get(i["key"]), default=False) else [] for i in chk_ids]
    mode_label = "regularity" if params.get("HR_CONFLICT_RESOLUTION") == "regularity" else "legacy"
    return nums, chks, params["DETECTION_DERIVATIVE_CHANNELS"], mode_label


@app.callback(
    Output({"type": "num", "key": MATCH}, "value", allow_duplicate=True),
    Output({"type": "psl", "key": MATCH}, "value"),
    Input({"type": "psl", "key": MATCH}, "value"), Input({"type": "num", "key": MATCH}, "value"),
    State({"type": "psl", "key": MATCH}, "id"), State("shift-held", "data"),
    prevent_initial_call=True,
)
def _sync_setting(pos, value, slider_id, shift_held):
    """Each setting's slider and number box move together; the number box holds the real value.
    Releasing a slider with Shift held snaps to a round 1-2-3-5 value (and moves the handle there)."""
    key = slider_id["key"]
    if ctx.triggered_id["type"] == "psl":
        if shift_held:
            snapped = from_pos(key, pos, snap=True)
            _, _, lo, hi, *_ = NUMERIC_SPEC[key]
            p_lo, p_hi = sorted((to_pos(key, lo), to_pos(key, hi)))
            return snapped, min(max(to_pos(key, snapped), p_lo), p_hi)
        return from_pos(key, pos), no_update
    if value is None:
        raise PreventUpdate
    _, _, lo, hi, *_ = NUMERIC_SPEC[key]
    p_lo, p_hi = sorted((to_pos(key, lo), to_pos(key, hi)))
    return no_update, min(max(to_pos(key, float(value)), p_lo), p_hi)


# ── callbacks: window ─────────────────────────────────────────────────────────
@app.callback(
    Output("win-start", "value"), Output("win-start-slider", "value"),
    Input("load-status", "children"), Input("win-start-slider", "value"), Input("win-start", "value"),
    Input("prev", "n_clicks"), Input("next", "n_clicks"),
    State("win-min", "value"),
)
def _sync_start(_status, slider_sec, start_text, _p, _n, minutes):
    """Slider (seconds from deployment start), typed time and Prev/Next all move one window start."""
    origin, span = STATE["t_origin"], STATE["span_sec"]
    if origin is None:
        raise PreventUpdate
    trig = ctx.triggered_id
    if trig == "load-status":
        sec = span / 2
    elif trig == "win-start-slider":
        sec = slider_sec
    else:
        try:
            typed = pd.Timestamp(start_text)
        except (TypeError, ValueError):
            raise PreventUpdate  # keep the bad text so it can be corrected; Run reports it
        typed = typed.tz_localize(origin.tz) if typed.tzinfo is None else typed.tz_convert(origin.tz)
        sec = (typed - origin).total_seconds()
        if trig in ("prev", "next") and minutes:
            sec += float(minutes) * 60 * (-1 if trig == "prev" else 1)
    latest = max(span - float(minutes or 0) * 60, 0)  # keep the whole window inside the data
    sec = int(round(min(max(sec, 0), latest)))
    return (origin + pd.Timedelta(seconds=sec)).strftime(TIME_FMT), sec


@app.callback(
    Output("win-min", "value"), Output("win-min-slider", "value"),
    Input("win-min-slider", "value"), Input("win-min", "value"),
    prevent_initial_call=True,
)
def _sync_duration(slider_min, typed_min):
    """Typed duration wins (it may exceed the slider range); the slider follows, clamped."""
    if ctx.triggered_id == "win-min-slider":
        return slider_min, no_update
    if typed_min is None or typed_min <= 0:
        raise PreventUpdate
    return no_update, min(max(float(typed_min), 0.1), DURATION_SLIDER_MAX_MIN)


# ── callbacks: run ────────────────────────────────────────────────────────────
def collect_params(mode, num_ids, num_vals, chk_ids, chk_vals, derivatives, conflict_mode) -> dict:
    """UI values layered over the resolved saved params, mirroring the Streamlit page."""
    params = resolved_params(mode)
    for i, v in zip(num_ids, num_vals):
        if v is not None:
            params[i["key"]] = v
    for i, v in zip(chk_ids, chk_vals):
        params[i["key"]] = bool(v)
    params["FILTER_ORDER"] = int(params["FILTER_ORDER"])
    params["SPIKE_THRESHOLD"] = int(params["SPIKE_THRESHOLD"])
    params["DETECTION_DERIVATIVE_CHANNELS"] = derivatives or ["normalized"]
    params["HR_CONFLICT_RESOLUTION"] = CONFLICT_MODES[conflict_mode or "legacy"]
    params["HR_CONFLICT_RR_FACTOR"] = params["ANTI_DOUBLE_GAP_FACTOR"]  # legacy key kept in sync
    return params


def waterfall_figure(rows: list[dict], reference: int | None) -> go.Figure:
    """Horizontal bars, top to bottom in pipeline order; the biggest loss is called out."""
    plot_rows = rows + ([{"label": "XQRS reference beats", "param": "", "kind": "reference", "count": reference}]
                        if reference is not None else [])
    losses = [r for r in rows if r["kind"] == "loss"]
    biggest = max(losses, key=lambda r: r["count"]) if losses and max(r["count"] for r in losses) > 0 else None
    sign = {"loss": "−", "gain": "+", "total": "", "reference": ""}
    # Bold the criteria that decide the count: any loss/gain carrying >= 20% of all changes (and the largest).
    changes = [r for r in rows if r["kind"] in ("loss", "gain") and r["count"] > 0]
    total_change = sum(r["count"] for r in changes)
    decisive = {id(r) for r in changes if r["count"] >= 0.2 * total_change} | ({id(biggest)} if biggest else set())
    labels = []
    for r in plot_rows:
        text_label = f"{r['label']}" + (f"  ({r['param']})" if r["param"] else "")
        labels.append(f"<b>{text_label}</b>" if id(r) in decisive else text_label)
    text = [f"{sign[r['kind']]}{r['count']}" + ("  ← largest loss" if r is biggest else "") for r in plot_rows]
    fig = go.Figure(go.Bar(
        y=labels, x=[r["count"] for r in plot_rows], orientation="h", text=text, textposition="outside",
        marker={"color": [COLORS[r["kind"]] for r in plot_rows]}, cliponaxis=False,
        textfont={"color": FIG_THEME["text"]},
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title={"text": "Where beats were lost (top → bottom = order applied)", "font": {"size": 13}, "x": 0},
        margin={"l": 10, "r": 110, "t": 34, "b": 10}, height=300, showlegend=False,
        paper_bgcolor=FIG_THEME["paper"], plot_bgcolor=FIG_THEME["paper"], font={"color": FIG_THEME["text"]},
        yaxis={"autorange": "reversed", "automargin": True, "tickfont": {"size": 11, "color": FIG_THEME["text"]}},
        xaxis={"showgrid": True, "gridcolor": FIG_THEME["grid"], "zeroline": False, "tickfont": {"color": FIG_THEME["muted"]}},
        bargap=0.3,
    )
    return fig


@app.callback(
    Output("graph", "figure"), Output("run-status", "children"), Output("graph", "style"),
    Output("waterfall", "figure"), Output("xqrs-summary", "children"),
    Input("run", "n_clicks"),
    Input({"type": "num", "key": ALL}, "value"), Input({"type": "chk", "key": ALL}, "value"),
    Input("derivatives", "value"), Input("conflict-mode", "value"),
    Input("win-start", "value"), Input("win-min", "value"), Input("ecg-hp", "value"),
    State("auto", "value"), State("use-xqrs", "value"),
    State("mode", "value"), State("signal", "value"), State("channel", "value"),
    State({"type": "num", "key": ALL}, "id"), State({"type": "chk", "key": ALL}, "id"),
    State("plot-signals", "value"), State("plot-events", "value"),
    prevent_initial_call=True,
)
def _run(_, num_vals, chk_vals, derivatives, conflict_mode, start, minutes, ecg_hp, auto, use_xqrs,
         mode, signal, channel, num_ids, chk_ids, plot_signals, plot_events):
    # Explicit Run always runs; the display filter toggle redraws after a first run; anything else
    # only re-runs after a first run with Auto-update on.
    trig = ctx.triggered_id
    if trig != "run" and not (STATE["has_run"] and (auto or trig == "ecg-hp")):
        raise PreventUpdate
    d = STATE["data_pkl"]
    if d is None or not (signal and channel and start):
        raise PreventUpdate
    skip = (no_update, no_update, no_update)
    params = collect_params(mode, num_ids, num_vals, chk_ids, chk_vals, derivatives, conflict_mode)

    df = d.signal_data[signal]
    tz = d.deployment_info["Time Zone"]
    if minutes is None or float(minutes) <= 0:
        return no_update, "Window length must be a number of minutes > 0.", *skip
    try:
        t0 = pd.Timestamp(start).tz_localize(tz)
    except (TypeError, ValueError):
        return no_update, f"Window start {start!r} is not a time (use YYYY-MM-DD HH:MM:SS).", *skip
    t1 = t0 + pd.Timedelta(minutes=float(minutes))
    sub = df[(df["datetime"] >= t0) & (df["datetime"] < t1)].reset_index(drop=True)
    if len(sub) < 10:
        return no_update, f"No {signal} data in {t0} – {t1}.", *skip
    fs = float(d.signal_info.get(signal, {}).get("sampling_frequency") or calculate_sampling_frequency(sub["datetime"].head()))
    err = validate_filter_params(params, fs)
    if err:
        return no_update, f"Parameter error: {err}", *skip

    results = peak_detect(
        signal=sub[channel], sampling_rate=fs, datetime_series=sub["datetime"],
        broad_lowcut=params["BROAD_LOW_CUTOFF"], broad_highcut=params["BROAD_HIGH_CUTOFF"],
        narrow_lowcut=params["NARROW_LOW_CUTOFF"], narrow_highcut=params["NARROW_HIGH_CUTOFF"],
        filter_order=params["FILTER_ORDER"], spike_threshold=params["SPIKE_THRESHOLD"],
        smooth_sec_multiplier=params["SMOOTH_SEC_MULTIPLIER"], window_size_multiplier=params["WINDOW_SIZE_MULTIPLIER"],
        normalization_noise=params["NORMALIZATION_NOISE"], peak_height=params["PEAK_HEIGHT"],
        peak_distance_sec=params["PEAK_DISTANCE_SEC"], search_radius_sec=params["SEARCH_RADIUS_SEC"],
        min_peak_height=params["MIN_PEAK_HEIGHT"], max_peak_height=params["MAX_PEAK_HEIGHT"],
        enable_bandpass=params["enable_bandpass"], enable_spike_removal=params["enable_spike_removal"],
        enable_absolute=params["enable_absolute"], enable_smoothing=params["enable_smoothing"],
        enable_normalization=params["enable_normalization"], enable_refinement=params["enable_refinement"],
        detection_sources=params["DETECTION_DERIVATIVE_CHANNELS"],
    )
    pre_peak_df = results["peak_df"].copy()
    # Work on a shallow copy: process_rate/cleanup add this window's rate signal, intermediates
    # and beat events exactly as the Streamlit page does, without touching the loaded data.pkl.
    plot_pkl = copy.copy(d)
    plot_pkl.signal_data = dict(d.signal_data)
    plot_pkl.signal_info = copy.deepcopy(d.signal_info)
    plot_pkl.event_data = d.event_data.copy()
    process_rate(plot_pkl, results, sub, signal, params, fs, mode)
    post_peak_df, diag = None, None
    if mode == "heart_rate":
        results, _nan_segments, diag = review_heartbeat_cleanup(results, sub, params, fs, signal)
        post_peak_df = results["peak_df"]
        plot_pkl.signal_data["heart_rate_fixed"] = results["heart_rate_fixed_df"]
        # Gap-free (interpolated) trace first so the NaN-gapped trace draws on top of it.
        plot_pkl.signal_info["heart_rate_fixed"] = {
            "channels": ["heart_rate_fixed", "heart_rate_nan"],
            "metadata": {
                "heart_rate_fixed": {"original_name": "Heart rate (cleaned, gaps interpolated)", "unit": "bpm", "parent_signal": signal},
                "heart_rate_nan": {"original_name": "Heart rate (cleaned, gaps)", "unit": "bpm", "parent_signal": signal},
            },
        }
        upsert_heartbeat_cleanup_events(plot_pkl, results, sub)

    # Summary: beat counts per criterion, and an independent QRS detector for scale.
    rows = beat_waterfall(results, pre_peak_df, post_peak_df, diag)
    xqrs_n, xqrs_text = None, ""
    if mode == "heart_rate" and use_xqrs:
        ref = xqrs_reference(sub[channel].to_numpy(), fs, params["MIN_HR_BPM"], params["MAX_HR_BPM"])
        final = np.sort(post_peak_df.loc[post_peak_df["key"].isin(ACTIVE_BEAT_KEYS), "refined_index"].astype(int).to_numpy())
        matched = match_beats(ref, final, int(round(XQRS_TOLERANCE_SEC * fs)))
        xqrs_n = len(ref)
        xqrs_text = (f"XQRS found {len(ref)} beats; {matched} match the final beats within ±{XQRS_TOLERANCE_SEC * 1000:.0f} ms · "
                     f"missed here (XQRS only): {len(ref) - matched} · extra here (not in XQRS): {len(final) - matched}. "
                     "XQRS is a reference, not ground truth; it also struggles with motion artefact.")

    signals = [x for x in (plot_signals or []) if x in plot_pkl.signal_data] or [signal]
    if ecg_hp and "ecg" in signals:
        plot_pkl.signal_data["ecg"] = highpassed_window(d, "ecg", t0, t1)
    # The plot shows each signal's own wall-clock time, so a signal stored in another timezone
    # (e.g. Garmin GPX in UTC) lands hours away from the ECG. Express it in deployment time.
    for sig in signals:
        sig_df = plot_pkl.signal_data[sig]
        if str(sig_df["datetime"].dt.tz) != tz:
            plot_pkl.signal_data[sig] = sig_df.assign(datetime=sig_df["datetime"].dt.tz_convert(tz))
    plot_channels = {}
    for sig in signals:
        cols = [c for c in plot_pkl.signal_data[sig].columns if c != "datetime"]
        listed = [c for c in plot_pkl.signal_info.get(sig, {}).get("channels", cols) if c in cols]
        plot_channels[sig] = listed or cols
    pm = STATE["param_manager"]
    target_map = dict(pm.get_from_config([f"peak_detect_event_channel_map_{mode}"], section="settings").get(
        f"peak_detect_event_channel_map_{mode}") or {})
    # Beat markers go on every plotted signal (first channel of each), whatever placement is saved.
    every_row = [f"{sig}.{plot_channels[sig][0]}" for sig in signals if plot_channels.get(sig)]
    for beat_key in BEAT_MARKER_KEYS[mode]:
        target_map[beat_key] = every_row
    ev_present = set(plot_pkl.event_data["key"].dropna().astype(str))
    notes, states = build_event_overlays(
        plot_pkl.event_data, [k for k in (plot_events or []) if k in ev_present], signals, plot_channels, target_map
    )
    # State events: plain background shading. ECG QC spans every plotted row, not only the ECG.
    for state_key in list(states):
        cfgs = states[state_key] if isinstance(states[state_key], list) else [states[state_key]]
        if state_key in QC_SHADING:
            cfgs = [{**cfgs[0], "signal": sig, "color": QC_SHADING[state_key]} for sig in signals]
        opacity = 1.0 if state_key in QC_SHADING else OTHER_STATE_OPACITY  # QC alpha is in its colour
        states[state_key] = [{**cfg, **STATE_BACKGROUND, "shade_opacity": opacity} for cfg in cfgs]
    STATE["fig"] = plot_tag_data_interactive(
        data_pkl=plot_pkl, signals=signals, channels=plot_channels, time_range=(t0, t1),
        note_annotations=notes or None, state_annotations=states or None,
        color_mapping_path=COLOR_MAPPING_PATH,
        target_sampling_rate=fs,  # no pre-decimation; plotly-resampler aggregates per zoom level
        zoom_start_time=t0, zoom_end_time=t1,
        zoom_range_selector_channel="depth" if "depth" in signals else signals[0],
        plot_event_values=[],
        preserve_signal_order=True,  # rows in the chosen order, not the plotter's built-in one
    )
    height = 150 * len(signals) + 350  # rows + title, range selector and legend
    STATE["fig"].update_layout(uirevision="keep", height=height, dragmode="zoom")
    apply_plot_theme(STATE["fig"])
    place_beat_markers(STATE["fig"])
    # Keep the zoomed-in place when only settings changed; a new window starts from the full view.
    if STATE["window"] != (t0, t1):
        STATE["view"] = None
    STATE["window"] = (t0, t1)
    restore_view(STATE["fig"], t0, t1, tz)
    STATE["has_run"] = True
    final_n = rows[-1]["count"]
    minutes_f = float(minutes)
    status = (f"{signal}.{channel} · {t0:%H:%M:%S}–{t1:%H:%M:%S} · {fs:g} Hz · {final_n} beats "
              f"(≈{final_n / minutes_f:.0f} per min) · conflict resolution: {params['HR_CONFLICT_RESOLUTION'] or 'legacy'}")
    return STATE["fig"], status, {"height": f"{height}px"}, waterfall_figure(rows, xqrs_n), xqrs_text


@app.callback(Output("graph", "figure", allow_duplicate=True), Input("graph", "relayoutData"), prevent_initial_call=True)
def _resample(relayout):
    if STATE["fig"] is None or relayout is None:
        raise PreventUpdate
    view = view_from_relayout(relayout)
    if view == "reset":
        STATE["view"] = None
    elif view is not None:
        STATE["view"] = view
    return STATE["fig"].construct_update_data_patch(relayout)


def view_from_relayout(relayout: dict):
    """x-range [lo, hi] from a relayout event, "reset" for autorange, None if it has no x change."""
    for key, value in relayout.items():
        if key.startswith("xaxis") and key.endswith(".autorange") and value:
            return "reset"
    for key, value in relayout.items():
        if key.startswith("xaxis") and key.endswith(".range") and isinstance(value, list) and len(value) == 2:
            return [str(value[0]), str(value[1])]
        if key.startswith("xaxis") and key.endswith(".range[0]"):
            hi = relayout.get(key[:-3] + "[1]")
            if hi is not None:
                return [str(value), str(hi)]
    return None


def restore_view(fig, t0: pd.Timestamp, t1: pd.Timestamp, tz: str) -> bool:
    """Re-apply the remembered zoom to a freshly built figure, with resampled data for that range.

    Kept only when it overlaps the run window (moving the window starts from the full view)."""
    view = STATE["view"]
    if view is None:
        return False
    lo = pd.Timestamp(view[0]).tz_localize(tz) if pd.Timestamp(view[0]).tzinfo is None else pd.Timestamp(view[0])
    hi = pd.Timestamp(view[1]).tz_localize(tz) if pd.Timestamp(view[1]).tzinfo is None else pd.Timestamp(view[1])
    lo, hi = max(lo, t0), min(hi, t1)
    if hi <= lo:
        STATE["view"] = None
        return False
    lo_s, hi_s = lo.tz_localize(None).isoformat(sep=" "), hi.tz_localize(None).isoformat(sep=" ")
    axes = [k for k in fig.layout.to_plotly_json() if k.startswith("xaxis")]
    relayout = {}
    for name in axes:
        relayout[f"{name}.range[0]"] = lo_s
        relayout[f"{name}.range[1]"] = hi_s
    updates = fig._construct_update_data(relayout)  # same aggregation the zoom callback sends
    for trace_update in (updates or [])[1:]:
        fig.data[trace_update.pop("index")].update(trace_update)
    for name in axes:
        fig.layout[name].range = [lo_s, hi_s]
        fig.layout[name].autorange = False
    return True


@app.callback(Output("marker-key", "children"), Input("mode", "value"))
def _marker_key(mode):
    """Stand-alone key: what each marker / shading means (same styles the plot uses)."""
    items = []
    for e in marker_key_entries(mode):
        if e["key"] in QC_SHADING:  # show the stronger QC shading this app actually draws
            e = {**e, "color": QC_SHADING[e["key"]]}
        swatch = (html.Span(e["glyph"], style={"color": e["color"], "fontSize": "15px", "width": "18px", "display": "inline-block"})
                  if e["glyph"] else
                  # Shading colours are translucent: show them over the plot background they are drawn on.
                  html.Span(style={"background": f"linear-gradient({e['color']}, {e['color']}), {PLOT_LIGHT['plot']}",
                                   "border": "1px solid #bbb", "width": "14px", "height": "10px",
                                   "display": "inline-block", "marginRight": "4px"}))
        items.append(html.Div([swatch, html.B(e["label"]), html.Span(f" — {e['meaning']}", className="meaning")],
                              style={"margin": "1px 0"}))
    return [html.Div("Marker key", style={"fontWeight": "bold", "marginBottom": "2px"}), *items]


SPECIES_COLORS = ["#ffb38a", "#f6c14b", "#9be29b", "#7fd3ff", "#c9a7ff", "#ff9ec7", "#7fe0c8", "#ff8a80", "#e6e6a0", "#b0c4de"]


def species_palette(usage: dict) -> dict[str, str]:
    """Species -> accent colour, most-used species first so colours are stable across sliders."""
    counts: dict[str, int] = {}
    for rows in usage.values():
        for _, sp, _ in rows:
            counts[sp] = counts.get(sp, 0) + 1
    ranked = sorted(counts, key=lambda sp: (-counts[sp], sp))
    return {sp: SPECIES_COLORS[i % len(SPECIES_COLORS)] for i, sp in enumerate(ranked)}


def popularity_dots(key: str, usage: list[tuple[float, str, str]], current_dep: str, palette: dict) -> list:
    """Coloured dots on the slider rail for values other deployments use; size ~ count, hover = details."""
    _, _, lo, hi, *_ = NUMERIC_SPEC[key]
    p_lo, p_hi = sorted((to_pos(key, lo), to_pos(key, hi)))
    groups: dict[tuple[int, str], list[float]] = {}
    for value, species, dep in usage:
        if dep == current_dep:
            continue
        pct = (min(max(to_pos(key, value), p_lo), p_hi) - p_lo) / (p_hi - p_lo) * 100
        groups.setdefault((int(round(pct / 2.5)), species), []).append(value)  # 40 bins along the rail
    dots, per_bin = [], {}
    for (b, species), values in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        nth = per_bin.get(b, 0)
        per_bin[b] = nth + 1
        size = 6 + 2.4 * math.sqrt(len(values))
        shown = sorted({fmt(v) for v in values})
        dots.append(html.Span(
            className="pop-dot", title=f"{species}: {len(values)} deployment(s) · value {', '.join(shown)}",
            style={"left": f"calc({b * 2.5}% + {nth * 5}px)", "width": f"{size}px", "height": f"{size}px",
                   "background": palette.get(species, "#b0c4de")},
        ))
    return dots


@app.callback(
    Output({"type": "pop", "key": ALL}, "children"), Output("species-key", "children"),
    Input("load-status", "children"), Input("mode", "value"),
    State({"type": "pop", "key": ALL}, "id"), State("deployment", "value"),
)
def _popularity(_status, mode, pop_ids, deployment):
    """Usage of each setting across all datasets' parameter_log.json, same mode (HR or stroke)."""
    usage = collect_setting_usage(DATA_DIR, section_for(mode))
    palette = species_palette(usage)
    key = [html.Span([html.Span(className="swatch", style={"background": c}), sp], className="species-chip")
           for sp, c in palette.items()]
    return [popularity_dots(i["key"], usage.get(i["key"], []), deployment, palette) for i in pop_ids], key


# ── callbacks: save ───────────────────────────────────────────────────────────
@app.callback(
    Output("save-status", "children"),
    Input("save", "n_clicks"),
    State("mode", "value"), State("signal", "value"), State("channel", "value"),
    State({"type": "num", "key": ALL}, "id"), State({"type": "num", "key": ALL}, "value"),
    State({"type": "chk", "key": ALL}, "id"), State({"type": "chk", "key": ALL}, "value"),
    State("derivatives", "value"), State("conflict-mode", "value"),
    prevent_initial_call=True,
)
def _save(_, mode, signal, channel, num_ids, num_vals, chk_ids, chk_vals, derivatives, conflict_mode):
    pm = STATE["param_manager"]
    if pm is None:
        raise PreventUpdate
    params = collect_params(mode, num_ids, num_vals, chk_ids, chk_vals, derivatives, conflict_mode)
    if mode == "stroke_rate":
        hr_only = {key for _, key, *_ in hr_cleanup_config} | {key for _, key in hr_cleanup_checkbox_config}
        params = {k: v for k, v in params.items() if k not in hr_only | {"HR_CONFLICT_RESOLUTION", "HR_CONFLICT_RR_FACTOR"}}
        params["STROKE_PARENT_SIGNAL"] = signal
        params["STROKE_CHANNEL"] = channel
    else:
        params = {k: v for k, v in params.items() if k not in ("STROKE_PARENT_SIGNAL", "STROKE_CHANNEL")}
    pm.add_to_config(entries=params, section=section_for(mode))
    return f"Saved {len(params)} settings to {pm.deployment_id} → {section_for(mode)} ✓"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8502)
    args = ap.parse_args()
    app.run(debug=False, port=args.port)
