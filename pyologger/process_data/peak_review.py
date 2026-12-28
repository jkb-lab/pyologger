"""Shared pieces of the peak-detection review UIs (Streamlit page 6 and the Dash peak_detect_app).

Both apps load/save the same parameter keys with the same defaults and run the pipeline's
own cleanup (hr_cleanup.cleanup_heartbeat_peaks), so what they show matches step 05.
"""
import numpy as np
import pandas as pd

from pyologger.process_data.hr_cleanup import (
    cleanup_heartbeat_peaks, detector_spike_mask, qc_state_rows, reject_run_spans, slow_rr_spans,
)


DETECTION_PARAM_KEYS = [
    "BROAD_LOW_CUTOFF", "BROAD_HIGH_CUTOFF", "NARROW_LOW_CUTOFF", "NARROW_HIGH_CUTOFF",
    "FILTER_ORDER", "SPIKE_THRESHOLD", "SMOOTH_SEC_MULTIPLIER", "WINDOW_SIZE_MULTIPLIER",
    "NORMALIZATION_NOISE", "PEAK_HEIGHT", "PEAK_DISTANCE_SEC", "SEARCH_RADIUS_SEC",
    "MIN_PEAK_HEIGHT", "MAX_PEAK_HEIGHT", "enable_bandpass", "enable_spike_removal",
    "enable_absolute", "enable_smoothing", "enable_normalization", "enable_refinement",
    "HR_JUMP_FRAC", "MIN_RR_SEC", "MAX_HR_BPM", "MIN_HR_BPM",
    "ANTI_DOUBLE_GAP_FACTOR",
    "ANTI_DOUBLE_ROLLING_WINDOW_SEC",
    "PICK_LAST_IN_CONFLICT_PAIR",
    "HR_CONFLICT_RESOLUTION",
    "HR_CONFLICT_RR_FACTOR",
    "DETECTION_DERIVATIVE_CHANNELS",
    "STROKE_PARENT_SIGNAL", "STROKE_CHANNEL",
]


slider_config = [
    ("Broad Low Cutoff (Hz)", "BROAD_LOW_CUTOFF", 0.01, 500.0, float, 0.01),
    ("Broad High Cutoff (Hz)", "BROAD_HIGH_CUTOFF", 0.01, 500.0, float, 0.01),
    ("Narrow Low Cutoff (Hz)", "NARROW_LOW_CUTOFF", 0.01, 500.0, float, 0.01),
    ("Narrow High Cutoff (Hz)", "NARROW_HIGH_CUTOFF", 0.01, 500.0, float, 0.01),
    ("Filter Order", "FILTER_ORDER", 1, 10, int, 1),
    ("Spike Threshold", "SPIKE_THRESHOLD", 100, 1000, int, 10),
    ("Smoothing Window (s)", "SMOOTH_SEC_MULTIPLIER", 0.01, 15.0, float, 0.05),
    ("Normalization Window Size (s)", "WINDOW_SIZE_MULTIPLIER", 0.1, 40.0, float, 0.1),
    ("Normalization Std Floor (fraction)", "NORMALIZATION_NOISE", 0.0, 0.5, float, 0.01),
    ("Normalized Peak Height", "PEAK_HEIGHT", -2.0, 2.0, float, 0.1),
    ("Peak Distance (s)", "PEAK_DISTANCE_SEC", 0.01, 5.0, float, 0.05),
    ("Search Radius (s)", "SEARCH_RADIUS_SEC", 0.1, 2.0, float, 0.05),
    ("Minimum Peak Height", "MIN_PEAK_HEIGHT", -10.0, 100.0, float, 1.0),
    ("Maximum Peak Height", "MAX_PEAK_HEIGHT", 1.0, 1000000.0, float, 10.0),
]

checkbox_config = [
    ("Enable Bandpass Filtering", "enable_bandpass"),
    ("Enable Spike Removal", "enable_spike_removal"),
    ("Enable Absolute Transformation", "enable_absolute"),
    ("Enable Smoothing", "enable_smoothing"),
    ("Enable Normalization", "enable_normalization"),
    ("Enable Refinement", "enable_refinement"),
]

hr_cleanup_config = [
    ("HR Jump Fraction", "HR_JUMP_FRAC", 0.0, 5.0, float, 0.05),
    ("Minimum RR (s)", "MIN_RR_SEC", 0.01, 5.0, float, 0.01),
    ("Maximum HR (bpm)", "MAX_HR_BPM", 1.0, 500.0, float, 1.0),
    ("Minimum HR (bpm)", "MIN_HR_BPM", 0.0, 500.0, float, 0.1),
    ("Anti-Double Gap Factor (relative)", "ANTI_DOUBLE_GAP_FACTOR", 0.1, 2.0, float, 0.01),
    ("Anti-Double Rolling Window (s)", "ANTI_DOUBLE_ROLLING_WINDOW_SEC", 2.0, 120.0, float, 0.5),
]

hr_cleanup_checkbox_config = [
    ("Pick Later Peak In Conflict Pair", "PICK_LAST_IN_CONFLICT_PAIR"),
]


def safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_bool(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off"}:
        return False
    return bool(default)


def get_pipeline_default_params(mode):
    """Defaults aligned with workflow pipelines when config values are missing."""
    if mode == "stroke_rate":
        # Mirrors defaults in workflows/04_stroke_detect.py
        return {
            "BROAD_LOW_CUTOFF": 0.05,
            "BROAD_HIGH_CUTOFF": 10.0,
            "NARROW_LOW_CUTOFF": 0.1,
            "NARROW_HIGH_CUTOFF": 2.0,
            "FILTER_ORDER": 2,
            "SPIKE_THRESHOLD": 400,
            "SMOOTH_SEC_MULTIPLIER": 0.41,
            "WINDOW_SIZE_MULTIPLIER": 15.5,
            "NORMALIZATION_NOISE": 0.02,
            "PEAK_HEIGHT": -0.9,
            "PEAK_DISTANCE_SEC": 0.5,
            "SEARCH_RADIUS_SEC": 0.3,
            "MIN_PEAK_HEIGHT": 150.0,
            "MAX_PEAK_HEIGHT": 1000000.0,
            "enable_bandpass": True,
            "enable_spike_removal": False,
            "enable_absolute": False,
            "enable_smoothing": True,
            "enable_normalization": True,
            "enable_refinement": True,
        }
    # Mirrors defaults in workflows/05_heartbeat_detect.py
    return {
        "BROAD_LOW_CUTOFF": 1.0,
        "BROAD_HIGH_CUTOFF": 35.0,
        "NARROW_LOW_CUTOFF": 5.0,
        "NARROW_HIGH_CUTOFF": 20.0,
        "FILTER_ORDER": 2,
        "SPIKE_THRESHOLD": 400,
        "SMOOTH_SEC_MULTIPLIER": 0.36,
        "WINDOW_SIZE_MULTIPLIER": 6.35,
        "NORMALIZATION_NOISE": 0.02,
        "PEAK_HEIGHT": -0.4,
        "PEAK_DISTANCE_SEC": 0.16,
        "SEARCH_RADIUS_SEC": 0.2,
        "MIN_PEAK_HEIGHT": 70.0,
        "MAX_PEAK_HEIGHT": 12000.0,
        "enable_bandpass": True,
        "enable_spike_removal": True,
        "enable_absolute": True,
        "enable_smoothing": True,
        "enable_normalization": True,
        "enable_refinement": True,
        "HR_JUMP_FRAC": 0.8,
        "MIN_RR_SEC": 0.25,
        "MAX_HR_BPM": 240.0,
        "MIN_HR_BPM": 0.1,
        "ANTI_DOUBLE_GAP_FACTOR": 0.75,
        "ANTI_DOUBLE_ROLLING_WINDOW_SEC": 10.0,
        "PICK_LAST_IN_CONFLICT_PAIR": True,
        "HR_CONFLICT_RR_FACTOR": 0.75,
    }


def validate_filter_params(params_dict, fs):
    if not params_dict.get("enable_bandpass", True):
        return None
    if fs is None or fs <= 0:
        return "Sampling rate must be positive for bandpass filtering."
    nyquist = 0.5 * fs
    cutoffs = [
        ("BROAD_LOW_CUTOFF", params_dict["BROAD_LOW_CUTOFF"]),
        ("BROAD_HIGH_CUTOFF", params_dict["BROAD_HIGH_CUTOFF"]),
        ("NARROW_LOW_CUTOFF", params_dict["NARROW_LOW_CUTOFF"]),
        ("NARROW_HIGH_CUTOFF", params_dict["NARROW_HIGH_CUTOFF"]),
    ]
    for name, value in cutoffs:
        if value <= 0 or value >= nyquist:
            return (
                f"{name}={value:.4g} must satisfy 0 < cutoff < Nyquist ({nyquist:.4g} Hz). "
                "Adjust filter cutoffs or disable bandpass."
            )
    if params_dict["BROAD_LOW_CUTOFF"] >= params_dict["BROAD_HIGH_CUTOFF"]:
        return "BROAD_LOW_CUTOFF must be smaller than BROAD_HIGH_CUTOFF."
    if params_dict["NARROW_LOW_CUTOFF"] >= params_dict["NARROW_HIGH_CUTOFF"]:
        return "NARROW_LOW_CUTOFF must be smaller than NARROW_HIGH_CUTOFF."
    return None

def review_heartbeat_cleanup(results, signal_subset_df, params, sampling_rate, parent_signal):
    """
    Apply the pipeline's heartbeat cleanup (pyologger.process_data.hr_cleanup, the same
    function workflows/05_heartbeat_detect.py uses) and return diagnostics for rejection
    attribution.
    """
    diag = {
        "rejected_below_min_peak_height": 0,
        "rejected_above_max_peak_height": 0,
        "rejected_conflict_pair_score": 0,
        "rejected_up_jump_cleanup": 0,
        "rejected_rr_too_short": 0,
        "suggested_added": 0,
        "gap_slower_than_min_hr": 0,
        "final_accepted_or_suggested": 0,
        "final_rejected": 0,
    }

    if "peak_df" not in results or "smoothed" not in results:
        return results, [], diag

    fs = float(sampling_rate)
    peak_df_in = results["peak_df"].copy().sort_values("refined_index").reset_index(drop=True)

    min_peak = safe_float(params.get("MIN_PEAK_HEIGHT"))
    max_peak = safe_float(params.get("MAX_PEAK_HEIGHT"))
    if "height_original" in peak_df_in.columns:
        if min_peak is not None:
            diag["rejected_below_min_peak_height"] = int((peak_df_in["height_original"] < min_peak).sum())
        if max_peak is not None:
            diag["rejected_above_max_peak_height"] = int((peak_df_in["height_original"] > max_peak).sum())

    min_rr_sec = safe_float(params.get("MIN_RR_SEC")) or 0.25
    max_hr_bpm = safe_float(params.get("MAX_HR_BPM")) or 240.0
    min_hr_bpm = safe_float(params.get("MIN_HR_BPM")) or 0.1

    was_active = set(
        peak_df_in.loc[peak_df_in["key"] == "beat_auto_detect_accepted", "refined_index"].astype(int)
    )
    ecg = signal_subset_df[parent_signal].to_numpy() if params.get("SHAPE_CHECK_MIN_RR_SEC") is not None else None
    peak_df, nan_segments = cleanup_heartbeat_peaks(peak_df_in, results["smoothed"], signal_subset_df, params, fs,
                                                     spike_mask=detector_spike_mask(results), ecg=ecg)
    # ECG QC exactly as step 05: reject-run spans (before conflict keys are folded) blank HR too.
    reject_spans = reject_run_spans(peak_df, len(signal_subset_df))
    cleanup_nan_segments = list(nan_segments)
    nan_segments = cleanup_nan_segments + reject_spans

    conflict = peak_df["key"] == "beat_auto_detect_rejected_conflict"
    upjump = (peak_df["key"] == "beat_auto_detect_rejected") & peak_df["refined_index"].astype(int).isin(was_active)
    cleanup_rejected_indices = set(peak_df.loc[conflict | upjump, "refined_index"].astype(int))
    diag["rejected_conflict_pair_score"] = int(conflict.sum())
    diag["rejected_up_jump_cleanup"] = int(upjump.sum())
    diag["rejected_rr_too_short"] = len(nan_segments)
    diag["suggested_added"] = int((peak_df["key"] == "beat_auto_detect_suggested").sum())
    # The page's markers and counters use one rejected key; the pipeline's conflict key is folded in.
    peak_df.loc[conflict, "key"] = "beat_auto_detect_rejected"

    # Build heart_rate_fixed from accepted+suggested with explicit NaN gaps.
    peak_for_hr = peak_df[peak_df["key"].isin(["beat_auto_detect_accepted", "beat_auto_detect_suggested"])].sort_values("refined_index").reset_index(drop=True)
    n = len(signal_subset_df)
    hr_series = np.full(n, np.nan, dtype=float)
    auto_nan_spans = []
    if len(peak_for_hr) > 1:
        for i in range(len(peak_for_hr) - 1):
            s = int(peak_for_hr["refined_index"].iloc[i])
            e = int(peak_for_hr["refined_index"].iloc[i + 1])
            if e <= s:
                auto_nan_spans.append((s, e))
                continue
            rr = (e - s) / fs
            if rr < min_rr_sec:
                auto_nan_spans.append((s, e))
                continue
            hr_val = 60.0 / rr
            hr_series[s:e] = max(min(hr_val, max_hr_bpm), min_hr_bpm)

    # RR slower than MIN_HR_BPM is lost signal: NaN and QC_unusable, as in step 05.
    slow_spans = slow_rr_spans(peak_for_hr["refined_index"].to_numpy(), fs, params)
    diag["gap_slower_than_min_hr"] = len(slow_spans)
    reject_spans = list(reject_spans) + slow_spans
    nan_segments = nan_segments + slow_spans
    for s, e in nan_segments:
        hr_series[s:e] = np.nan

    heart_rate_fixed_vals = pd.Series(hr_series).interpolate(limit_direction="both").to_numpy()
    heart_rate_fixed_vals = np.clip(heart_rate_fixed_vals, min_hr_bpm, max_hr_bpm)
    # As step 05: heart_rate_fixed is NaN over QC_unusable spans (reject runs, slow gaps).
    for s, e in reject_spans:
        heart_rate_fixed_vals[s:e] = np.nan
    # As step 05: the NaN-gapped HR is a channel inside heart_rate_fixed.
    heart_rate_fixed = pd.DataFrame({
        "datetime": signal_subset_df["datetime"],
        "heart_rate_fixed": heart_rate_fixed_vals,
        "heart_rate_nan": hr_series,
    })

    results["peak_df"] = peak_df
    results["cleanup_nan_segments"] = nan_segments
    results["heart_rate_fixed_df"] = heart_rate_fixed
    results["cleanup_rejected_indices"] = sorted(cleanup_rejected_indices)
    qc_spans = list(reject_spans) + [sp for sp in cleanup_nan_segments if sp not in reject_spans] + auto_nan_spans
    results["qc_events"] = qc_state_rows(qc_spans, signal_subset_df["datetime"])

    diag["final_accepted_or_suggested"] = int((peak_df["key"].isin(["beat_auto_detect_accepted", "beat_auto_detect_suggested"])).sum())
    diag["final_rejected"] = int((peak_df["key"] == "beat_auto_detect_rejected").sum())

    return results, nan_segments, diag


event_style_defaults = {
    "beat_auto_detect_accepted": {"symbol": "triangle-up", "color": "green", "signal": "ecg"},
    "beat_auto_detect_rejected": {"symbol": "triangle-up", "color": "red", "signal": "ecg"},
    "heartbeat_manual_ok": {"symbol": "circle", "color": "blue", "signal": "ecg", "y_offset_frac": -0.05},
    "heartbeat_auto_detect_accepted": {"symbol": "triangle-up", "color": "#2fbf5b", "signal": "ecg"},
    "heartbeat_auto_detect_rejected": {"symbol": "triangle-up", "color": "red", "signal": "ecg"},
    "heartbeat_auto_detect_rejected_conflict": {"symbol": "triangle-up", "color": "orange", "signal": "ecg"},
    # Final status reads off the colour: green = detector beat kept; yellow (drawn on top of its green
    # marker) = detector beat the cleanup ultimately rejected; teal = beat added by the missed-beat
    # fill and ultimately kept (suggested beats that cleanup later rejects appear as yellow instead).
    "heartbeat_auto_detect_cleanup_rejected": {"symbol": "triangle-down", "color": "#FFD000", "signal": "ecg"},
    "heartbeat_auto_detect_suggested": {"symbol": "triangle-up", "color": "#19c3c3", "signal": "ecg"},
    "heartbeat_auto_detect_gap": {"symbol": "circle", "color": "gray", "signal": "heart_rate_fixed", "state_color": "rgba(140, 140, 140, 0.25)"},
    "QC_unusable_ecg": {"signal": "ecg", "state_color": "rgba(255, 138, 128, 0.26)"},
    "QC_usable_ecg":   {"signal": "ecg", "state_color": "rgba(170, 240, 170, 0.20)"},
    "strokebeat_auto_detect_accepted": {"symbol": "triangle-up", "color": "green", "signal": "sr_narrow_bandpass"},
    "strokebeat_auto_detect_rejected": {"symbol": "triangle-up", "color": "red", "signal": "sr_narrow_bandpass"},
    "dive": {"symbol": "triangle-down", "color": "blue", "signal": "depth", "state_color": "rgba(150, 150, 150, 0.3)"},
    "exhalation_breath": {"symbol": "triangle-up", "color": "orange", "signal": "depth"},
    "uw_exhalation": {"symbol": "triangle-down", "color": "cyan", "signal": "depth"},
}

base_default_events = [
    "beat_auto_detect_accepted",
    "beat_auto_detect_rejected",
    "heartbeat_manual_ok",
    "heartbeat_auto_detect_accepted",
    "heartbeat_auto_detect_rejected",
    "heartbeat_auto_detect_cleanup_rejected",
    "heartbeat_auto_detect_suggested",
    "heartbeat_auto_detect_gap",
    "QC_unusable_ecg",
    "QC_usable_ecg",
    "strokebeat_auto_detect_accepted",
    "strokebeat_auto_detect_rejected",
    "dive",
]

# Legend labels for the beat-review markers (event keys stay unchanged in event_data).
EVENT_DISPLAY_NAMES = {
    "heartbeat_auto_detect_accepted": "detected (accepted)",
    "heartbeat_auto_detect_rejected": "detected (rejected by detector)",
    "heartbeat_auto_detect_cleanup_rejected": "rejected by cleanup",
    "heartbeat_auto_detect_suggested": "added by cleanup (kept)",
    "heartbeat_auto_detect_gap": "HR gap",
    "QC_usable_ecg": "ECG usable",
    "QC_unusable_ecg": "ECG unusable",
    "strokebeat_auto_detect_accepted": "stroke (accepted)",
    "strokebeat_auto_detect_rejected": "stroke (rejected)",
}


# Stand-alone marker key for the review UIs: (event_key, meaning), in reading order per mode.
MARKER_KEY = {
    "heart_rate": [
        ("heartbeat_auto_detect_accepted", "Beat found by the detector. Kept unless a yellow marker sits on top of it."),
        ("heartbeat_auto_detect_cleanup_rejected", "Detector beat the cleanup ultimately removed (conflict pair or HR up-jump)."),
        ("heartbeat_auto_detect_suggested", "Beat added by the cleanup's missed-beat fill and ultimately kept."),
        ("heartbeat_auto_detect_rejected", "Candidate the detector itself rejected (e.g. peak height outside limits)."),
        ("heartbeat_auto_detect_gap", "Interval where HR is invalid and left blank (too-short RR after cleanup)."),
        ("QC_usable_ecg", "ECG judged usable."),
        ("QC_unusable_ecg", "ECG judged unusable: 2+ consecutive rejected beats; HR not trusted."),
    ],
    "stroke_rate": [
        ("strokebeat_auto_detect_accepted", "Stroke found by the detector and kept."),
        ("strokebeat_auto_detect_rejected", "Candidate the detector rejected."),
    ],
}

MARKER_GLYPHS = {"triangle-up": "▲", "triangle-down": "▼", "diamond": "◆", "circle": "●"}


def marker_key_entries(mode: str) -> list[dict]:
    """[{glyph, color, label, meaning}] for the stand-alone key; state events get a shaded swatch."""
    entries = []
    for key, meaning in MARKER_KEY[mode]:
        style = event_style_defaults.get(key, {})
        is_state = "symbol" not in style and "state_color" in style
        entries.append({
            "key": key,
            "glyph": None if is_state else MARKER_GLYPHS.get(style.get("symbol", "circle"), "●"),
            "color": style.get("state_color") if is_state else style.get("color", "gray"),
            "label": EVENT_DISPLAY_NAMES.get(key, key),
            "meaning": meaning,
        })
    return entries

def infer_event_signal(event_key, chosen_signals):
    key = str(event_key or "").lower()
    signal_pool = list(chosen_signals or [])
    keyword_map = [
        ("dive", ["depth", "pressure"]),
        ("stroke", ["stroke_rate", "sr_narrow_bandpass", "prh"]),
        ("heart", ["heart_rate_fixed", "heart_rate", "hr_narrow_bandpass", "ecg"]),
        ("beat", ["heart_rate_fixed", "hr_narrow_bandpass", "sr_narrow_bandpass", "ecg"]),
        ("breath", ["depth", "pressure", "heart_rate_fixed"]),
    ]
    for keyword, candidates in keyword_map:
        if keyword in key:
            for candidate in candidates:
                if candidate in signal_pool:
                    return candidate
    return signal_pool[0] if signal_pool else None

def resolve_marker_signals(event_key, chosen_signals):
    fallback = infer_event_signal(event_key, chosen_signals)
    return [fallback] if fallback else (list(chosen_signals) if chosen_signals else [])

def upsert_heartbeat_cleanup_events(data_pkl, results, signal_subset_df):
    if not hasattr(data_pkl, "event_data") or data_pkl.event_data is None:
        data_pkl.event_data = pd.DataFrame(columns=["datetime", "key", "short_description", "type", "duration", "value"])

    cleanup_keys = {
        "heartbeat_auto_detect_suggested",
        "heartbeat_auto_detect_gap",
        "heartbeat_auto_detect_cleanup_rejected",
    }
    if "key" in data_pkl.event_data.columns:
        data_pkl.event_data = data_pkl.event_data[~data_pkl.event_data["key"].isin(cleanup_keys)].copy()

    peak_df = results.get("peak_df", pd.DataFrame())
    suggested = peak_df[peak_df.get("key", pd.Series(dtype=str)) == "beat_auto_detect_suggested"].copy()
    suggested_events = []
    for _, row in suggested.iterrows():
        suggested_events.append({
            "datetime": row.get("datetime", pd.NaT),
            "key": "heartbeat_auto_detect_suggested",
            "short_description": "auto-detected heartbeat (suggested, missed-beat fix)",
            "type": "point",
            "duration": 0.0,
            "value": np.nan,
        })

    cleanup_rejected_events = []
    peak_df = results.get("peak_df", pd.DataFrame())
    cleanup_rej_set = set(results.get("cleanup_rejected_indices", []))
    if not peak_df.empty and cleanup_rej_set:
        rej_rows = peak_df[peak_df.get("refined_index", pd.Series(dtype=int)).isin(cleanup_rej_set)]
        for _, row in rej_rows.iterrows():
            cleanup_rejected_events.append(
                {
                    "datetime": row.get("datetime", pd.NaT),
                    "key": "heartbeat_auto_detect_cleanup_rejected",
                    "short_description": "auto-detected heartbeat rejected by cleanup",
                    "type": "point",
                    "duration": 0.0,
                    "value": np.nan,
                }
            )

    gap_events = []
    for s, e in results.get("cleanup_nan_segments", []):
        dt_start = signal_subset_df["datetime"].iloc[s]
        dt_end = signal_subset_df["datetime"].iloc[min(e - 1, len(signal_subset_df) - 1)]
        duration_sec = (dt_end - dt_start).total_seconds()
        gap_events.append({
            "datetime": dt_start,
            "key": "heartbeat_auto_detect_gap",
            "short_description": "interval where HR was invalid (>50% jump / too-short RR)",
            "type": "interval_start",
            "duration": duration_sec,
            "value": np.nan,
        })
        gap_events.append({
            "datetime": dt_end,
            "key": "heartbeat_auto_detect_gap",
            "short_description": "interval where HR was invalid (>50% jump / too-short RR): end",
            "type": "interval_end",
            "duration": duration_sec,
            "value": np.nan,
        })

    appended = pd.DataFrame(suggested_events + cleanup_rejected_events + gap_events)
    if not appended.empty:
        data_pkl.event_data = pd.concat([data_pkl.event_data, appended], ignore_index=True)

    # ECG QC is recomputed every run: drop QC states overlapping this window, add this run's.
    qc_events = results.get("qc_events")
    if qc_events is not None and len(signal_subset_df):
        ev = data_pkl.event_data
        win_start, win_end = signal_subset_df["datetime"].iloc[0], signal_subset_df["datetime"].iloc[-1]
        is_qc = ev["key"].isin(["QC_usable_ecg", "QC_unusable_ecg"])
        starts = pd.to_datetime(ev["datetime"], errors="coerce")
        ends = starts + pd.to_timedelta(pd.to_numeric(ev.get("duration", 0), errors="coerce").fillna(0), unit="s")
        overlaps = is_qc & (starts <= win_end) & (ends >= win_start)
        data_pkl.event_data = pd.concat([ev[~overlaps], qc_events], ignore_index=True)

    if not hasattr(data_pkl, "event_manager"):
        data_pkl.event_manager = {}
    data_pkl.event_manager["heart_rate"] = {
        "keys": [
            "heartbeat_auto_detect_accepted",
            "heartbeat_auto_detect_rejected",
            "heartbeat_auto_detect_cleanup_rejected",
            "heartbeat_auto_detect_suggested",
            "heartbeat_auto_detect_gap",
        ],
        "description": "Events related to heartbeat detection and HR gap handling",
        "color_map": {
            "heartbeat_auto_detect_accepted": "#2fbf5b",
            "heartbeat_auto_detect_rejected": "#f44336",
            "heartbeat_auto_detect_cleanup_rejected": "#FFD000",
            "heartbeat_auto_detect_suggested": "#19c3c3",
            "heartbeat_auto_detect_gap": "#9e9e9e",
        },
    }

def build_event_overlays(event_df, selected_event_keys, selected_plot_signals, plot_channels, event_target_map):
    """Event keys -> (note_annotations, state_annotations) for plot_tag_data_interactive."""
    notes_to_plot = {}
    state_annotations = {}
    if event_df is not None and selected_event_keys:
        palette = [
            "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B",
            "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AB",
        ]
        for i, event_key in enumerate(selected_event_keys):
            style = event_style_defaults.get(event_key, {})
            target_signal = style.get("signal")
            if target_signal not in selected_plot_signals:
                target_signal = infer_event_signal(event_key, selected_plot_signals)

            color = style.get("color", palette[i % len(palette)])
            state_color = style.get("state_color", "rgba(150, 150, 150, 0.25)")
            symbol = style.get("symbol", "circle")
            y_offset_frac = style.get("y_offset_frac", None)
            subset = event_df[event_df["key"] == event_key]
            type_series = subset.get("type")
            duration_series = subset.get("duration")
            is_state = False
            if type_series is not None:
                type_clean = type_series.astype(str).str.lower().str.strip()
                has_explicit_point = (type_clean == "point").any()
                has_explicit_state = (type_clean != "point").any()
                # Respect explicit event type first: point events may still carry duration.
                if has_explicit_point and not has_explicit_state:
                    is_state = False
                elif has_explicit_state:
                    is_state = True
                elif duration_series is not None:
                    is_state = (pd.to_numeric(duration_series, errors="coerce").fillna(0) > 0).any()
            elif duration_series is not None:
                is_state = (pd.to_numeric(duration_series, errors="coerce").fillna(0) > 0).any()

            target_pairs = []
            if event_target_map.get(event_key):
                for label in event_target_map[event_key]:
                    if "." not in label:
                        continue
                    sig, ch = label.split(".", 1)
                    if sig in selected_plot_signals and ch in plot_channels.get(sig, []):
                        target_pairs.append((sig, ch))
            if not target_pairs:
                # Saved targets didn't match current signal/channel selection — re-infer.
                marker_targets = resolve_marker_signals(event_key, selected_plot_signals)
                marker_targets = [s for s in marker_targets if s in selected_plot_signals]
                if not marker_targets and target_signal is not None and target_signal in selected_plot_signals:
                    marker_targets = [target_signal]
                for sig in marker_targets:
                    chs = plot_channels.get(sig, [])
                    if chs:
                        target_pairs.append((sig, chs[0]))
                        break  # one signal is enough for the fallback
            if not target_pairs:
                # Last resort: place on first plotted signal that has any channels.
                for sig in selected_plot_signals:
                    chs = plot_channels.get(sig, [])
                    if chs:
                        target_pairs.append((sig, chs[0]))
                        break
            if not target_pairs:
                continue

            # Keep heartbeat gaps visible both as points and interval shading.
            if event_key == "heartbeat_auto_detect_gap":
                notes_to_plot[event_key] = [
                    {
                        "event_key": event_key,
                        "legend_key": event_key,
                        "name": EVENT_DISPLAY_NAMES.get(event_key, event_key),
                        "signal": sig,
                        "channel": ch,
                        "symbol": symbol,
                        "color": color,
                        "showlegend": (j == 0),
                        **({} if y_offset_frac is None else {"y_offset_frac": y_offset_frac}),
                    }
                    for j, (sig, ch) in enumerate(target_pairs)
                ]
                state_annotations[event_key] = {"signal": target_pairs[0][0], "color": state_color}
                continue

            if is_state:
                state_annotations[event_key] = {"signal": target_pairs[0][0], "color": state_color}
            else:
                notes_to_plot[event_key] = [
                    {
                        "event_key": event_key,
                        "legend_key": event_key,
                        "name": EVENT_DISPLAY_NAMES.get(event_key, event_key),
                        "signal": sig,
                        "channel": ch,
                        "symbol": symbol,
                        "color": color,
                        "showlegend": (j == 0),
                        **({} if y_offset_frac is None else {"y_offset_frac": y_offset_frac}),
                    }
                    for j, (sig, ch) in enumerate(target_pairs)
                ]
    return notes_to_plot, state_annotations


def default_plot_signals(mode: str, parent_signal: str, available) -> list[str]:
    """Signals the review UIs plot by default (those present in `available`), in order."""
    raw = (
        ["depth", parent_signal, "ecg", "hr_normalized", "heart_rate_fixed", "hr_smoothed",
         "hr_narrow_bandpass", "hr_broad_bandpass", "heart_rate", "prh"]
        if mode == "heart_rate" else
        [parent_signal, "depth", "prh", "stroke_rate", "sr_broad_bandpass",
         "sr_narrow_bandpass", "sr_smoothed", "sr_normalized"]
    )
    return list(dict.fromkeys(s for s in raw if s in available))


ACTIVE_BEAT_KEYS = ("beat_auto_detect_accepted", "beat_auto_detect_suggested")


def beat_waterfall(results: dict, pre_peak_df: pd.DataFrame, post_peak_df: pd.DataFrame | None, diag: dict | None) -> list[dict]:
    """Beat counts through each criterion, in the order the pipeline applies them.

    `results` is peak_detect's output, `pre_peak_df` its peak_df before cleanup, and
    `post_peak_df`/`diag` the cleanup output (None in stroke-rate mode, which has no cleanup).
    Each row: {label, param, kind ('total'|'loss'|'gain'), count}. Candidates below the
    PEAK_HEIGHT threshold are never recorded, so the first row is already a filtered count.
    """
    n_candidates = len(results["detected_peaks"])
    n_refined = len(results["unique_refined_indices"])
    n_spaced = len(pre_peak_df)
    pre_active = set(pre_peak_df.loc[pre_peak_df["key"] == "beat_auto_detect_accepted", "refined_index"].astype(int))
    rows = [
        {"label": "Candidates above peak threshold", "param": "PEAK_HEIGHT", "kind": "total", "count": n_candidates},
        {"label": "Merged by peak refinement", "param": "SEARCH_RADIUS_SEC", "kind": "loss", "count": n_candidates - n_refined},
        {"label": "Too close together", "param": "PEAK_DISTANCE_SEC", "kind": "loss", "count": n_refined - n_spaced},
        {"label": "Outside peak-height limits", "param": "MIN/MAX_PEAK_HEIGHT", "kind": "loss", "count": n_spaced - len(pre_active)},
        {"label": "Detector accepted", "param": "", "kind": "total", "count": len(pre_active)},
    ]
    if post_peak_df is None:
        return rows
    post_active = set(post_peak_df.loc[post_peak_df["key"].isin(ACTIVE_BEAT_KEYS), "refined_index"].astype(int))
    removed = len(pre_active - post_active)
    up_jump = int(diag["rejected_up_jump_cleanup"])
    rows += [
        {"label": "Cleanup: conflict pairs", "param": "ANTI_DOUBLE_GAP_FACTOR", "kind": "loss", "count": removed - up_jump},
        {"label": "Cleanup: HR up-jumps", "param": "HR_JUMP_FRAC", "kind": "loss", "count": up_jump},
        {"label": "Cleanup: missed-beat fill", "param": "HR_JUMP_FRAC", "kind": "gain", "count": len(post_active - pre_active)},
        {"label": "Final beats", "param": "", "kind": "total", "count": len(post_active)},
    ]
    return rows


def xqrs_reference(ecg: np.ndarray, fs: float, min_hr: float, max_hr: float) -> np.ndarray:
    """Beat sample indices from wfdb's XQRS, a standard QRS detector, as an independent reference."""
    from wfdb import processing

    hr_min = max(float(min_hr), 20.0)
    hr_max = min(float(max_hr), 300.0)
    conf = processing.XQRS.Conf(hr_init=min(max(75.0, hr_min), hr_max), hr_min=hr_min, hr_max=hr_max)
    return np.sort(processing.xqrs_detect(sig=np.asarray(ecg, dtype=float), fs=fs, conf=conf, verbose=False))


def match_beats(reference: np.ndarray, candidate: np.ndarray, tol_samples: int) -> int:
    """Number of one-to-one matches between two sorted index arrays within +/- tol_samples."""
    i = j = matched = 0
    while i < len(reference) and j < len(candidate):
        diff = int(candidate[j]) - int(reference[i])
        if abs(diff) <= tol_samples:
            matched += 1
            i += 1
            j += 1
        elif diff < 0:
            j += 1
        else:
            i += 1
    return matched


def species_code(deployment_id: str) -> str:
    """'2023-10-18_oror-001' -> 'oror' (the organism code between the date and the number)."""
    organism = str(deployment_id).split("_", 1)[-1]
    return organism.rsplit("-", 1)[0]


def collect_setting_usage(data_dir: str, section: str) -> dict[str, list[tuple[float, str, str]]]:
    """Values every deployment's parameter_log.json uses per numeric setting in `section`.

    Returns {setting_key: [(value, species_code, deployment_id), ...]} across all datasets in
    data_dir; dataset-default entries are skipped. Used to show which values are common.
    """
    import json
    import os

    usage: dict[str, list[tuple[float, str, str]]] = {}
    for dataset in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, dataset, "parameter_log.json")
        if dataset.startswith("00_") or not os.path.isfile(path):
            continue
        with open(path) as f:
            entries = json.load(f)
        for entry in entries:
            dep = entry.get("deployment_id")
            settings = entry.get(section)
            if not dep or dep.startswith("__") or not isinstance(settings, dict):
                continue
            for key, value in settings.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                    usage.setdefault(key, []).append((float(value), species_code(dep), dep))
    return usage
