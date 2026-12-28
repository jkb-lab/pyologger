"""Regularity-based heartbeat cleanup ("regularity" HR_CONFLICT_RESOLUTION mode).

The legacy cleanup in workflows/05_heartbeat_detect.py always rejects a fixed member of a
conflict pair (PICK_LAST_IN_CONFLICT_PAIR), which suits ECGs where a ripple T-wave is the
false peak (caca turtles). On ECGs where the false or mistimed peak can be either member
(e.g. motion artefact in human chest ECG), that rule removes real beats and leaves
double-length RR intervals. These helpers instead keep whichever candidate gives the
interval closest to the local typical RR, and evaluate conflicts sequentially so one
heartbeat never loses both of its candidates.
"""
import numpy as np
import pandas as pd

from pyologger.process_data import beat_model as bm

CONFLICT_RESOLUTION_MODES = ("pick_last", "pick_first", "regularity")

# Rejecting a beat must not leave an interval longer than this multiple of the local RR;
# otherwise the "extra" beat was a real (mistimed) beat and is kept.
MAX_MERGED_RR_FACTOR = 1.5


def resolve_conflict_mode(mode, pick_last: bool) -> str:
    """HR_CONFLICT_RESOLUTION if set, else the legacy PICK_LAST_IN_CONFLICT_PAIR choice."""
    if mode is None:
        return "pick_last" if pick_last else "pick_first"
    mode = str(mode).strip().lower()
    if mode not in CONFLICT_RESOLUTION_MODES:
        raise ValueError(f"HR_CONFLICT_RESOLUTION must be one of {CONFLICT_RESOLUTION_MODES}, got {mode!r}")
    return mode


def local_rr_reference(beat_idx: np.ndarray, fs: float, window_sec: float) -> np.ndarray:
    """Median RR (s) of intervals whose midpoints fall within +/- window_sec/2 of each beat."""
    beat_idx = np.asarray(beat_idx, dtype=float)
    if beat_idx.size < 2:
        return np.full(beat_idx.size, np.nan)
    rr = np.diff(beat_idx) / fs
    mids = (beat_idx[:-1] + beat_idx[1:]) / 2.0
    half = window_sec * fs / 2.0
    lo = np.searchsorted(mids, beat_idx - half, side="left")
    hi = np.searchsorted(mids, beat_idx + half, side="right")
    ref = np.full(beat_idx.size, np.nan)
    for i in range(beat_idx.size):
        if hi[i] > lo[i]:
            ref[i] = np.median(rr[lo[i]:hi[i]])
    return ref


def regularity_conflict_rejections(
    beat_idx: np.ndarray, fs: float, gap_factor: float, window_sec: float
) -> list[int]:
    """Sequentially resolve too-close beat pairs, keeping the more regular candidate.

    Walks beats in order against the last kept beat. When the next beat is closer than
    gap_factor * local RR, the two are competing for one heartbeat: keep the one whose
    interval from the previous kept beat is closest to the local RR (before the first kept
    beat, keep the earlier one). Returns the refined indices to reject.
    """
    beat_idx = np.sort(np.asarray(beat_idx, dtype=int))
    if beat_idx.size < 2:
        return []
    ref = local_rr_reference(beat_idx, fs, window_sec)
    rejected = []
    kept = [int(beat_idx[0])]
    for i in range(1, beat_idx.size):
        b = int(beat_idx[i])
        a = kept[-1]
        rr_ref = ref[i]
        if not np.isfinite(rr_ref) or (b - a) / fs >= gap_factor * rr_ref:
            kept.append(b)
            continue
        if len(kept) < 2:
            rejected.append(b)
            continue
        prev = kept[-2]
        err_a = abs((a - prev) / fs - rr_ref)
        err_b = abs((b - prev) / fs - rr_ref)
        if err_b < err_a:
            rejected.append(a)
            kept[-1] = b
        else:
            rejected.append(b)
    return rejected


def regularity_upjump_rejection(
    pp_idx, p_idx: int, this_idx: int, next_idx, fs: float, rr_ref: float
):
    """Decide which beat (if any) to reject at an up-jump p -> this.

    Candidates: reject p (merging pp->this) or reject this (merging p->next). Pick the
    one whose merged interval is closest to rr_ref, but only if that merged interval is
    <= MAX_MERGED_RR_FACTOR * rr_ref; otherwise both beats are real (one was just
    mistimed) and nothing is rejected. Returns the index to reject or None.
    """
    if not np.isfinite(rr_ref) or rr_ref <= 0:
        return None
    options = []
    if pp_idx is not None:
        options.append((abs((this_idx - pp_idx) / fs - rr_ref), (this_idx - pp_idx) / fs, p_idx))
    if next_idx is not None:
        options.append((abs((next_idx - p_idx) / fs - rr_ref), (next_idx - p_idx) / fs, this_idx))
    if not options:
        return None
    _, merged_rr, reject = min(options)
    if merged_rr > MAX_MERGED_RR_FACTOR * rr_ref:
        return None
    return reject


def detector_spike_mask(results: dict):
    """Samples peak_detect's spike removal replaced (narrow-band != spike-removed), or None when
    spike removal was off. Reuses the detector's own per-chunk spike decisions."""
    if "spikeless" not in results or "narrow_bandpass" not in results:
        return None
    return np.asarray(results["spikeless"]) != np.asarray(results["narrow_bandpass"])


def max_rr_sec(params: dict) -> float:
    """Longest RR interval (s) still counted as a heartbeat: 60 / MIN_HR_BPM."""
    return 60.0 / float(params["MIN_HR_BPM"])


def slow_rr_spans(beat_idx: np.ndarray, fs: float, params: dict) -> list[tuple[int, int]]:
    """(start, end) sample spans between consecutive beats whose RR is slower than MIN_HR_BPM.

    Such an interval is a gap in detection, not a heartbeat: HR is NaN there and the span is
    QC_unusable_ecg (step 05 and the review UIs)."""
    beat_idx = np.sort(np.asarray(beat_idx, dtype=int))
    rr = np.diff(beat_idx) / fs
    slow = np.flatnonzero(rr > max_rr_sec(params))
    return [(int(beat_idx[i]), int(beat_idx[i + 1])) for i in slow]


SHAPE_RR_NEIGHBOURS = 10   # kept beats on each side for the local median RR that gates the shape check


def shape_rejections(beat_idx: np.ndarray, ecg: np.ndarray, fs: float, min_rr_sec: float,
                     min_corr: float) -> np.ndarray:
    """Kept beats (sample indices) to reject for the wrong shape in slow stretches.

    At slow heart rates the sliding-window normalisation has no beat in some windows and lifts
    noise (e.g. flipper-stroke EMG) between beats into peaks. A beat is rejected when the local
    median RR (SHAPE_RR_NEIGHBOURS kept beats each side) is longer than min_rr_sec AND its
    +-0.1 s raw-ECG snippet correlates < min_corr with the median shape of all kept beats.
    Fast stretches are never touched. Beats next to NaN ECG or the record edge are kept.
    """
    beat_idx = np.sort(np.asarray(beat_idx, dtype=np.int64))
    if len(beat_idx) < 3:
        return beat_idx[:0]
    ecg_arr = bm.EcgArrays(t=np.empty(0, np.int64), y=np.asarray(ecg, dtype=np.float64), fs=fs)  # index-based use only
    pol = bm.polarity_at(ecg_arr, beat_idx)
    corr = bm.template_corr(ecg_arr, beat_idx, pol, bm.template_at(ecg_arr, beat_idx, pol))
    half = int(round(bm.SNIP_HALF_S * fs))
    corr[(beat_idx < half) | (beat_idx >= len(ecg_arr.y) - half)] = np.nan   # clipped snippet at the record edge
    rr = np.diff(beat_idx) / fs
    rr_med = pd.Series(np.r_[rr[0], rr]).rolling(2 * SHAPE_RR_NEIGHBOURS + 1, center=True, min_periods=3).median().to_numpy()
    return beat_idx[(rr_med > min_rr_sec) & (corr < min_corr)]


def cleanup_heartbeat_peaks(
    peak_df: pd.DataFrame, smoothed, signal_subset_df: pd.DataFrame, params: dict, fs: float,
    spike_mask=None, ecg=None,
) -> tuple[pd.DataFrame, list]:
    """Label heartbeat candidates: down-jump suggestions, conflict pairs, up-jump rejections.

    Shared by workflows/05_heartbeat_detect.py and the Streamlit peak-detect page so both
    accept/reject the same beats. ecg (raw samples aligned with smoothed) is needed only for the
    optional shape check (SHAPE_CHECK_MIN_RR_SEC). Returns the relabelled peak_df and the explicit NaN
    segments (prev_idx, next_idx) where an up-jump left an interval shorter than MIN_RR_SEC.
    """
    # ------------------------------------------------------------
    # 0. CONFIG
    # ------------------------------------------------------------
    HR_JUMP_FRAC = params["HR_JUMP_FRAC"]
    MIN_SUGGESTED_PEAK_HEIGHT = params["MIN_PEAK_HEIGHT"]
    MAX_SUGGESTED_PEAK_HEIGHT = params["MAX_PEAK_HEIGHT"]
    MAX_RR_SEC = max_rr_sec(params)
    min_rr_samples = int(round(float(params["MIN_RR_SEC"]) * fs))
    spike_radius = max(1, int(round(float(params["SEARCH_RADIUS_SEC"]) * fs)))
    MIN_RR_SEC = params["MIN_RR_SEC"]
    UP_JUMP_SEARCH_RADIUS_SEC = params.get("SEARCH_RADIUS_SEC", 0.2)
    try:
        UP_JUMP_SEARCH_RADIUS_SEC = float(UP_JUMP_SEARCH_RADIUS_SEC)
    except (TypeError, ValueError):
        UP_JUMP_SEARCH_RADIUS_SEC = 0.2
    UP_JUMP_SEARCH_RADIUS_SAMPLES = max(1, int(round(UP_JUMP_SEARCH_RADIUS_SEC * fs)))
    CONFLICT_GAP_FACTOR = params.get("ANTI_DOUBLE_GAP_FACTOR")
    if CONFLICT_GAP_FACTOR is None:
        CONFLICT_GAP_FACTOR = params.get("HR_CONFLICT_RR_FACTOR")
    try:
        CONFLICT_GAP_FACTOR = float(CONFLICT_GAP_FACTOR) if CONFLICT_GAP_FACTOR is not None else 0.75
    except (TypeError, ValueError):
        CONFLICT_GAP_FACTOR = 0.75
    try:
        CONFLICT_ROLLING_WINDOW_SEC = float(params.get("ANTI_DOUBLE_ROLLING_WINDOW_SEC", 10.0))
        if CONFLICT_ROLLING_WINDOW_SEC <= 0:
            CONFLICT_ROLLING_WINDOW_SEC = 10.0
    except (TypeError, ValueError):
        CONFLICT_ROLLING_WINDOW_SEC = 10.0
    CONFLICT_LOCAL_NEIGHBORS = 30
    pick_last_raw = params.get("PICK_LAST_IN_CONFLICT_PAIR", True)
    if isinstance(pick_last_raw, bool):
        PICK_LAST_IN_CONFLICT_PAIR = pick_last_raw
    elif isinstance(pick_last_raw, (int, float)):
        PICK_LAST_IN_CONFLICT_PAIR = bool(pick_last_raw)
    else:
        PICK_LAST_IN_CONFLICT_PAIR = str(pick_last_raw).strip().lower() in {"true", "1", "yes", "y", "on"}
    CONFLICT_MODE = resolve_conflict_mode(params.get("HR_CONFLICT_RESOLUTION"), PICK_LAST_IN_CONFLICT_PAIR)
    if CONFLICT_MODE != "regularity":
        PICK_LAST_IN_CONFLICT_PAIR = CONFLICT_MODE == "pick_last"

    # ============================================================
    # 1. PULL PEAKS AND BUILD BASE HR TABLE
    # ============================================================
    peak_df = peak_df.copy()
    smoothed = np.asarray(smoothed)

    # accepted peaks (before we alter for DOWN/UP jumps)
    accepted = peak_df[peak_df["key"] == "beat_auto_detect_accepted"].sort_values(
        "refined_index"
    ).reset_index(drop=True)

    # make an HR table from accepted only, to detect jumps
    if len(accepted) > 1:
        rr_sec = np.diff(accepted["refined_index"].to_numpy()) / fs
        inst_hr = 60.0 / rr_sec
        hr_df = pd.DataFrame({
            "idx": accepted["refined_index"].iloc[1:].to_numpy(),
            "datetime": accepted["datetime"].iloc[1:].to_numpy() if "datetime" in accepted else None,
            "hr_bpm": inst_hr
        })
    else:
        hr_df = pd.DataFrame(columns=["idx", "datetime", "hr_bpm"])

    # detect jumps
    if not hr_df.empty:
        hr_df["prev_hr_bpm"] = hr_df["hr_bpm"].shift(1)
        hr_df["frac_change"] = (hr_df["hr_bpm"] - hr_df["prev_hr_bpm"]) / hr_df["prev_hr_bpm"]
        big_jump_mask = hr_df["prev_hr_bpm"].notna() & (hr_df["frac_change"].abs() > HR_JUMP_FRAC)
        jumps = hr_df[big_jump_mask].copy()
        down_jumps = jumps[jumps["frac_change"] < 0].copy()
        up_jumps = jumps[jumps["frac_change"] > 0].copy()
    else:
        down_jumps = pd.DataFrame()
        up_jumps = pd.DataFrame()


    # ============================================================
    # 2. HANDLE DOWN JUMPS: try to insert a SUGGESTED beat
    # ============================================================
    suggested_rows = []

    for _, row in down_jumps.iterrows():
        this_idx = int(row["idx"])
        # find prev accepted beat index
        prev_idx = int(accepted.loc[accepted["refined_index"] < this_idx, "refined_index"].max())

        # Search at least MIN_RR_SEC from both neighbours: otherwise the maximum is usually the
        # previous beat's own peak and the "missed" beat duplicates it.
        lo, hi = prev_idx + min_rr_samples, this_idx - min_rr_samples
        search_sig = smoothed[lo:hi]
        if len(search_sig) < 3:
            continue

        # find local max
        local_rel_idx = np.argmax(search_sig)
        local_abs_idx = lo + local_rel_idx
        local_val = smoothed[local_abs_idx]

        # One missed beat only explains the gap if both halves are still heartbeats: if either
        # is slower than MIN_HR_BPM the gap is lost signal (NaN/QC_unusable in the rebuild).
        if max(local_abs_idx - prev_idx, this_idx - local_abs_idx) / fs > MAX_RR_SEC:
            continue
        # A suggested beat must pass the detector's own tests: the MIN/MAX_PEAK_HEIGHT window on
        # the smoothed trace, and no spike (as removed by the detector at SPIKE_THRESHOLD) within
        # the refinement radius.
        if not (MIN_SUGGESTED_PEAK_HEIGHT <= local_val <= MAX_SUGGESTED_PEAK_HEIGHT):
            continue
        if spike_mask is not None and spike_mask[
            max(0, local_abs_idx - spike_radius):local_abs_idx + spike_radius + 1
        ].any():
            continue
        suggested_rows.append({
            "refined_index": local_abs_idx,
            "height_original": local_val,
            "height_normalized": np.nan,
            "datetime": signal_subset_df["datetime"].iloc[local_abs_idx]
                if "datetime" in signal_subset_df
                else pd.NaT,
            "key": "beat_auto_detect_suggested"
        })

    if suggested_rows:
        suggested_df = pd.DataFrame(suggested_rows)
        peak_df = pd.concat([peak_df, suggested_df], ignore_index=True)

    # re-sort after adding suggestions
    peak_df = peak_df.sort_values("refined_index").reset_index(drop=True)

    def _apply_conflict_pair_rejection(df):
        accepted_tmp = df[df["key"].isin([
            "beat_auto_detect_accepted",
            "beat_auto_detect_suggested"
        ])].sort_values("refined_index").reset_index(drop=True)
        if len(accepted_tmp) <= 1:
            return df
        if CONFLICT_MODE == "regularity":
            reject_indices = regularity_conflict_rejections(
                accepted_tmp["refined_index"].to_numpy(), fs, CONFLICT_GAP_FACTOR, CONFLICT_ROLLING_WINDOW_SEC
            )
            if reject_indices:
                df.loc[df["refined_index"].isin(reject_indices), "key"] = "beat_auto_detect_rejected_conflict"
            return df
        idxs = accepted_tmp["refined_index"].astype(int).to_numpy()
        rr_all = np.diff(idxs) / fs if len(idxs) > 1 else np.array([])
        if rr_all.size == 0:
            return df
        interval_midpoints = (idxs[:-1].astype(float) + idxs[1:].astype(float)) / 2.0
        half_window_samples = max(1.0, (CONFLICT_ROLLING_WINDOW_SEC * fs) / 2.0)
        # interval_midpoints is sorted (idxs is), so the rolling window for every
        # pair can be located with two vectorized binary searches instead of
        # building a full-length boolean mask per iteration.
        win_lo = np.searchsorted(
            interval_midpoints, interval_midpoints - half_window_samples, side="left"
        )
        win_hi = np.searchsorted(
            interval_midpoints, interval_midpoints + half_window_samples, side="right"
        )
        reject_indices = []
        for i in range(len(idxs) - 1):
            a = int(idxs[i])
            b = int(idxs[i + 1])
            rr = (b - a) / fs
            local_rr = rr_all[win_lo[i]:win_hi[i]]
            local_rr = local_rr[np.isfinite(local_rr) & (local_rr > 0)]
            if local_rr.size == 0:
                lo = max(0, i - CONFLICT_LOCAL_NEIGHBORS)
                hi = min(len(rr_all), i + CONFLICT_LOCAL_NEIGHBORS + 1)
                local_rr = rr_all[lo:hi]
                local_rr = local_rr[np.isfinite(local_rr) & (local_rr > 0)]
            if local_rr.size == 0:
                continue
            rr_ref = float(np.median(local_rr))
            if rr < (CONFLICT_GAP_FACTOR * rr_ref):
                reject_indices.append(a if PICK_LAST_IN_CONFLICT_PAIR else b)
        if reject_indices:
            # One vectorized membership test rather than a full frame scan per reject.
            df.loc[
                df["refined_index"].isin(reject_indices),
                "key",
            ] = "beat_auto_detect_rejected_conflict"
        return df

    # First anti-double pass before up-jump cleanup.
    peak_df = _apply_conflict_pair_rejection(peak_df)

    # Recompute up jumps from the conflict-cleaned sequence.
    accepted_after_conflict = peak_df[peak_df["key"].isin([
        "beat_auto_detect_accepted",
        "beat_auto_detect_suggested"
    ])].sort_values("refined_index").reset_index(drop=True)
    if len(accepted_after_conflict) > 1:
        rr_sec2 = np.diff(accepted_after_conflict["refined_index"].to_numpy()) / fs
        inst_hr2 = 60.0 / rr_sec2
        hr_df2 = pd.DataFrame({
            "idx": accepted_after_conflict["refined_index"].iloc[1:].to_numpy(),
            "hr_bpm": inst_hr2
        })
        hr_df2["prev_hr_bpm"] = hr_df2["hr_bpm"].shift(1)
        hr_df2["frac_change"] = (hr_df2["hr_bpm"] - hr_df2["prev_hr_bpm"]) / hr_df2["prev_hr_bpm"]
        big_jump_mask2 = hr_df2["prev_hr_bpm"].notna() & (hr_df2["frac_change"].abs() > HR_JUMP_FRAC)
        up_jumps = hr_df2[big_jump_mask2 & (hr_df2["frac_change"] > 0)].copy()
    else:
        up_jumps = pd.DataFrame()


    # ============================================================
    # 3. HANDLE UP JUMPS: reject spurious early beat, maybe mark gap
    # ============================================================
    nan_segments = []        # explicit gaps we want to be NaN

    # This loop mutates peak_df as it goes (rejecting beats), and later iterations
    # depend on earlier rejections, so it cannot be vectorized wholesale. Instead
    # keep the lookups it needs as sorted numpy arrays and refresh them only when a
    # rejection actually changes the active set — the original re-scanned the whole
    # frame several times per row (~190 ms/row at 334k beats).
    _AUTO_ACTIVE = ("beat_auto_detect_accepted", "beat_auto_detect_suggested")

    def _active_sorted(strict):
        """Sorted refined_index of active beats.

        strict=True mirrors .isin(['..._accepted', '..._suggested']);
        strict=False mirrors .str.contains('accepted|suggested'), which also
        matches manually-added keys such as 'beat_manual_accepted'.
        """
        keys = peak_df["key"].astype(str)
        mask = keys.isin(_AUTO_ACTIVE) if strict else keys.str.contains("accepted|suggested", regex=True)
        vals = peak_df.loc[mask, "refined_index"].astype(int).to_numpy()
        vals.sort()
        return vals

    _strict_active = _active_sorted(True)
    _loose_active = _active_sorted(False)
    if CONFLICT_MODE == "regularity":
        _upjump_rr_ref = local_rr_reference(_strict_active, fs, CONFLICT_ROLLING_WINDOW_SEC)
        _upjump_ref_idx = _strict_active.copy()

    for _, row in up_jumps.iterrows():
        this_idx = int(row["idx"])
        _pos = np.searchsorted(_strict_active, this_idx)
        this_is_active = _pos < _strict_active.size and _strict_active[_pos] == this_idx
        if not this_is_active:
            continue
        _prev_pos = np.searchsorted(_strict_active, this_idx, side="left") - 1
        prev_upjump_idx = int(_strict_active[_prev_pos]) if _prev_pos >= 0 else None
        if CONFLICT_MODE == "regularity":
            if prev_upjump_idx is None:
                continue
            pp_idx = int(_strict_active[_prev_pos - 1]) if _prev_pos >= 1 else None
            next_idx_rg = int(_strict_active[_pos + 1]) if _pos + 1 < _strict_active.size else None
            rr_ref_here = _upjump_rr_ref[min(np.searchsorted(_upjump_ref_idx, this_idx), _upjump_ref_idx.size - 1)]
            reject_idx = regularity_upjump_rejection(pp_idx, prev_upjump_idx, this_idx, next_idx_rg, fs, rr_ref_here)
            if reject_idx is None:
                continue
        # For up-jumps, enforce pair resolution first: keep later peak by default.
        elif prev_upjump_idx is not None:
            reject_idx = prev_upjump_idx if PICK_LAST_IN_CONFLICT_PAIR else this_idx
        else:
        # 1) within the configured search window, find local max in hr_smoothed.
        #    Then reject the nearest accepted/suggested beat to that local max.
            lo = max(0, this_idx - UP_JUMP_SEARCH_RADIUS_SAMPLES)
            hi = min(len(smoothed) - 1, this_idx + UP_JUMP_SEARCH_RADIUS_SAMPLES)
            local_search_sig = smoothed[lo:hi + 1]
            if len(local_search_sig) == 0:
                reject_idx = this_idx
            else:
                local_max_idx = lo + int(np.argmax(local_search_sig))
                _c0 = np.searchsorted(_strict_active, lo, side="left")
                _c1 = np.searchsorted(_strict_active, hi, side="right")
                candidates = _strict_active[_c0:_c1]
                if len(candidates) == 0:
                    reject_idx = this_idx
                else:
                    reject_idx = int(candidates[np.argmin(np.abs(candidates - local_max_idx))])

        peak_df.loc[peak_df["refined_index"] == reject_idx, "key"] = "beat_auto_detect_rejected"
        # reject_idx just left the active set; drop it from both cached views.
        _rp = np.searchsorted(_strict_active, reject_idx)
        if _rp < _strict_active.size and _strict_active[_rp] == reject_idx:
            _strict_active = np.delete(_strict_active, _rp)
        _rl = np.searchsorted(_loose_active, reject_idx)
        if _rl < _loose_active.size and _loose_active[_rl] == reject_idx:
            _loose_active = np.delete(_loose_active, _rl)

        # 2) get next accepted/suggested beat AFTER this_idx
        _np_pos = np.searchsorted(_loose_active, reject_idx, side="right")
        if _np_pos >= _loose_active.size:
            continue

        next_idx = int(_loose_active[_np_pos])

        _pp_pos = np.searchsorted(_loose_active, reject_idx, side="left") - 1
        if _pp_pos < 0:
            continue
        prev_idx = int(_loose_active[_pp_pos])

        # 3) check if the interval prev_idx -> next_idx is too short
        rr_fixed_sec = (next_idx - prev_idx) / fs
        if rr_fixed_sec < MIN_RR_SEC:
            # force this to be a NaN gap later
            nan_segments.append((prev_idx, next_idx))
            continue
        # else we let the rebuild compute it later

    # Second anti-double pass after up-jump cleanup.
    peak_df = _apply_conflict_pair_rejection(peak_df)

    # Optional shape check in slow stretches (off unless SHAPE_CHECK_MIN_RR_SEC is set).
    if params.get("SHAPE_CHECK_MIN_RR_SEC") is not None:
        if ecg is None:
            raise ValueError("SHAPE_CHECK_MIN_RR_SEC is set: pass the raw ECG samples (ecg=) to cleanup_heartbeat_peaks")
        active = peak_df["key"].isin(_AUTO_ACTIVE)
        bad = shape_rejections(peak_df.loc[active, "refined_index"].to_numpy(), np.asarray(ecg),
                               fs, float(params["SHAPE_CHECK_MIN_RR_SEC"]), float(params["SHAPE_MIN_CORR"]))
        peak_df.loc[active & peak_df["refined_index"].isin(bad), "key"] = "beat_auto_detect_rejected"

    return peak_df, nan_segments


# ── ECG quality (QC) spans: shared by step 05 and the review UIs ────────────────────────────
REJECT_KEYS = {"beat_auto_detect_rejected", "beat_auto_detect_rejected_conflict"}
CONFLICT_REJECT_KEY = "beat_auto_detect_rejected_conflict"
MIN_CONSECUTIVE_CONFLICTS_FOR_GAP = 2


def reject_run_spans(peak_df: pd.DataFrame, n_samples: int) -> list[tuple[int, int]]:
    """Sample spans where the detector was uncertain: a run of rejected beats with no
    accepted/suggested beat between them. One plain rejection is enough; a run made only of
    conflict-pair rejections needs 2 (one conflict rejection between two good beats is expected).
    Each span runs from the last good beat before the run to the beat that ends it."""
    good_keys = ["beat_auto_detect_accepted", "beat_auto_detect_suggested"]
    all_beats = peak_df[peak_df["key"].isin(set(good_keys) | REJECT_KEYS)].sort_values("refined_index").reset_index(drop=True)
    spans = []

    def close_run(n_reject, n_conflict, run_start_idx, gap_end_sample):
        threshold = MIN_CONSECUTIVE_CONFLICTS_FOR_GAP if n_reject == n_conflict else 1
        if n_reject >= threshold:
            prev_good = peak_df[peak_df["key"].isin(good_keys) & (peak_df["refined_index"] < run_start_idx)]["refined_index"]
            gap_start = int(prev_good.max()) if not prev_good.empty else run_start_idx
            if gap_end_sample > gap_start:
                spans.append((gap_start, gap_end_sample))

    n_reject = n_conflict = 0
    run_start = None
    for _, beat_row in all_beats.iterrows():
        if beat_row["key"] in REJECT_KEYS:
            if n_reject == 0:
                run_start = int(beat_row["refined_index"])
            n_reject += 1
            if beat_row["key"] == CONFLICT_REJECT_KEY:
                n_conflict += 1
        elif n_reject > 0:
            close_run(n_reject, n_conflict, run_start, int(beat_row["refined_index"]))
            n_reject = n_conflict = 0
            run_start = None
    if n_reject > 0:
        close_run(n_reject, n_conflict, run_start, n_samples - 1)
    return spans


def qc_state_rows(unusable_spans: list[tuple[int, int]], datetimes: pd.Series) -> pd.DataFrame:
    """QC_unusable_ecg rows for the merged unusable sample spans and QC_usable_ecg rows for
    the stretches between them (state events: datetime, key, short_description, type, duration)."""
    n = len(datetimes)

    def sample_to_dt(idx):
        return datetimes.iloc[max(0, min(idx, n - 1))]

    merged = []
    for s, e in sorted(unusable_spans, key=lambda x: x[0]):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    unusable_rows = []
    for s, e in merged:
        dt_start, dt_end = sample_to_dt(s), sample_to_dt(e)
        duration_sec = (dt_end - dt_start).total_seconds()
        if duration_sec > 0:
            unusable_rows.append({"datetime": dt_start, "key": "QC_unusable_ecg",
                                  "short_description": "ECG quality unusable: consecutive rejected beats or invalid RR interval",
                                  "type": "state", "duration": duration_sec})

    sig_end = sample_to_dt(n - 1)
    usable_rows = []
    cursor = sample_to_dt(0)
    for s, e in merged:
        gap_start_dt = sample_to_dt(s)
        if gap_start_dt > cursor:
            duration_sec = (gap_start_dt - cursor).total_seconds()
            if duration_sec > 0:
                usable_rows.append({"datetime": cursor, "key": "QC_usable_ecg", "short_description": "ECG quality usable",
                                    "type": "state", "duration": duration_sec})
        cursor = sample_to_dt(e)
    if cursor < sig_end:
        duration_sec = (sig_end - cursor).total_seconds()
        if duration_sec > 0:
            usable_rows.append({"datetime": cursor, "key": "QC_usable_ecg", "short_description": "ECG quality usable",
                                "type": "state", "duration": duration_sec})
    return pd.DataFrame(unusable_rows + usable_rows)
