import numpy as np
import pytest

import pandas as pd

from pyologger.process_data.hr_cleanup import (
    cleanup_heartbeat_peaks,
    regularity_conflict_rejections,
    regularity_upjump_rejection,
    resolve_conflict_mode,
    shape_rejections,
    slow_rr_spans,
)

FS = 100.0
RR = 0.5  # 120 bpm


def _beats(n: int) -> list[int]:
    return [int(round(i * RR * FS)) for i in range(n)]


def test_legacy_mode_follows_pick_last_flag():
    assert resolve_conflict_mode(None, True) == "pick_last"
    assert resolve_conflict_mode(None, False) == "pick_first"
    assert resolve_conflict_mode("Regularity", True) == "regularity"
    with pytest.raises(ValueError):
        resolve_conflict_mode("newest", True)


def test_t_wave_after_r_rejects_the_t_wave_not_the_r():
    beats = _beats(20)
    t_wave = beats[10] + int(0.25 * FS)
    rejected = regularity_conflict_rejections(np.array(sorted(beats + [t_wave])), FS, 0.75, 10.0)
    assert rejected == [t_wave]


def test_two_candidates_for_one_beat_lose_only_one():
    beats = _beats(20)
    gap_start = beats[9]
    early, late = gap_start + int(0.42 * 2 * RR * FS), gap_start + int(0.68 * 2 * RR * FS)
    seq = sorted([b for b in beats if b != beats[10]] + [early, late])
    rejected = regularity_conflict_rejections(np.array(seq), FS, 0.75, 10.0)
    assert len(rejected) == 1
    assert rejected[0] in (early, late)


def test_mistimed_real_beat_is_kept_at_upjump():
    # p arrives at 0.7 of a 2-RR span: pp->p = 1.4 RR, p->this = 0.6 RR (an up-jump).
    pp, this, nxt = 0, int(2 * RR * FS), int(3 * RR * FS)
    p = int(0.7 * 2 * RR * FS)
    assert regularity_upjump_rejection(pp, p, this, nxt, FS, RR) is None


def test_extra_beat_is_rejected_at_upjump():
    # Spurious p shortly before the real beat: rejecting it restores a ~1 RR interval.
    pp, this, nxt = 0, int(RR * FS), int(2 * RR * FS)
    p = int(0.8 * RR * FS)
    assert regularity_upjump_rejection(pp, p, this, nxt, FS, RR) == p


PARAMS = {
    "HR_JUMP_FRAC": 0.4, "MIN_PEAK_HEIGHT": 0.0, "MAX_PEAK_HEIGHT": 10.0, "SEARCH_RADIUS_SEC": 0.05,
    "MIN_RR_SEC": 0.25, "MIN_HR_BPM": 30.0, "ANTI_DOUBLE_GAP_FACTOR": 0.75,
    "ANTI_DOUBLE_ROLLING_WINDOW_SEC": 10.0, "HR_CONFLICT_RESOLUTION": "regularity",
}


def _cleanup(detected: list[int], true_beats: list[int], n: int):
    t = np.arange(n)
    smoothed = sum(np.exp(-((t - b) / 3.0) ** 2) for b in true_beats)
    peak_df = pd.DataFrame({
        "refined_index": detected, "height_original": 1.0, "height_normalized": 1.0,
        "datetime": pd.NaT, "key": "beat_auto_detect_accepted",
    })
    signal_df = pd.DataFrame({"x": np.zeros(n)})
    out, _ = cleanup_heartbeat_peaks(peak_df, smoothed, signal_df, PARAMS, FS)
    return sorted(out.loc[out["key"] == "beat_auto_detect_suggested", "refined_index"].astype(int))


def test_slow_rr_spans_flags_intervals_below_min_hr():
    beats = np.array([0, 50, 100, 400, 450])  # 3 s gap at 30 bpm min (max RR 2 s)
    assert slow_rr_spans(beats, FS, PARAMS) == [(100, 400)]


def test_one_missed_beat_is_filled():
    beats = _beats(20)
    detected = [b for b in beats if b != beats[10]]
    assert _cleanup(detected, beats, beats[-1] + 100) == [beats[10]]


def test_long_gap_below_min_hr_is_not_filled():
    beats = _beats(10) + [int(4.5 * FS + 600 + i * RR * FS) for i in range(10)]  # ~6 s dropout
    lone = beats[9] + 300
    assert _cleanup(beats, beats + [lone], beats[-1] + 100) == []


def _qrs_ecg(beat_idx: list[int], n: int, fs: float, seed: int = 0) -> np.ndarray:
    """Narrow Gaussian R waves on low noise."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.02, n)
    x = np.arange(n)
    for b in beat_idx:
        y += np.exp(-0.5 * ((x - b) / (0.01 * fs)) ** 2)
    return y


def test_shape_check_rejects_misshapen_beats_only_when_slow():
    fs = 250.0
    slow = [int(i * 1.5 * fs) for i in range(30)]               # 40 bpm
    fast = [slow[-1] + int(i * 0.3 * fs) for i in range(1, 60)]  # 200 bpm
    n = fast[-1] + int(fs)
    ecg = _qrs_ecg(slow + fast, n, fs)
    noise_slow = slow[12] + int(0.75 * fs)       # broad bump mid-interval: wrong shape
    noise_fast = fast[30] + int(0.15 * fs)
    x = np.arange(n)
    for c in (noise_slow, noise_fast):
        ecg += 0.8 * np.sin(2 * np.pi * 12 * (x - c) / fs) * np.exp(-0.5 * ((x - c) / (0.04 * fs)) ** 2)
    beats = np.array(sorted(slow + fast + [noise_slow, noise_fast]))
    bad = shape_rejections(beats, ecg, fs, min_rr_sec=0.8, min_corr=0.45)
    assert list(bad) == [noise_slow]


def test_shape_check_off_by_default_and_needs_ecg_when_on():
    beats = _beats(30)
    peak_df = pd.DataFrame({"refined_index": beats, "key": "beat_auto_detect_accepted"})
    n = beats[-1] + 100
    smoothed = np.zeros(n)
    smoothed[beats] = 1.0
    signal_df = pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=n, freq="10ms"), "ecg": smoothed})
    params = {**PARAMS, "SHAPE_CHECK_MIN_RR_SEC": 0.3, "SHAPE_MIN_CORR": 0.45}
    with pytest.raises(ValueError, match="ecg="):
        cleanup_heartbeat_peaks(peak_df.copy(), smoothed, signal_df, params, FS)
    out, _ = cleanup_heartbeat_peaks(peak_df.copy(), smoothed, signal_df, params, FS, ecg=_qrs_ecg(beats, n, FS))
    assert (out["key"] == "beat_auto_detect_accepted").all()
