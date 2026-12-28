"""Page-level bit-flip QC for Manitty (PMax) recordings.

A Manitty logger writes four raw streams, each to its own .bin file in 4 KB pages; the vendor EDF is a
bit-identical transcription, so EDF sample i of a stream sits at byte i * row_bytes of that stream's file:

    ephy   every Intan channel (e.g. M1)                 2 B x n_channels per row
    imu    acc_xyz, gyro_xyz, magn_xyz (interleaved)    18 B per row
    depth  pressure, temperature (sensor pair)           4 B per row
    aux    Tint                                          2 B per row

On some cards (apfo-005 Music, 2026) whole pages are written with random bit flips: a page is either
clean or dense (>20 % of words flipped), and one write event spoils the current page of every stream,
so the bad spans look offset between streams (a page is 7.1 s of IMU, 8 s of ECG, 32 s of depth, 64 s
of Tint at the PMax rates). No bytes are lost; the timeline is intact.

run_page_qc() detects bad pages per stream from that stream's own smooth channels (residual from a
running median) or, for ephys, from single-sample out-and-back jumps that bit flips produce. Rows on
bad pages are reported for masking. On the remaining pages, isolated flips on smooth channels are
repaired by the 1-2-bit XOR that returns the word to the running median; slow-channel samples that
stay outliers are reported for blanking (one channel, one sample). Fast channels (acc, gyro,
ECG) are never altered: a sharp R wave or wing-beat impulse can look like a flipped high bit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter

STREAMS = ("ephy", "imu", "depth", "aux")
REQUIRED_KEYS = (
    "page_bytes", "slow_tolerance_counts", "slow_fix_max_error_fraction", "slow_median_window", "bad_page_fraction",
    "spike_jump_counts", "spike_return_counts", "ephy_bad_page_spikes",
    "interpolate_max_s",
)
_SINGLE = np.array([1 << b for b in range(16)], np.int64)
_DOUBLE = np.array([(1 << a) | (1 << b) for a, b in itertools.combinations(range(16), 2)], np.int64)


def stream_of(label: str) -> str:
    """Raw .bin stream an EDF channel label belongs to."""
    lab = label.strip().lower()
    if lab == "tint":
        return "aux"
    if lab.startswith(("acc_", "gyro_", "magn_")):
        return "imu"
    if lab in ("pressure", "temperature"):
        return "depth"
    return "ephy"


@dataclass
class StreamQC:
    labels: list[str]
    row_bytes: int
    n_rows: int
    bad_rows: np.ndarray                      # bool per row: on a corrupted page
    bad_pages: int = 0
    pages: int = 0
    bitfixed: dict[str, int] = field(default_factory=dict)
    unresolved: dict[str, np.ndarray] = field(default_factory=dict)   # slow-channel outlier rows on kept pages

    def runs(self) -> list[tuple[int, int]]:
        """[start_row, end_row) of each contiguous masked span."""
        d = np.diff(np.r_[0, self.bad_rows.astype(np.int8), 0])
        return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def validate_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"settings.manitty_raw_page_qc is missing {missing}")


def _running_median(x: np.ndarray, win: int) -> np.ndarray:
    return median_filter(x.astype(np.float64), size=win, mode="nearest")


def _as_i16(u: np.ndarray) -> np.ndarray:
    u = u.astype(np.int64) & 0xFFFF
    return np.where(u >= 0x8000, u - 0x10000, u)


def _row_pages(n_rows: int, row_bytes: int, page_bytes: int) -> tuple[np.ndarray, np.ndarray]:
    """First and last page each row's bytes touch."""
    start = np.arange(n_rows, dtype=np.int64) * row_bytes
    return start // page_bytes, (start + row_bytes - 1) // page_bytes


def _spike_rows(x: np.ndarray, jump: int, back: int) -> np.ndarray:
    """Rows that jump by > jump and immediately return to within back of the previous value."""
    out = np.zeros(len(x), bool)
    if len(x) < 3:
        return out
    xi = x.astype(np.int64)
    a, b = np.diff(xi)[:-1], np.diff(xi)[1:]
    out[1:-1] = (np.abs(a) > jump) & (np.abs(b) > jump) & (np.sign(a) != np.sign(b)) & (np.abs(xi[2:] - xi[:-2]) < back)
    return out


def _fix_slow_flips(x: np.ndarray, keep: np.ndarray, win: int, tol: float,
                    fix_err: float) -> tuple[np.ndarray, int, np.ndarray]:
    """Repair 1-2-bit flips on a smooth channel, only on rows in `keep` (pages that are not masked).

    A word further than tol from the running median is replaced by its 1- or 2-bit XOR only when that
    lands within fix_err of the median (a real flip restores the original value, so the error is noise
    sized). Rows still further than tol are returned as unresolved (blanked downstream)."""
    xi = x.astype(np.int64)
    est = xi.astype(np.float64)
    est[~keep] = np.nan
    good = ~np.isnan(est)
    if not good.any():
        return x, 0, np.empty(0, np.int64)
    idx = np.where(good, np.arange(len(est)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(good))
    idx[:first] = first
    ref = _running_median(est[idx], win)
    bad = np.flatnonzero(keep & (np.abs(xi - ref) > tol))
    fixed = 0
    for masks in (_SINGLE, _DOUBLE):
        if len(bad) == 0:
            break
        cand = _as_i16((xi[bad, None] & 0xFFFF) ^ masks[None, :])
        err = np.abs(cand - ref[bad, None])
        j = np.argmin(err, axis=1)
        ok = err[np.arange(len(bad)), j] <= fix_err
        xi[bad[ok]] = cand[ok, j[ok]]
        fixed += int(ok.sum())
        bad = bad[~ok]
    return xi.astype(np.int16), fixed, bad


def run_page_qc(digital: dict[str, np.ndarray], cfg: dict) -> tuple[dict[str, np.ndarray], dict[str, StreamQC]]:
    """Detect corrupted pages and repair isolated flips.

    digital: EDF channel label -> int16 digital samples (every channel of the recording, file order).
    Returns (corrected digital per label, StreamQC per stream present).
    """
    validate_config(cfg)
    page = int(cfg["page_bytes"])
    win = int(cfg["slow_median_window"])
    tol = cfg["slow_tolerance_counts"]
    jump, back = int(cfg["spike_jump_counts"]), int(cfg["spike_return_counts"])
    by_stream: dict[str, list[str]] = {}
    for label in digital:
        by_stream.setdefault(stream_of(label), []).append(label)
    corrected = {k: np.asarray(v, dtype=np.int16).copy() for k, v in digital.items()}
    report: dict[str, StreamQC] = {}
    for stream, labels in by_stream.items():
        lengths = {len(corrected[lab]) for lab in labels}
        if len(lengths) != 1:
            raise ValueError(f"Manitty {stream} channels differ in length: {dict((l, len(corrected[l])) for l in labels)}")
        n = lengths.pop()
        row_bytes = 2 * len(labels)
        p0, p1 = _row_pages(n, row_bytes, page)
        n_pages = int(p1[-1]) + 1 if n else 0
        rows_per_page = np.bincount(p0, minlength=n_pages).astype(float)

        if stream == "ephy":
            hits = np.zeros(n_pages)
            for lab in labels:
                hits += np.bincount(p0, weights=_spike_rows(corrected[lab], jump, back).astype(float), minlength=n_pages)
            bad_page = hits / len(labels) > float(cfg["ephy_bad_page_spikes"])
        else:
            detectors = [lab for lab in labels if lab in tol]
            if not detectors:
                raise ValueError(f"settings.manitty_raw_page_qc.slow_tolerance_counts names no {stream} channel "
                                 f"(channels: {labels})")
            flagged = np.zeros(n, bool)
            for lab in detectors:
                x = corrected[lab]
                flagged |= np.abs(x.astype(np.float64) - _running_median(x, win)) > float(tol[lab])
            density = np.bincount(p0, weights=flagged.astype(float), minlength=n_pages) / np.maximum(rows_per_page, 1)
            bad_page = density > float(cfg["bad_page_fraction"])
        bad_rows = bad_page[p0] | bad_page[p1]
        keep = ~bad_rows

        qc = StreamQC(labels=labels, row_bytes=row_bytes, n_rows=n, bad_rows=bad_rows,
                      bad_pages=int(bad_page.sum()), pages=n_pages)
        for lab in labels:
            if lab in tol:
                corrected[lab], qc.bitfixed[lab], qc.unresolved[lab] = _fix_slow_flips(
                    corrected[lab], keep, win, float(tol[lab]), float(tol[lab]) * float(cfg["slow_fix_max_error_fraction"]))
        report[stream] = qc
    return corrected, report


def interpolate_short_gaps(values: np.ndarray, max_samples: int) -> np.ndarray:
    """Linear interpolation across interior NaN runs no longer than max_samples; longer runs stay NaN."""
    v = np.asarray(values, dtype=np.float64).copy()
    nan = np.isnan(v)
    if not nan.any() or nan.all():
        return v
    d = np.diff(np.r_[0, nan.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    idx = np.arange(len(v))
    good = ~nan
    filled = np.interp(idx, idx[good], v[good])
    for s, e in zip(starts, ends):
        if s > 0 and e < len(v) and (e - s) <= max_samples:
            v[s:e] = filled[s:e]
    return v
