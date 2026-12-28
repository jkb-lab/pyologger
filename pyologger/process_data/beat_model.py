"""A small, explainable beat classifier that learns from manual heartbeat review.

Each candidate R peak is described by five features computed from the raw ECG and its
neighbouring kept beats:

    corr      Pearson correlation of the +-0.1 s snippet with the beat template
    prom      peak height above the local (+-0.5 s) mean, in local standard deviations
    rr_prev   time since the previous kept beat / local median RR
    rr_next   time to the next kept beat / local median RR
    amp       peak height / median height of nearby kept beats

A logistic regression on these features is retrained from the reviewer's labels. Before
there are enough labels, a fixed heuristic score stands in for it. The model, template and
polarity are saved together so knowledge from one recording can seed another.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("corr", "prom", "rr_prev", "rr_next", "amp")
SNIP_HALF_S = 0.10      # template snippet half-width
LOCAL_HALF_S = 0.50     # local mean / std window half-width
NEIGHBOUR_WINDOW = 15   # kept beats on each side for local RR / amplitude medians
MIN_LABELS_PER_CLASS = 15
BATCH = 20_000
MODEL_VERSION = 1


@dataclass
class EcgArrays:
    """Full-resolution ECG as plain arrays: t = UTC epoch ns (sorted), y = samples."""
    t: np.ndarray
    y: np.ndarray
    fs: float

    def index_of(self, t_ns: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.t, t_ns)
        i = np.clip(i, 1, len(self.t) - 1)
        left_closer = (t_ns - self.t[i - 1]) <= (self.t[i] - t_ns)
        return np.where(left_closer, i - 1, i)


def _windows(y: np.ndarray, idx: np.ndarray, half: int) -> np.ndarray:
    offs = np.arange(-half, half + 1)
    w = np.clip(idx[:, None] + offs[None, :], 0, len(y) - 1)
    return y[w].astype(np.float64)


def local_height(ecg: EcgArrays, idx: np.ndarray, polarity: float) -> tuple[np.ndarray, np.ndarray]:
    """(polarity-adjusted height above the local mean, local std) at sample indices."""
    half = int(round(LOCAL_HALF_S * ecg.fs))
    height = np.empty(len(idx))
    std = np.empty(len(idx))
    for s in range(0, len(idx), BATCH):
        w = _windows(ecg.y, idx[s:s + BATCH], half)
        mu = w.mean(axis=1)
        height[s:s + BATCH] = polarity * (ecg.y[idx[s:s + BATCH]] - mu)
        std[s:s + BATCH] = w.std(axis=1)
    return height, np.maximum(std, 1e-9)


def snippets(ecg: EcgArrays, idx: np.ndarray, polarity: float) -> np.ndarray:
    """z-normalised, polarity-adjusted +-SNIP_HALF_S snippets centred on idx."""
    half = int(round(SNIP_HALF_S * ecg.fs))
    w = _windows(ecg.y, idx, half) * polarity
    w -= w.mean(axis=1, keepdims=True)
    w /= np.maximum(w.std(axis=1, keepdims=True), 1e-9)
    return w


def estimate_polarity(ecg: EcgArrays, beat_t: np.ndarray) -> float:
    return polarity_at(ecg, ecg.index_of(beat_t)) if len(beat_t) else 1.0


def polarity_at(ecg: EcgArrays, beat_idx: np.ndarray) -> float:
    """+1 if R peaks at these sample indices point up, else -1."""
    if len(beat_idx) == 0:
        return 1.0
    sample = beat_idx[np.linspace(0, len(beat_idx) - 1, min(1000, len(beat_idx))).astype(int)]
    h, _ = local_height(ecg, sample, 1.0)
    return 1.0 if np.nanmedian(h) >= 0 else -1.0


def build_template(ecg: EcgArrays, beat_t: np.ndarray, polarity: float) -> np.ndarray:
    return template_at(ecg, ecg.index_of(beat_t), polarity)


def template_at(ecg: EcgArrays, beat_idx: np.ndarray, polarity: float) -> np.ndarray:
    """Median z-normalised beat shape from (up to 2000 evenly spread) beats at these sample indices."""
    sample = beat_idx[np.linspace(0, len(beat_idx) - 1, min(2000, len(beat_idx))).astype(int)]
    sn = snippets(ecg, sample, polarity)
    tpl = np.median(sn[np.isfinite(sn).all(axis=1)], axis=0)    # beats next to blanked raw data are partial
    tpl -= tpl.mean()
    return tpl / max(tpl.std(), 1e-9)


def template_corr(ecg: EcgArrays, idx: np.ndarray, polarity: float, template: np.ndarray) -> np.ndarray:
    """Pearson correlation of each +-SNIP_HALF_S snippet at sample indices idx with the template."""
    out = np.empty(len(idx))
    for s in range(0, len(idx), BATCH):
        out[s:s + BATCH] = snippets(ecg, idx[s:s + BATCH], polarity) @ template / len(template)
    return out


def _rolling_median(values: np.ndarray, half: int) -> np.ndarray:
    return pd.Series(values).rolling(2 * half + 1, center=True, min_periods=1).median().to_numpy()


def features(ecg: EcgArrays, cand_t: np.ndarray, kept_t: np.ndarray, polarity: float,
             template: np.ndarray) -> np.ndarray:
    """Feature matrix (len(cand_t) x len(FEATURES)). A candidate that is itself a kept beat
    is measured against its neighbours, not itself."""
    cand_t = np.asarray(cand_t, np.int64)
    n = len(cand_t)
    out = np.zeros((n, len(FEATURES)))
    if n == 0:
        return out
    idx = ecg.index_of(cand_t)
    tpl = template if len(template) == 2 * int(round(SNIP_HALF_S * ecg.fs)) + 1 else np.interp(
        np.linspace(0, 1, 2 * int(round(SNIP_HALF_S * ecg.fs)) + 1), np.linspace(0, 1, len(template)), template)
    out[:, 0] = template_corr(ecg, idx, polarity, tpl)
    height, std = local_height(ecg, idx, polarity)
    out[:, 1] = height / std

    if len(kept_t) >= 3:
        rr = np.diff(kept_t) / 1e9
        rr_med_at_kept = _rolling_median(np.r_[rr[0], rr], NEIGHBOUR_WINDOW)
        kept_h, _ = local_height(ecg, ecg.index_of(kept_t), polarity)
        amp_med_at_kept = _rolling_median(kept_h, NEIGHBOUR_WINDOW)
        pos = np.searchsorted(kept_t, cand_t)
        near = np.clip(pos, 0, len(kept_t) - 1)
        rr_med = rr_med_at_kept[near]
        is_self = (pos < len(kept_t)) & (kept_t[np.minimum(pos, len(kept_t) - 1)] == cand_t)
        prev_i = pos - 1
        next_i = np.where(is_self, pos + 1, pos)
        prev_t = np.where(prev_i >= 0, kept_t[np.clip(prev_i, 0, None)], cand_t - (rr_med * 1e9).astype(np.int64))
        next_t = np.where(next_i < len(kept_t), kept_t[np.clip(next_i, None, len(kept_t) - 1)],
                          cand_t + (rr_med * 1e9).astype(np.int64))
        out[:, 2] = (cand_t - prev_t) / 1e9 / rr_med
        out[:, 3] = (next_t - cand_t) / 1e9 / rr_med
        out[:, 4] = height / np.maximum(amp_med_at_kept[near], 1e-9)
    else:
        out[:, 2:4] = 1.0
        out[:, 4] = 1.0
    out[:, 1:] = np.clip(out[:, 1:], -10, 10)
    return out


def heuristic_score(x: np.ndarray) -> np.ndarray:
    """0-1 plausibility before a model exists: template match, prominence and RR fit."""
    corr = np.clip(x[:, 0], 0, 1)
    prom = 1 - np.exp(-np.clip(x[:, 1], 0, None) / 3)
    rr_fit = np.exp(-np.abs(np.log(np.clip(x[:, 2], 0.05, 20))) * 2) * np.exp(-np.abs(np.log(np.clip(x[:, 3], 0.05, 20))))
    amp_fit = np.exp(-np.abs(np.log(np.clip(x[:, 4], 0.05, 20))))
    return corr * 0.4 + prom * 0.2 + rr_fit * 0.25 + amp_fit * 0.15


@dataclass
class BeatModel:
    polarity: float
    template: np.ndarray
    fs: float
    pipeline: object | None = None
    n_pos: int = 0
    n_neg: int = 0
    trained_on: list[str] = field(default_factory=list)
    cv_accuracy: float | None = None

    @property
    def trained(self) -> bool:
        return self.pipeline is not None

    def score(self, x: np.ndarray) -> np.ndarray:
        """Plausibility 0-1; NaN for candidates whose features touch blanked (NaN) ECG."""
        out = np.full(len(x), np.nan)
        ok = np.isfinite(x).all(axis=1) if len(x) else np.zeros(0, bool)
        if ok.any():
            out[ok] = heuristic_score(x[ok]) if self.pipeline is None else self.pipeline.predict_proba(x[ok])[:, 1]
        return out

    def fit(self, x: np.ndarray, y: np.ndarray, deployment_id: str) -> bool:
        """Retrain on labelled features; returns False (model unchanged) until both classes have enough labels."""
        ok = np.isfinite(x).all(axis=1)
        x, y = x[ok], y[ok]
        self.n_pos, self.n_neg = int(y.sum()), int((~y.astype(bool)).sum())
        if min(self.n_pos, self.n_neg) < MIN_LABELS_PER_CLASS:
            return False
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        pipe.fit(x, y.astype(int))
        self.pipeline = pipe
        self.cv_accuracy = float(pipe.score(x, y.astype(int)))
        if deployment_id not in self.trained_on:
            self.trained_on.append(deployment_id)
        return True

    def coefficients(self) -> dict[str, float]:
        if self.pipeline is None:
            return {}
        clf = self.pipeline[-1]
        return dict(zip(FEATURES, clf.coef_[0].round(2).tolist()))

    def save(self, path: str) -> None:
        joblib.dump({"version": MODEL_VERSION, "features": FEATURES, "snip_half_s": SNIP_HALF_S,
                     "local_half_s": LOCAL_HALF_S, "polarity": self.polarity, "template": self.template,
                     "fs": self.fs, "pipeline": self.pipeline, "n_pos": self.n_pos, "n_neg": self.n_neg,
                     "trained_on": self.trained_on, "cv_accuracy": self.cv_accuracy,
                     "saved_at": datetime.now().isoformat(timespec="seconds")}, path)

    @classmethod
    def load(cls, path: str) -> "BeatModel":
        d = joblib.load(path)
        if d["version"] != MODEL_VERSION or tuple(d["features"]) != FEATURES:
            raise ValueError(f"{path}: model version/features {d['version']}/{d['features']} do not match this code")
        return cls(polarity=d["polarity"], template=np.asarray(d["template"]), fs=d["fs"],
                   pipeline=d["pipeline"], n_pos=d["n_pos"], n_neg=d["n_neg"],
                   trained_on=list(d["trained_on"]), cv_accuracy=d["cv_accuracy"])


def candidate_peaks(ecg: EcgArrays, t0: int, t1: int, polarity: float, min_distance_s: float) -> np.ndarray:
    """Local maxima of the polarity-adjusted ECG in [t0, t1] (UTC ns), at least min_distance_s apart."""
    i0, i1 = np.searchsorted(ecg.t, [t0, t1])
    if i1 - i0 < 5:
        return np.empty(0, np.int64)
    seg = ecg.y[i0:i1].astype(np.float64) * polarity
    if not np.isfinite(seg).any():
        return np.empty(0, np.int64)
    k = max(int(round(LOCAL_HALF_S * ecg.fs)), 1)
    base = pd.Series(seg).rolling(2 * k + 1, center=True, min_periods=1).mean().to_numpy()
    v = seg - base
    v[~np.isfinite(v)] = np.nanmin(v)                         # blanked raw ECG can never hold a peak
    peaks, _ = find_peaks(v, distance=max(int(min_distance_s * ecg.fs), 1), prominence=np.nanstd(seg - base) * 0.5)
    return ecg.t[i0 + peaks]


def best_peak_near(model: BeatModel, ecg: EcgArrays, t_click: int, kept_t: np.ndarray,
                   radius_s: float) -> tuple[int, float]:
    """Pick the most plausible R peak within +-radius of a click: model score minus a small distance penalty."""
    radius = int(radius_s * 1e9)
    cands = candidate_peaks(ecg, t_click - radius, t_click + radius, model.polarity, 0.04)
    if len(cands) == 0:
        i = ecg.index_of(np.array([t_click]))[0]
        return int(ecg.t[i]), float("nan")
    others = kept_t[np.abs(kept_t - t_click) > radius] if len(kept_t) else kept_t
    x = features(ecg, cands, others, model.polarity, model.template)
    score = model.score(x) - 0.15 * np.abs(cands - t_click) / radius
    if not np.isfinite(score).any():
        return int(cands[int(np.argmin(np.abs(cands - t_click)))]), float("nan")
    j = int(np.nanargmax(score))
    return int(cands[j]), float(model.score(x[j:j + 1])[0])
