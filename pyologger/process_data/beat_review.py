"""Manual heartbeat review: the beat table behind dash/hr_review/hr_review_app.py.

Step 05 writes auto beats into ``data_pkl.event_data`` as point events:

    heartbeat_auto_detect_accepted   detector beat kept by cleanup
    heartbeat_auto_detect_suggested  beat added by the missed-beat fill, kept
    heartbeat_auto_detect_rejected   rejected by the detector or by cleanup

Manual review adds a layer on top that step 05 never removes:

    heartbeat_manual_ok        beat confirmed or added by hand
    heartbeat_manual_reject    beat removed by hand
    heartbeat_manual_reviewed  state event (with duration): span that has been reviewed

A beat's final status is: manual mark if present, else auto status (accepted/suggested = kept).
When a review is saved, every kept beat inside a reviewed span is written as heartbeat_manual_ok,
so step 05's ``manually_derived_hr`` is the heart rate over reviewed data only.

The same layer is mirrored into ``01_raw-data/{deployment}_01_GUI_Notes.xlsx`` (the file mini-dash
writes and ``DataReader.import_notes`` re-attaches in step 00), so a review survives regenerating
data.pkl. Rows written by the review carry ``short_description`` "HR review: <what changed>" and
``long_description`` "edited <wall-clock time>"; that is the change list the app shows.
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyologger.utils.time_manager import process_datetime

AUTO_KEYS = {
    "heartbeat_auto_detect_accepted": "accepted",
    "heartbeat_auto_detect_suggested": "suggested",
    "heartbeat_auto_detect_rejected": "rejected",
}
# A time present under several auto keys keeps the strongest status.
AUTO_PRIORITY = {"accepted": 0, "suggested": 1, "rejected": 2}
MANUAL_OK = "heartbeat_manual_ok"
MANUAL_REJECT = "heartbeat_manual_reject"
REVIEWED = "heartbeat_manual_reviewed"
UNUSABLE = "heartbeat_manual_unusable"   # state events: ECG where HR cannot be scored confidently (set by the reviewer)
MANUAL_KEYS = (MANUAL_OK, MANUAL_REJECT, REVIEWED, UNUSABLE)
KEPT_AUTO = ("accepted", "suggested")

# Manual marks within this distance of an auto beat belong to that beat (step 05 snaps manual
# beats to the ECG with a 0.15 s ladder; R peaks are >= 0.3 s apart under the 200 bpm cap).
MATCH_TOL_NS = int(0.06e9)

FLAG_TYPES = {
    "rejected": "auto-rejected beats",
    "rr_jump": "RR jump",
    "hr_high": "HR > max",
    "long_rr": "long RR (possible missed beat)",
    "qc_unusable": "ECG QC unusable",
    "model_doubt": "model doubts a kept beat",
    "model_missed": "model sees a missed beat",
}


def utc_ns(dt: pd.Series) -> np.ndarray:
    """UTC epoch nanoseconds of a tz-aware datetime series, whatever its stored resolution."""
    return dt.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def _event_times_ns(ev: pd.DataFrame, key: str) -> np.ndarray:
    """UTC epoch ns of every event with ``key`` (datetime is tz-aware)."""
    dt = ev.loc[ev["key"] == key, "datetime"]
    return utc_ns(dt) if len(dt) else np.empty(0, np.int64)


def build_beat_table(event_data: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate beat: t (UTC ns), auto ('' for manual-only beats), manual ('', 'ok', 'reject')."""
    parts = []
    for key, status in AUTO_KEYS.items():
        t = _event_times_ns(event_data, key)
        parts.append(pd.DataFrame({"t": t, "auto": status}))
    auto = pd.concat(parts, ignore_index=True)
    auto["prio"] = auto["auto"].map(AUTO_PRIORITY)
    auto = auto.sort_values(["t", "prio"]).drop_duplicates("t").drop(columns="prio")
    auto = auto.sort_values("t").reset_index(drop=True)
    auto["manual"] = ""

    manual = pd.concat([
        pd.DataFrame({"t": _event_times_ns(event_data, MANUAL_OK), "mark": "ok"}),
        pd.DataFrame({"t": _event_times_ns(event_data, MANUAL_REJECT), "mark": "reject"}),
    ], ignore_index=True).sort_values("t").reset_index(drop=True)

    beats = auto
    if len(manual):
        # Match on row positions: a time column with NaN (unmatched marks) becomes float64, which
        # cannot hold epoch nanoseconds exactly.
        if len(auto):
            m = pd.merge_asof(manual, auto[["t"]].assign(pos=np.arange(len(auto))), on="t",
                              direction="nearest", tolerance=MATCH_TOL_NS)
        else:
            m = manual.assign(pos=np.nan)
        # One mark per auto beat: the nearest wins. A nudged beat is saved as a reject at the auto beat's
        # exact time plus an ok a few ms away; both fall inside MATCH_TOL_NS, so the ok must stay its own beat.
        if m["pos"].notna().any():
            pos_t = auto["t"].to_numpy()[m["pos"].fillna(0).astype(int).to_numpy()]
            m["dist"] = np.where(m["pos"].notna(), np.abs(m["t"].to_numpy() - pos_t), np.inf)
            loser = m.sort_values("dist", kind="stable").duplicated("pos", keep="first") & m["pos"].notna()
            m.loc[loser[loser].index, "pos"] = np.nan
        matched = m.dropna(subset=["pos"])
        beats.loc[matched["pos"].astype(int).to_numpy(), "manual"] = matched["mark"].to_numpy()
        extra = m[m["pos"].isna()]
        if len(extra):
            beats = pd.concat([beats, pd.DataFrame({"t": extra["t"].to_numpy(), "auto": "",
                                                     "manual": extra["mark"].to_numpy()})], ignore_index=True)
    beats = beats.sort_values("t").reset_index(drop=True)
    beats["t"] = beats["t"].astype("int64")
    return beats


def kept_mask(beats: pd.DataFrame) -> np.ndarray:
    manual = beats["manual"].to_numpy()
    auto_kept = beats["auto"].isin(KEPT_AUTO).to_numpy()
    return (manual == "ok") | ((manual == "") & auto_kept)


def reviewed_spans_from_events(event_data: pd.DataFrame) -> list[tuple[int, int]]:
    return spans_from_events(event_data, REVIEWED)


def spans_from_events(event_data: pd.DataFrame, key: str) -> list[tuple[int, int]]:
    """Merged (start, end) UTC-ns spans of the state events with ``key``."""
    rows = event_data[event_data["key"] == key]
    if rows.empty:
        return []
    start = utc_ns(rows["datetime"])
    end = start + (rows["duration"].to_numpy(dtype=float) * 1e9).astype(np.int64)
    return merge_spans(list(zip(start.tolist(), end.tolist())))


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted((int(a), int(b)) for a, b in spans if b > a):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def in_spans(t: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    if not spans:
        return np.zeros(len(t), bool)
    starts = np.array([s for s, _ in spans], np.int64)
    ends = np.array([e for _, e in spans], np.int64)
    i = np.searchsorted(starts, t, side="right") - 1
    ok = i >= 0
    out = np.zeros(len(t), bool)
    out[ok] = t[ok] <= ends[i[ok]]
    return out


def instantaneous_hr(beat_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(time of each beat after the first, HR in bpm from the preceding RR)."""
    if len(beat_t) < 2:
        return np.empty(0, np.int64), np.empty(0)
    rr = np.diff(beat_t) / 1e9
    return beat_t[1:], 60.0 / rr


def manual_hr(kept_t: np.ndarray, manual_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HR (bpm) from RR intervals whose two ends are both manually kept beats, i.e. stretches that have been
    verified; ``kept_t`` are all kept beats (sorted) and ``manual_ok`` flags the manual ones. A kept beat
    that is not yet manual breaks the chain: one NaN is returned at each break so a plotted line splits."""
    if len(kept_t) < 2:
        return np.empty(0, np.int64), np.empty(0)
    both = manual_ok[1:] & manual_ok[:-1]
    hr = np.where(both, 60.0 / (np.diff(kept_t) / 1e9), np.nan)
    keep = both | (~both & np.r_[False, both[:-1]])
    return kept_t[1:][keep], hr[keep]


@dataclass(frozen=True)
class FlagSettings:
    rr_jump_frac: float
    max_hr_bpm: float
    long_rr_factor: float
    cluster_sec: float


def compute_flags(beats: pd.DataFrame, qc_unusable: list[tuple[int, int]], settings: FlagSettings,
                  extra: list[tuple[int, int, str]], raw_gaps: list[tuple[int, int]]) -> pd.DataFrame:
    """Suspicious spots, clustered: columns start, end (UTC ns), types (sorted tuple of FLAG_TYPES keys).
    ``extra`` holds (start, end, type) points from elsewhere, e.g. the beat model. Points overlapping a
    ``raw_gaps`` span (blanked raw ECG) are dropped: there is nothing to review there, and the beats on
    either side of a gap would otherwise always look like a missed beat."""
    kept_t = beats.loc[kept_mask(beats), "t"].to_numpy()
    pts: list[tuple[int, int, str]] = []
    rej = beats.loc[(beats["auto"] == "rejected") & (beats["manual"] == ""), "t"].to_numpy()
    pts += [(t, t, "rejected") for t in rej.tolist()]
    if len(kept_t) >= 3:
        rr = np.diff(kept_t) / 1e9
        jump = np.abs(rr[1:] / rr[:-1] - 1.0) > settings.rr_jump_frac
        pts += [(kept_t[i], kept_t[i + 2], "rr_jump") for i in np.flatnonzero(jump).tolist()]
        high = 60.0 / rr > settings.max_hr_bpm
        pts += [(kept_t[i], kept_t[i + 1], "hr_high") for i in np.flatnonzero(high).tolist()]
        local = pd.Series(rr).rolling(9, center=True, min_periods=3).median().to_numpy()
        long_ = rr > settings.long_rr_factor * local
        pts += [(kept_t[i], kept_t[i + 1], "long_rr") for i in np.flatnonzero(long_).tolist()]
    pts += [(s, e, "qc_unusable") for s, e in qc_unusable]
    pts += list(extra)
    if raw_gaps and pts:
        g0 = np.array([s for s, _ in raw_gaps], np.int64); g1 = np.array([e for _, e in raw_gaps], np.int64)
        p0 = np.array([p[0] for p in pts], np.int64); p1 = np.array([p[1] for p in pts], np.int64)
        j = np.searchsorted(g0, p1, side="right") - 1          # last gap starting at or before the point's end
        hit = (j >= 0) & (g1[np.clip(j, 0, None)] >= p0)
        pts = [p for p, h in zip(pts, hit) if not h]
    if not pts:
        return pd.DataFrame({"start": pd.Series(dtype="int64"), "end": pd.Series(dtype="int64"),
                             "types": pd.Series(dtype=object)})
    df = pd.DataFrame(pts, columns=["start", "end", "type"]).sort_values("start").reset_index(drop=True)
    gap = int(settings.cluster_sec * 1e9)
    run_end = df["end"].cummax().shift(fill_value=df["start"].iloc[0] - gap - 1)
    group = (df["start"] > run_end + gap).cumsum()
    flags = df.groupby(group).agg(start=("start", "min"), end=("end", "max"),
                                  types=("type", lambda s: tuple(sorted(set(s)))))
    return flags.reset_index(drop=True)


def raw_gap_spans(event_data: pd.DataFrame) -> list[tuple[int, int]]:
    """Spans of raw ECG blanked at import (QC_raw_corrupt_ephy, corrupted logger pages)."""
    rows = event_data[event_data["key"] == "QC_raw_corrupt_ephy"]
    start = utc_ns(rows["datetime"])
    end = start + (rows["duration"].to_numpy(dtype=float) * 1e9).astype(np.int64)
    return merge_spans(list(zip(start.tolist(), end.tolist())))


def qc_unusable_spans(event_data: pd.DataFrame) -> list[tuple[int, int]]:
    rows = event_data[event_data["key"] == "QC_unusable_ecg"]
    start = utc_ns(rows["datetime"])
    end = start + (rows["duration"].to_numpy(dtype=float) * 1e9).astype(np.int64)
    return merge_spans(list(zip(start.tolist(), end.tolist())))


def _point_rows(t_ns: np.ndarray, key: str, desc: str, tz: str) -> pd.DataFrame:
    dt = pd.to_datetime(t_ns, utc=True).tz_convert(tz)
    return pd.DataFrame({
        "type": "point", "key": key, "value": np.nan, "duration": 0.0,
        "short_description": desc, "long_description": np.nan,
        "datetime": dt, "datetime_utc": dt.tz_convert("UTC"),
        "datetimenum_utc": np.nan, "time_unix_ms": pd.array(t_ns // 1_000_000, dtype="Int64"),
        "note": np.nan, "date": dt.strftime("%Y-%m-%d"), "time": dt.strftime("%H:%M:%S.%f").str[:-3],
    })


def _span_rows(spans: list[tuple[int, int]], key: str, desc: list[str], tz: str, rows_fn) -> pd.DataFrame:
    start = np.array([a for a, _ in spans], np.int64)
    out = rows_fn(start, key, desc)
    out["type"] = "state"
    out["duration"] = [(b - a) / 1e9 for a, b in spans]
    return out


def manual_event_rows(beats: pd.DataFrame, reviewed: list[tuple[int, int]], tz: str, *,
                      unusable: list[tuple[int, int]]) -> pd.DataFrame:
    """The complete manual layer (heartbeat_manual_ok / _reject / _reviewed / _unusable) for event_data."""
    t = beats["t"].to_numpy()
    kept = kept_mask(beats)
    ok = kept & ((beats["manual"].to_numpy() == "ok") | in_spans(t, reviewed))
    reject = beats["manual"].to_numpy() == "reject"
    rows = [
        _point_rows(t[ok], MANUAL_OK, "heartbeat confirmed in manual review", tz),
        _point_rows(t[reject], MANUAL_REJECT, "heartbeat rejected in manual review", tz),
    ]
    for spans, key, desc in ((reviewed, REVIEWED, "ECG span reviewed for heartbeats"),
                             (unusable, UNUSABLE, "ECG unusable for heart rate (manual review)")):
        if spans:
            rows.append(_span_rows(spans, key, desc, tz, lambda st, k, d: _point_rows(st, k, d, tz)))
    return pd.concat(rows, ignore_index=True)


def replace_manual_events(event_data: pd.DataFrame, beats: pd.DataFrame,
                          reviewed: list[tuple[int, int]], tz: str, *,
                          unusable: list[tuple[int, int]]) -> pd.DataFrame:
    """event_data with its manual heartbeat layer replaced by the current review state."""
    kept_rows = event_data[~event_data["key"].isin(MANUAL_KEYS)]
    new = manual_event_rows(beats, reviewed, tz, unusable=unusable)
    new = new.reindex(columns=kept_rows.columns.union(new.columns, sort=False))
    out = pd.concat([kept_rows, new], ignore_index=True)
    return out.sort_values("datetime", kind="stable").reset_index(drop=True)


# ── edit operations (each returns the new table and an undo op for revert()) ─────────────────

def find_beat(beats: pd.DataFrame, t: int, tol_ns: int) -> int | None:
    """Row position of the beat nearest t, or None if none lies within tol_ns."""
    bt = beats["t"].to_numpy()
    if len(bt) == 0:
        return None
    i = int(np.clip(np.searchsorted(bt, t), 1, max(len(bt) - 1, 1))) if len(bt) > 1 else 0
    j = i - 1 if i > 0 and abs(bt[i - 1] - t) <= abs(bt[i] - t) else i
    return j if abs(int(bt[j]) - t) <= tol_ns else None


def mark_beat(beats: pd.DataFrame, i: int, kept: bool) -> tuple[pd.DataFrame, tuple]:
    """Keep / remove the beat at row i. Removing a manual-only beat drops the row."""
    row = beats.iloc[i].to_dict()
    if not kept and row["auto"] == "":
        return beats.drop(index=beats.index[i]).reset_index(drop=True), ("row", row)
    beats.loc[beats.index[i], "manual"] = "ok" if kept else "reject"
    return beats, ("row", row)


def add_beat(beats: pd.DataFrame, t: int) -> tuple[pd.DataFrame, tuple]:
    """Insert a manual beat at t (UTC ns); the caller has checked no beat is already there."""
    i = int(np.searchsorted(beats["t"].to_numpy(), t))
    new = pd.DataFrame({"t": np.array([t], np.int64), "auto": [""], "manual": ["ok"]})
    out = pd.concat([beats.iloc[:i], new, beats.iloc[i:]], ignore_index=True)
    return out, ("added", int(t))


def revert(beats: pd.DataFrame, op: tuple) -> pd.DataFrame:
    """Undo one op from mark_beat / add_beat."""
    kind, payload = op
    if kind == "added":
        return beats[beats["t"] != payload].reset_index(drop=True)
    hit = beats["t"].to_numpy() == payload["t"]
    if hit.any():
        beats.loc[hit, "manual"] = payload["manual"]
        return beats
    out, _ = add_beat(beats, payload["t"])
    out.loc[out["t"] == payload["t"], ["auto", "manual"]] = [payload["auto"], payload["manual"]]
    return out


# ── durable copy of the manual layer: 01_raw-data/{deployment}_01_GUI_Notes.xlsx ─────────────

NOTES_SUBFOLDER = "01_raw-data"   # = DataReader data_subfolder in workflows/00_load_data.py
NOTE_PREFIX = "HR review: "
EDITED_PREFIX = "edited "
GUI_NOTE_COLUMNS = ["date", "time", "type", "key", "value", "duration", "short_description",
                    "long_description", "deleted"]
EXCEL_MAX_ROWS = 1_048_575


def gui_notes_path(deployment_dir: pathlib.Path, deployment_id: str) -> pathlib.Path:
    return pathlib.Path(deployment_dir) / NOTES_SUBFOLDER / f"{deployment_id}_01_GUI_Notes.xlsx"


def hand_notes_path(deployment_dir: pathlib.Path, deployment_id: str) -> pathlib.Path:
    return pathlib.Path(deployment_dir) / NOTES_SUBFOLDER / f"{deployment_id}_00_Notes.xlsx"


def read_note_times(path: pathlib.Path, tz: str) -> pd.DataFrame:
    """Rows of a notes xlsx with parsed tz-aware 'datetime' and 't' (UTC ns), as step 00 parses them."""
    df, _ = process_datetime(pd.read_excel(path), time_zone=tz)
    df["t"] = utc_ns(df["datetime"])
    return df


def read_change_notes(path: pathlib.Path, tz: str) -> pd.DataFrame:
    """The review's change list from a GUI notes file: columns t (UTC ns), what, at."""
    empty = pd.DataFrame({"t": pd.Series(dtype="int64"), "what": pd.Series(dtype=str), "at": pd.Series(dtype=str)})
    if not path.exists():
        return empty
    df = read_note_times(path, tz)
    if "deleted" in df.columns:
        df = df[~df["deleted"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])]
    long_ = df["long_description"].astype(str) if "long_description" in df.columns else pd.Series("", index=df.index)
    m = (df["key"].isin([MANUAL_OK, MANUAL_REJECT]) & df["short_description"].astype(str).str.startswith(NOTE_PREFIX)
         & long_.str.startswith(EDITED_PREFIX))
    if not m.any():
        return empty
    return pd.DataFrame({"t": df.loc[m, "t"].to_numpy(np.int64),
                         "what": df.loc[m, "short_description"].str[len(NOTE_PREFIX):].to_numpy(),
                         "at": long_[m].str[len(EDITED_PREFIX):].to_numpy()})


def attach_notes(beat_t: np.ndarray, raw: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Map change notes onto beat times (notes round-trip through Excel at microsecond precision)."""
    out: dict[int, tuple[str, str]] = {}
    if len(beat_t) == 0:
        return out
    for t, what, at in raw[["t", "what", "at"]].itertuples(index=False):
        i = int(np.clip(np.searchsorted(beat_t, t), 1, len(beat_t) - 1)) if len(beat_t) > 1 else 0
        j = i - 1 if i > 0 and abs(beat_t[i - 1] - t) <= abs(beat_t[i] - t) else i
        if abs(int(beat_t[j]) - int(t)) <= MATCH_TOL_NS:
            out[int(beat_t[j])] = (str(what), str(at))
    return out


def _note_rows(t_ns: np.ndarray, key: str, short: list[str], long_: list, tz: str, deleted: bool) -> pd.DataFrame:
    dt = pd.to_datetime(np.asarray(t_ns, np.int64), utc=True).tz_convert(tz)
    return pd.DataFrame({
        "date": dt.strftime("%Y-%m-%d"), "time": dt.strftime("%H:%M:%S.%f"), "type": "point", "key": key,
        "value": np.nan, "duration": 0.0, "short_description": short, "long_description": long_,
        "deleted": deleted,
    }, columns=GUI_NOTE_COLUMNS)


def nearest_dist(ref_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    """|x - nearest element of ref_sorted| (inf where ref is empty)."""
    if len(ref_sorted) == 0:
        return np.full(len(x), np.inf)
    j = np.searchsorted(ref_sorted, x)
    right = ref_sorted[np.minimum(j, len(ref_sorted) - 1)]
    left = ref_sorted[np.maximum(j - 1, 0)]
    return np.minimum(np.abs(right - x), np.abs(left - x)).astype(float)


def gui_note_rows(beats: pd.DataFrame, reviewed: list[tuple[int, int]], notes: dict[int, tuple[str, str]],
                  tz: str, hand: pd.DataFrame | None, *, unusable: list[tuple[int, int]]) -> pd.DataFrame:
    """The manual layer as GUI-notes rows that reproduce it after a step-00 reprocess.

    ``hand`` holds the heartbeat_manual_* rows of the hand-written 00_Notes.xlsx (columns key, t), which
    step 00 imports too: a hand row the layer still has (same key within MATCH_TOL_NS) is not repeated,
    and one the review removed or replaced gets a deleted=True row so the reprocess drops it.
    """
    t = beats["t"].to_numpy()
    kept = kept_mask(beats)
    manual = beats["manual"].to_numpy()
    layer = {MANUAL_OK: t[kept & ((manual == "ok") | in_spans(t, reviewed))], MANUAL_REJECT: t[manual == "reject"]}
    frames = []
    for key, times in layer.items():
        if hand is not None:
            times = times[nearest_dist(np.sort(hand.loc[hand["key"] == key, "t"].to_numpy(np.int64)), times) > MATCH_TOL_NS]
        default = "removed" if key == MANUAL_REJECT else "confirmed"
        short = [NOTE_PREFIX + notes[x][0] if x in notes else NOTE_PREFIX + default for x in times.tolist()]
        long_ = [EDITED_PREFIX + notes[x][1] if x in notes else np.nan for x in times.tolist()]
        frames.append(_note_rows(times, key, short, long_, tz, False))
    if hand is not None and len(hand):
        for key, times in layer.items():
            h = hand[hand["key"] == key]
            if not len(h):
                continue
            ht = h["t"].to_numpy(np.int64)
            gone = ht[nearest_dist(times, ht) > MATCH_TOL_NS]
            frames.append(_note_rows(gone, key, [NOTE_PREFIX + "superseded 00_Notes beat"] * len(gone),
                                     [np.nan] * len(gone), tz, True))
    for spans, key, what in ((reviewed, REVIEWED, "reviewed span"), (unusable, UNUSABLE, "ECG unusable")):
        if spans:
            frames.append(_span_rows(spans, key, [], tz, lambda st, k, d: _note_rows(
                st, k, [NOTE_PREFIX + what] * len(st), [np.nan] * len(st), tz, False)))
    return pd.concat(frames, ignore_index=True)


def write_gui_notes(path: pathlib.Path, rows: pd.DataFrame) -> int:
    """Replace the heartbeat_manual_* rows of the GUI notes file with ``rows``; other rows (e.g. mini-dash
    edits of other keys) are kept. Written to a temp file first. Returns the total row count."""
    if path.exists():
        prior = pd.read_excel(path)
        out = pd.concat([prior[~prior["key"].isin(MANUAL_KEYS)], rows], ignore_index=True)
    else:
        out = rows
    if len(out) > EXCEL_MAX_ROWS:
        raise ValueError(f"{path.name}: {len(out):,} rows exceed the Excel sheet limit ({EXCEL_MAX_ROWS:,})")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.xlsx")
    out.to_excel(tmp, index=False)
    os.replace(tmp, path)
    return len(out)


def manual_events_from_notes(deployment_dir: pathlib.Path, deployment_id: str, tz: str) -> pd.DataFrame:
    """The heartbeat_manual_* events exactly as a step-00 reprocess would import them: the hand-written
    00_Notes plus the review's 01_GUI_Notes, with deleted=True rows applied (DataReader.import_notes)."""
    from types import SimpleNamespace
    from pyologger.load_data.datareader import DataReader
    reader = SimpleNamespace(deployment_info={"Time Zone": tz}, deployment_id=deployment_id,
                             data_folder=str(pathlib.Path(deployment_dir) / NOTES_SUBFOLDER))
    ev = DataReader.import_notes(reader)   # uses only these three attributes
    return ev[ev["key"].isin(MANUAL_KEYS)].reset_index(drop=True)


STRAY_RR_FACTOR = 1.5     # two manual beats this close (x local manual RR) have no room for another real beat
STRAY_RR_WINDOW = 9       # manual RRs in the rolling median


def stray_auto_beats(beats: pd.DataFrame, reviewed: list[tuple[int, int]], min_rr_ns: int) -> np.ndarray:
    """Row positions of kept auto beats that a re-run of step 05 put into already-checked ECG:

    1. unmarked, inside a reviewed span (where every wanted beat is manual);
    2. unmarked, strictly between two consecutive manual beats that are one beat interval apart
       (<= STRAY_RR_FACTOR x the local median manual RR), where a further beat can only be a double count;
    3. any auto beat closer than ``min_rr_ns`` (the hard HR limit) to a beat the reviewer placed (manual-only),
       even if it carries a manual mark: a moved re-detection that inherited the old beat's confirmation.
    """
    t = beats["t"].to_numpy()
    kept = kept_mask(beats)
    manual = beats["manual"].to_numpy()
    placed = np.sort(t[kept & (beats["auto"].to_numpy() == "")])
    near_placed = (beats["auto"].to_numpy() != "") & kept & (nearest_dist(placed, t) < min_rr_ns)
    unmarked = kept & (manual == "")
    stray = unmarked & in_spans(t, reviewed)
    m = np.sort(t[beats["manual"].to_numpy() == "ok"])
    if len(m) >= 3:
        rr = np.diff(m)
        local = pd.Series(rr).rolling(STRAY_RR_WINDOW, center=True, min_periods=3).median().to_numpy()
        tight = rr <= STRAY_RR_FACTOR * local
        spans = [(int(m[i]) + MATCH_TOL_NS, int(m[i + 1]) - MATCH_TOL_NS) for i in np.flatnonzero(tight)]
        spans = [(a, b) for a, b in spans if b > a]
        stray |= unmarked & in_spans(t, spans)
    return np.flatnonzero(stray | near_placed)
