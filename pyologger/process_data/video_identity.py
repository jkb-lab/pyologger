"""Individual identity from coloured marks on tracked animals (video-analysis step V4).

Input: the V3 detections table (box + clip-local track_id per sampled frame) and a dataset-specific constraints file
(organisms, mark colour prototypes, max animals per clip). Steps:

1. ``find_marks``        per box, candidate blobs = colourful pixels OR pixels much brighter than the local plumage,
                         below the head, mostly ringed by dark feathers (rejects snow, belly edges, ear patches); each
                         blob's mean CIELAB colour is matched to the organisms' mark prototypes (per-axis tolerance).
                         A blob inside several overlapping boxes goes to the front-most box (lowest bottom edge).
                         Organisms whose mark is not separable on video (``mark_lab: null``) get no mark hits.
2. ``cap_animals``       per frame keep at most ``max_animals`` tracked boxes (highest scores).
3. ``link_tracks``       join tracks into chains, only between boxes with the same posture (``posture_descriptor``:
                         dark-plumage silhouette on a 12x24 grid + box aspect ratio; silhouette IoU >= posture_min_iou
                         and aspect within posture_aspect_tol). (a) Camera jumps: tracks that end and tracks that start
                         within ``link_max_gap_s`` are matched under ONE shared image shift (the camera moved, the group
                         did not), found by consensus over all end/start pairs, then Hungarian matching. (b) Re-entry: a
                         bird panned out of view and back in within ``reentry_max_gap_s`` is joined to its earlier track
                         only if its posture has not changed, and only when no other candidate is within
                         ``reentry_margin`` silhouette IoU of the best match (otherwise it stays a new chain).
4. ``assign_identities`` per box, evidence for organism o = sum over o's mark sightings on the same chain of
                         exp(-|dt| / evidence_tau_s), for sightings within evidence_hold_s (an organism needs
                         >= min_mark_frames sightings on a chain to count there). Because evidence is local in time, an
                         ID swap inside the tracker is corrected by the next sighting. Each frame is solved as an
                         assignment (one organism per box, one box per organism); a box is named when its winning
                         organism holds >= min_share of its evidence. Elimination: in a frame with ``max_animals`` boxes
                         where all but one are named (distinct), the last box is the remaining organism; those frames
                         become ``inferred`` sightings (if >= min_inferred_frames on a chain) and are propagated along
                         the chain the same way, then the frame assignment is solved again.

id_source per box: ``mark`` (named from mark evidence), ``inferred`` (by elimination), or '' (unknown).
CIELAB here is OpenCV 8-bit Lab with a, b centred on 0 (L 0-255, a/b about -128..127). Mark-finder pixel sizes are given
for 720-px-high video and scale with frame height (REFERENCE_HEIGHT_PX).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

from pyologger.process_data.pose_vector import open_video, start_time_from_filename
from pyologger.process_data.video_detect_track import UNTRACKED_BGR, render_box_overlay

UNKNOWN_CHAIN_BGR = (110, 110, 110)
REFERENCE_HEIGHT_PX = 720          # mark_finder pixel sizes are for this frame height
POSTURE_GRID = (12, 24)            # (w, h) of the posture silhouette


@dataclass(frozen=True)
class Organism:
    organism_id: str
    name: str
    lab: np.ndarray | None   # mark colour prototype (L, a, b); None = mark not separable on video
    tol: np.ndarray | None   # per-axis tolerance (L, a, b)
    display_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class IdentityConstraints:
    max_animals: int
    organisms: list[Organism]
    blob: dict               # mark-finder thresholds (see constraints file)
    link_max_gap_s: float
    link_offset_tol: float
    posture_min_iou: float
    posture_aspect_tol: float
    reentry_max_gap_s: float
    reentry_margin: float
    min_mark_frames: int
    evidence_tau_s: float
    evidence_hold_s: float
    min_share: float
    min_inferred_frames: int


def _hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def load_constraints(path: str | Path) -> IdentityConstraints:
    c = yaml.safe_load(Path(path).read_text())
    orgs = []
    for oid, o in c["organisms"].items():
        if (o["mark_lab"] is None) != (o["mark_lab_tol"] is None):
            raise ValueError(f"{path}: {oid} needs both mark_lab and mark_lab_tol, or both null")
        lab = None if o["mark_lab"] is None else np.array(o["mark_lab"], float)
        tol = None if o["mark_lab_tol"] is None else np.array(o["mark_lab_tol"], float)
        orgs.append(Organism(oid, o["name"], lab, tol, _hex_to_bgr(o["display_color"])))
    if len(orgs) > c["max_animals"]:
        raise ValueError(f"{path}: {len(orgs)} organisms but max_animals = {c['max_animals']}")
    a = c["assignment"]
    return IdentityConstraints(c["max_animals"], orgs, c["mark_finder"], a["link_max_gap_s"], a["link_offset_tol"],
                               a["posture_min_iou"], a["posture_aspect_tol"], a["reentry_max_gap_s"],
                               a["reentry_margin"], a["min_mark_frames"], a["evidence_tau_s"], a["evidence_hold_s"], a["min_share"],
                               a["min_inferred_frames"])


def classify_lab(lab: np.ndarray, organisms: list[Organism]) -> tuple[int, float]:
    """Index of the best-matching organism and its normalised distance (max over axes of |diff| / tol); -1 if none
    is within tolerance. Organisms without a mark prototype never match."""
    d = np.array([np.inf if o.lab is None else np.max(np.abs(lab - o.lab) / o.tol) for o in organisms])
    k = int(np.argmin(d))
    return (k, float(d[k])) if d[k] <= 1 else (-1, float(d[k]))


def find_marks(frame_bgr: np.ndarray, boxes: np.ndarray, organisms: list[Organism], p: dict) -> list[dict]:
    """Mark hits in one frame: at most one per (box, organism), each blob credited to one box only.

    ``boxes`` (N, 4) x1, y1, x2, y2. Returns dicts: box index, organism index, colour distance, blob area, blob centre
    (cx, cy), position in the box (rel_x, rel_y) and the blob's mean L, a, b.
    """
    import cv2

    sc = frame_bgr.shape[0] / REFERENCE_HEIGHT_PX
    window = int(round(p["local_window_px"] * sc)) | 1
    min_area, max_area = p["min_area_px"] * sc ** 2, p["max_area_px"] * sc ** 2
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    local_l = cv2.blur(L, (window, window))
    cand = (((np.hypot(a, b) >= p["min_chroma"]) | (L - local_l >= p["min_contrast_L"]))
            & (local_l <= p["max_local_L"])).astype(np.uint8)
    ring_kernel = np.ones((2 * max(1, round(p["ring_px"] * sc)) + 1,) * 2, np.uint8)
    blobs: dict[tuple[int, int], dict] = {}   # rounded blob centre -> hit (dedupes blobs seen through several boxes)
    for bi, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        x1, y1 = max(x1, 0), max(y1, 0)
        y0 = y1 + int(p["skip_head_frac"] * (y2 - y1))
        sub = cand[y0:y2, x1:x2]
        if sub.size == 0:
            continue
        n, lbl, st, cen = cv2.connectedComponentsWithStats(sub, connectivity=8)
        for k in range(1, n):
            if not min_area <= st[k, cv2.CC_STAT_AREA] <= max_area:
                continue
            blob = (lbl == k).astype(np.uint8)
            ring = (cv2.dilate(blob, ring_kernel) > 0) & (blob == 0)
            if np.mean(L[y0:y2, x1:x2][ring] < p["ring_dark_L"]) < p["ring_dark_frac"]:
                continue
            px = blob > 0
            mean = np.array([L[y0:y2, x1:x2][px].mean(), a[y0:y2, x1:x2][px].mean(), b[y0:y2, x1:x2][px].mean()])
            oi, dist = classify_lab(mean, organisms)
            if oi < 0:
                continue
            cx, cy = x1 + cen[k, 0], y0 + cen[k, 1]
            key = (round(cx / (3 * sc)), round(cy / (3 * sc)))
            if key in blobs and boxes[blobs[key]["box"], 3] >= boxes[bi, 3]:
                continue   # already credited to a box at least as far in front
            blobs[key] = dict(box=bi, org=oi, dist=dist, area=int(st[k, cv2.CC_STAT_AREA]), cx=cx, cy=cy,
                              rel_x=(cx - boxes[bi, 0]) / (boxes[bi, 2] - boxes[bi, 0]),
                              rel_y=(cy - boxes[bi, 1]) / (boxes[bi, 3] - boxes[bi, 1]),
                              L=mean[0], a=mean[1], b=mean[2])
    best: dict[tuple[int, int], dict] = {}
    for h in blobs.values():
        if (h["box"], h["org"]) not in best or h["dist"] < best[h["box"], h["org"]]["dist"]:
            best[h["box"], h["org"]] = h
    return list(best.values())


def cap_animals(det: pd.DataFrame, max_animals: int) -> pd.Series:
    """Boolean mask: tracked boxes kept (at most ``max_animals`` per frame, highest score first)."""
    tracked = det.track_id >= 0
    rank = det[tracked].groupby("frame").score.rank(ascending=False, method="first")
    keep = pd.Series(False, index=det.index)
    keep[rank.index] = rank <= max_animals
    return keep


def posture_descriptor(frame_bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, float]:
    """Dark-plumage silhouette of the box on a POSTURE_GRID (Otsu threshold of the grey crop) and box aspect h / w."""
    import cv2

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(box[2]), w_img), min(int(box[3]), h_img)
    grey = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, POSTURE_GRID, interpolation=cv2.INTER_AREA)
    _, dark = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return dark.astype(bool).ravel(), (box[3] - box[1]) / (box[2] - box[0])


def posture_iou(a: tuple[np.ndarray, float], b: tuple[np.ndarray, float], aspect_tol: float) -> float:
    """Silhouette IoU of two posture descriptors; 0 when their aspect ratios differ by more than ``aspect_tol``."""
    if abs(a[1] / b[1] - 1) > aspect_tol:
        return 0.0
    union = np.logical_or(a[0], b[0]).sum()
    return float(np.logical_and(a[0], b[0]).sum() / union) if union else 0.0


def _centre(r: pd.Series) -> np.ndarray:
    return np.array([(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2])


def link_tracks(det: pd.DataFrame, max_gap_frames: int, offset_tol: float, posture: dict[int, tuple],
                posture_min_iou: float, posture_aspect_tol: float, reentry_max_gap_frames: int,
                reentry_margin: float) -> dict[int, int]:
    """Map track_id -> chain_id (the first track's id) by joining tracks across camera jumps and re-entries, only
    between boxes with the same posture (see module doc). ``posture`` maps detection index -> posture_descriptor.

    ``offset_tol`` is in box widths: a pair fits the shared shift when its own shift is within offset_tol * mean box
    width of it.
    """
    tr = det[det.track_id >= 0].sort_values("frame")
    tr = tr.assign(_ix=tr.index)
    first = tr.groupby("track_id").head(1).set_index("track_id")
    last = tr.groupby("track_id").tail(1).set_index("track_id")
    succ: dict[int, int] = {}
    pred: dict[int, int] = {}

    def same_posture(p: int, n: int) -> float:
        iou = posture_iou(posture[last._ix[p]], posture[first._ix[n]], posture_aspect_tol)
        return iou if iou >= posture_min_iou else 0.0

    starts = first.frame.sort_values()
    # (a) camera jumps. Windows of track starts: consecutive starts closer than max_gap_frames form one window.
    windows: list[list[int]] = []
    for tid in starts.index:
        if windows and starts[tid] - starts[windows[-1][-1]] <= max_gap_frames:
            windows[-1].append(tid)
        else:
            windows.append([tid])
    for win in windows:
        w0, w1 = starts[win[0]], starts[win[-1]]
        ns = [t for t in win if t not in pred]
        ps = [t for t in last.index if w0 - max_gap_frames <= last.frame[t] < w1 and t not in succ]
        pairs = [(p, n) for p in ps for n in ns if p != n and 0 < first.frame[n] - last.frame[p] <= max_gap_frames
                 and same_posture(p, n)]
        if not pairs:
            continue
        off = {pn: _centre(first.loc[pn[1]]) - _centre(last.loc[pn[0]]) for pn in pairs}
        width = {pn: ((last.x2[pn[0]] - last.x1[pn[0]]) + (first.x2[pn[1]] - first.x1[pn[1]])) / 2 for pn in pairs}
        # consensus shift: the pair offset that the most other pairs agree with
        best = max(pairs, key=lambda q: sum(np.linalg.norm(off[pn] - off[q]) <= offset_tol * width[pn] for pn in pairs))
        shift = np.median([off[pn] for pn in pairs
                           if np.linalg.norm(off[pn] - off[best]) <= offset_tol * width[pn]], axis=0)
        cost = np.full((len(ps), len(ns)), 1e6)
        for (p, n) in pairs:
            err = np.linalg.norm(off[p, n] - shift) / width[p, n]
            if err <= offset_tol:
                cost[ps.index(p), ns.index(n)] = err
        for r, col in zip(*linear_sum_assignment(cost)):
            if cost[r, col] < 1e6:
                succ[ps[r]], pred[ns[col]] = ns[col], ps[r]

    # (b) re-entry after a pan out and back: same posture, unambiguous best match
    cand = {}
    for p in [t for t in last.index if t not in succ]:
        for n in [t for t in starts.index if t not in pred]:
            gap = first.frame[n] - last.frame[p]
            if 0 < gap <= reentry_max_gap_frames:
                iou = same_posture(p, n)
                if iou:
                    cand[p, n] = iou
    for (p, n), iou in sorted(cand.items(), key=lambda kv: -kv[1]):
        if p in succ or n in pred:
            continue
        rivals = [v for (p2, n2), v in cand.items() if (p2 == p) != (n2 == n) and p2 not in succ and n2 not in pred]
        if any(iou - v < reentry_margin for v in rivals):
            continue   # another bird in the same posture could be this one: leave unlinked
        succ[p], pred[n] = n, p

    chain = {}
    for tid in starts.index:
        chain[tid] = chain[pred[tid]] if tid in pred else tid
    return chain


def chain_evidence(det: pd.DataFrame, sightings: pd.DataFrame, n_org: int, min_frames: int, tau_f: float,
                   hold_f: float) -> np.ndarray:
    """(len(det), n_org) evidence: per box, sum of exp(-|dt|/tau) over the organism's sightings on the box's chain
    within ``hold_f`` frames. ``sightings`` columns: chain_id, frame, org (one row per chain/frame/org)."""
    ev = np.zeros((len(det), n_org))
    pos = {ix: i for i, ix in enumerate(det.index)}
    by_chain = {ch: g for ch, g in sightings.groupby("chain_id")}
    for ch, g in det[det.chain_id >= 0].groupby("chain_id"):
        if ch not in by_chain:
            continue
        rows = [pos[ix] for ix in g.index]
        f = g.frame.to_numpy(float)
        for o, s in by_chain[ch].groupby("org"):
            if len(s) < min_frames:
                continue
            dt = np.abs(f[:, None] - s.frame.to_numpy(float)[None, :])
            ev[rows, o] = np.where(dt <= hold_f, np.exp(-dt / tau_f), 0).sum(axis=1)
    return ev


def solve_frames(det: pd.DataFrame, ev: np.ndarray, min_share: float) -> np.ndarray:
    """Per frame, one organism per box and one box per organism (max total evidence); -1 where unnamed."""
    org = np.full(len(det), -1)
    pos = np.arange(len(det))
    for _, g in det.assign(_pos=pos)[det.chain_id >= 0].groupby("frame"):
        rows = g._pos.to_numpy()
        e = ev[rows]
        r, c = linear_sum_assignment(-e)
        for ri, ci in zip(r, c):
            tot = e[ri].sum()
            if e[ri, ci] > 0 and e[ri, ci] >= min_share * tot:
                org[rows[ri]] = ci
    return org


def eliminate(det: pd.DataFrame, org: np.ndarray, n_org: int, max_animals: int) -> np.ndarray:
    """Frames with ``max_animals`` (= number of organisms) boxes, all but one named with distinct organisms: the last
    box is the remaining organism. Returns the inferred organism per box (-1 elsewhere)."""
    inferred = np.full(len(det), -1)
    if max_animals != n_org:
        return inferred
    d = det.assign(_pos=np.arange(len(det)), _org=org)
    for _, g in d[d.chain_id >= 0].groupby("frame"):
        if len(g) != n_org:
            continue
        named = g[g._org >= 0]
        if len(named) == n_org - 1 and named._org.nunique() == n_org - 1:
            missing = (set(range(n_org)) - set(named._org)).pop()
            inferred[g[g._org < 0]._pos.iloc[0]] = missing
    return inferred


def assign_identities(det: pd.DataFrame, hits: pd.DataFrame, c: IdentityConstraints,
                      fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Organism index per detection row (-1 = unknown) and id_source (mark | inferred | '')."""
    n_org = len(c.organisms)
    tau_f, hold_f = c.evidence_tau_s * fps, c.evidence_hold_s * fps
    marks = (hits.merge(det[["chain_id"]], left_on="det_index", right_index=True)
             .query("chain_id >= 0").drop_duplicates(["chain_id", "frame", "org"])[["chain_id", "frame", "org"]])
    ev_mark = chain_evidence(det, marks, n_org, c.min_mark_frames, tau_f, hold_f)
    org = solve_frames(det, ev_mark, c.min_share)
    inferred = eliminate(det, org, n_org, c.max_animals)
    inf_sightings = det.assign(org=inferred)[inferred >= 0][["chain_id", "frame", "org"]]
    ev_inf = chain_evidence(det, inf_sightings, n_org, c.min_inferred_frames, tau_f, hold_f)
    org = solve_frames(det, ev_mark + ev_inf, c.min_share)
    final_inferred = eliminate(det, org, n_org, c.max_animals)
    org = np.where(final_inferred >= 0, final_inferred, org)
    pick = np.arange(len(det))
    from_mark = (org >= 0) & (ev_mark[pick, np.maximum(org, 0)] >= ev_inf[pick, np.maximum(org, 0)]) & (
        final_inferred < 0)
    source = np.where(org < 0, "", np.where(from_mark, "mark", "inferred"))
    return org, source


def collect_frame_features(video: Path, det: pd.DataFrame, keep: pd.Series,
                           c: IdentityConstraints) -> tuple[pd.DataFrame, dict[int, tuple]]:
    """One pass over the video: ``find_marks`` on every sampled frame's kept boxes (one row per hit, keyed by the
    detection index) and a posture descriptor per kept box (detection index -> posture_descriptor)."""
    by_frame = {f: g for f, g in det[keep].groupby("frame")}
    cap, _ = open_video(video)
    rows, posture, i = [], {}, 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in by_frame:
                g = by_frame[i]
                boxes = g[["x1", "y1", "x2", "y2"]].to_numpy()
                for ix, box in zip(g.index, boxes):
                    posture[ix] = posture_descriptor(fr, box)
                for h in find_marks(fr, boxes, c.organisms, c.blob):
                    rows.append(dict(det_index=g.index[h["box"]], frame=i, org=h["org"], dist=h["dist"],
                                     area=h["area"], mark_x=h["cx"], mark_y=h["cy"], rel_x=h["rel_x"],
                                     rel_y=h["rel_y"], L=h["L"], a=h["a"], b=h["b"]))
            i += 1
    finally:
        cap.release()
    hits = pd.DataFrame(rows, columns=["det_index", "frame", "org", "dist", "area", "mark_x", "mark_y", "rel_x",
                                       "rel_y", "L", "a", "b"])
    return hits, posture


def identify_clip(video: str | Path, detections_csv: str | Path, out_dir: str | Path, constraints: IdentityConstraints,
                  tz: str, overlay: bool, overlay_alpha: float,
                  overlay_smooth_s: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """V4 for one clip. Writes <stem>_identity.csv, _identity_chains.csv, _identity_marks.csv, _identity_meta.json
    and (optionally) _identity_overlay.mp4 into ``out_dir``. Returns (detections with identity, chain summary)."""
    video, out_dir = Path(video), Path(out_dir)
    c = constraints
    names = [o.name for o in c.organisms]
    det = pd.read_csv(detections_csv)
    cap, fps = open_video(video)
    cap.release()
    keep = cap_animals(det, c.max_animals)
    hits, posture = collect_frame_features(video, det, keep, c)
    chain = link_tracks(det[keep], max(1, round(c.link_max_gap_s * fps)), c.link_offset_tol, posture,
                        c.posture_min_iou, c.posture_aspect_tol, max(1, round(c.reentry_max_gap_s * fps)),
                        c.reentry_margin)
    det["chain_id"] = np.where(keep, det.track_id.map(chain).fillna(-1), -1).astype(int)
    org, source = assign_identities(det, hits, c, fps)
    det["organism_id"] = [c.organisms[o].organism_id if o >= 0 else "" for o in org]
    det["name"] = [names[o] if o >= 0 else "" for o in org]
    det["id_source"] = source
    best_hit = hits.sort_values("dist").drop_duplicates("det_index").set_index("det_index")
    det["mark_seen"] = [names[int(o)] if o == o else "" for o in det.index.map(best_hit.org)]   # NaN: no mark
    det["mark_x"], det["mark_y"] = det.index.map(best_hit.mark_x), det.index.map(best_hit.mark_y)

    tracked = det[det.chain_id >= 0]
    g = tracked.groupby("chain_id")
    chains = g.agg(first_time_s=("time_s", "min"), last_time_s=("time_s", "max"), n_detections=("frame", "size"))
    chains["track_ids"] = g.track_id.agg(lambda s: " ".join(map(str, sorted(set(s)))))
    marks_per_chain = tracked[tracked.mark_seen != ""].groupby(["chain_id", "mark_seen"]).size().unstack(fill_value=0)
    named_per_chain = tracked[tracked.name != ""].groupby(["chain_id", "name"]).size().unstack(fill_value=0)
    for n in names:
        chains[f"marks_{n}"] = marks_per_chain[n] if n in marks_per_chain else 0
        chains[f"named_{n}"] = named_per_chain[n] if n in named_per_chain else 0
    chains = chains.fillna(0).reset_index()

    out_dir.mkdir(parents=True, exist_ok=True)
    det.to_csv(out_dir / f"{video.stem}_identity.csv", index=False, float_format="%.3f")
    chains.to_csv(out_dir / f"{video.stem}_identity_chains.csv", index=False, float_format="%.3f")
    hits.assign(name=[names[o] for o in hits.org]).to_csv(out_dir / f"{video.stem}_identity_marks.csv", index=False,
                                                          float_format="%.3f")
    meta = dict(video=video.name, fps=fps, n_tracked_boxes=len(tracked),
                named_frac=float((tracked.name != "").mean()),
                named_frac_by_source={s: float((tracked.id_source == s).mean()) for s in ("mark", "inferred")},
                boxes_per_organism={n: int((tracked.name == n).sum()) for n in names},
                mark_hits_per_organism={n: int((hits.org == i).sum()) for i, n in enumerate(names)},
                max_animals=c.max_animals, mark_finder=c.blob, link_max_gap_s=c.link_max_gap_s,
                link_offset_tol=c.link_offset_tol, posture_min_iou=c.posture_min_iou,
                posture_aspect_tol=c.posture_aspect_tol, reentry_max_gap_s=c.reentry_max_gap_s,
                reentry_margin=c.reentry_margin, min_mark_frames=c.min_mark_frames,
                evidence_tau_s=c.evidence_tau_s, evidence_hold_s=c.evidence_hold_s, min_share=c.min_share,
                min_inferred_frames=c.min_inferred_frames)
    (out_dir / f"{video.stem}_identity_meta.json").write_text(json.dumps(meta, indent=2))

    if overlay:
        t0 = start_time_from_filename(video.name).replace(tzinfo=ZoneInfo(tz))
        color_of = {o.name: o.display_bgr for o in c.organisms}
        step = int(np.median(np.diff(np.sort(det.frame.unique())))) if det.frame.nunique() > 1 else 1
        boxes = det.assign(
            key=det.chain_id,
            label=[(f"{n} {oid}" + (" (elim)" if src == "inferred" else "")) if n else (f"ID {ch}" if ch >= 0 else "")
                   for n, oid, src, ch in zip(det.name, det.organism_id, det.id_source, det.chain_id)],
            color=[color_of[n] if n else (UNKNOWN_CHAIN_BGR if ch >= 0 else UNTRACKED_BGR)
                   for n, ch in zip(det.name, det.chain_id)],
            mark_color=[color_of[m] if m else (0, 0, 0) for m in det.mark_seen])
        render_box_overlay(video, boxes, out_dir / f"{video.stem}_identity_overlay.mp4", t0, "tracked",
                           overlay_alpha, max(1, round(overlay_smooth_s * fps / step)))
    return det, chains
