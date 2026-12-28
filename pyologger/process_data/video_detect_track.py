"""Multi-animal detection + tracking from video (video-analysis step V3).

Pipeline:  video -> frames sampled at ``detect_fps`` -> text-prompted zero-shot detector (e.g. Grounding DINO with
           prompt "penguin") -> per-frame boxes -> IoU tracker (ByteTrack-style two-stage matching with a constant
           velocity prediction) -> track IDs that persist within ONE clip.

Track IDs are anonymous and clip-local. Linking tracks to named organisms (re-identification by flipper bands,
tags, etc.) and behaviour classes are later steps.

Outputs written by ``detect_and_track`` (one set per clip, into ``out_dir``):
    <stem>_detections.csv      one row per box per sampled frame: frame, time_s, datetime_local, x1, y1, x2, y2,
                               score, track_id (-1 = not part of a confirmed track)
    <stem>_tracks.csv          one row per confirmed track: first/last time, n detections, mean score, mean box
    <stem>_detect_meta.json    model, prompt and tracker parameters used
    <stem>_detect_overlay.mp4  (optional) H.264 video with boxes + track IDs drawn on at ``overlay_alpha`` opacity,
                               smoothed over ``overlay_smooth_s`` and interpolated between samples

Conventions: pixel boxes, x right / y down, (x1, y1) top-left. time_s = frame / fps from the clip start.
datetime_local = clip start parsed from the standard Media-Datasets filename + time_s, in the run's time zone.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pyologger.process_data.pose_vector import open_video, start_time_from_filename, transcode_h264

BOX_COLS = ["x1", "y1", "x2", "y2"]
# Distinct BGR colours for track IDs (cycled).
TRACK_COLORS_BGR: list[tuple[int, int, int]] = [
    (114, 128, 0), (98, 31, 194), (0, 140, 186), (79, 117, 150), (153, 41, 117), (40, 100, 230),
    (190, 120, 30), (60, 170, 60), (180, 60, 180), (30, 160, 200),
]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes ``a`` (N, 4) and ``b`` (M, 4) in x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def drop_group_boxes(dets: np.ndarray, min_inside: int = 2, inside_frac: float = 0.8) -> np.ndarray:
    """Remove boxes that enclose >= ``min_inside`` smaller detections (open-vocabulary detectors also box groups).

    ``dets`` is (N, 5): x1, y1, x2, y2, score. A box j is "inside" box i when >= ``inside_frac`` of j's area
    overlaps i and j is smaller than i.
    """
    if len(dets) < min_inside + 1:
        return dets
    b = dets[:, :4]
    x1 = np.maximum(b[:, None, 0], b[None, :, 0])
    y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2])
    y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    inside = (inter / area[None, :] >= inside_frac) & (area[None, :] < area[:, None])   # [i, j]: j inside i
    return dets[inside.sum(axis=1) < min_inside]


class ZeroShotDetector:
    """Text-prompted detector from Hugging Face (``AutoModelForZeroShotObjectDetection``, e.g. Grounding DINO)."""

    def __init__(self, model_id: str, prompt: str, box_threshold: float, text_threshold: float, nms_iou: float,
                 group_box_filter: bool, device: str) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.text = prompt.strip().lower().rstrip(".") + "."   # Grounding DINO expects lowercase, "." terminated
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.nms_iou, self.group_box_filter, self.device = nms_iou, group_box_filter, device

    def __call__(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        """Boxes per frame, each (N, 5): x1, y1, x2, y2, score."""
        from PIL import Image
        from torchvision.ops import nms

        images = [Image.fromarray(f) for f in frames_rgb]
        inputs = self.processor(images=images, text=[self.text] * len(images), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold,
            target_sizes=[im.size[::-1] for im in images])
        out = []
        for r in results:
            boxes, scores = r["boxes"].float().cpu(), r["scores"].float().cpu()
            keep = nms(boxes, scores, self.nms_iou)
            dets = np.column_stack([boxes[keep].numpy(), scores[keep].numpy()]).reshape(-1, 5)
            out.append(drop_group_boxes(dets) if self.group_box_filter else dets)
        return out


@dataclass
class _Track:
    track_id: int
    box: np.ndarray
    vel: np.ndarray
    hits: int = 1
    misses: int = 0


class IouTracker:
    """ByteTrack-style tracker on box IoU (no appearance model).

    Each step: predict every track with its box velocity; match high-score detections to tracks (Hungarian on
    1 - IoU, gated by ``iou_match``), then match the remaining low-score detections to the still-unmatched tracks;
    unmatched high-score detections start new tracks; tracks unseen for more than ``max_misses`` steps end.
    """

    def __init__(self, iou_match: float, high_score: float, max_misses: int) -> None:
        self.iou_match, self.high_score, self.max_misses = iou_match, high_score, max_misses
        self.tracks: list[_Track] = []
        self.hits: dict[int, int] = {}
        self._next_id = 1

    def _match(self, tracks: list[_Track], boxes: np.ndarray) -> list[tuple[int, int]]:
        if not tracks or len(boxes) == 0:
            return []
        iou = box_iou(np.array([t.box + t.vel for t in tracks]), boxes)
        rows, cols = linear_sum_assignment(1 - iou)
        return [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= self.iou_match]

    def update(self, dets: np.ndarray) -> np.ndarray:
        """Assign track IDs to ``dets`` (N, 5); returns (N,) ints, -1 for unassigned low-score boxes."""
        ids = np.full(len(dets), -1, dtype=int)
        high = np.flatnonzero(dets[:, 4] >= self.high_score)
        low = np.flatnonzero(dets[:, 4] < self.high_score)
        matched_tracks: set[int] = set()
        for det_idx in (high, low):
            free = [i for i in range(len(self.tracks)) if i not in matched_tracks]
            for r, c in self._match([self.tracks[i] for i in free], dets[det_idx, :4]):
                t, d = self.tracks[free[r]], det_idx[c]
                t.vel = 0.5 * t.vel + 0.5 * (dets[d, :4] - t.box)
                t.box, t.hits, t.misses = dets[d, :4].copy(), t.hits + 1, 0
                ids[d] = t.track_id
                matched_tracks.add(free[r])
        for i, t in enumerate(self.tracks):
            if i not in matched_tracks:
                t.box, t.misses = t.box + t.vel, t.misses + 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        for d in high:
            if ids[d] == -1:
                self.tracks.append(_Track(self._next_id, dets[d, :4].copy(), np.zeros(4)))
                ids[d] = self._next_id
                self._next_id += 1
        for t in self.tracks:
            self.hits[t.track_id] = t.hits
        return ids


def _sampled_frames(video: Path, step: int, batch_size: int):
    """Yield batches of (frame_index, RGB frame) for every ``step``-th frame."""
    import cv2

    cap, _ = open_video(video)
    batch, i = [], 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % step == 0:
                batch.append((i, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            i += 1
    finally:
        cap.release()
    if batch:
        yield batch


def detect_and_track(video: str | Path, out_dir: str | Path, *, model: str, prompt: str, box_threshold: float,
                     text_threshold: float, nms_iou: float, group_box_filter: bool, detect_fps: float,
                     batch_size: int, device: str, iou_match: float, high_score: float, max_gap_s: float,
                     min_hits: int, tz: str, overlay: bool, overlay_alpha: float,
                     overlay_smooth_s: float) -> pd.DataFrame:
    """Detect + track animals in one clip and write the outputs listed in the module docstring."""
    video, out_dir = Path(video), Path(out_dir)
    t0 = start_time_from_filename(video.name)
    if t0 is None:
        raise ValueError(f"{video.name} has no YYYY-MM-DD_HH-MM-SS start time in its name (standard media naming)")
    t0 = t0.replace(tzinfo=ZoneInfo(tz))
    cap, fps = open_video(video)
    cap.release()
    step = max(1, round(fps / detect_fps))
    detector = ZeroShotDetector(model, prompt, box_threshold, text_threshold, nms_iou, group_box_filter, device)
    tracker = IouTracker(iou_match, high_score, max_misses=max(1, round(max_gap_s * fps / step)))

    rows = []
    for batch in _sampled_frames(video, step, batch_size):
        for (frame_idx, _), dets in zip(batch, detector([f for _, f in batch])):
            ids = tracker.update(dets)
            for d, tid in zip(dets, ids):
                rows.append((frame_idx, *d, tid))
    det = pd.DataFrame(rows, columns=["frame", *BOX_COLS, "score", "track_id"])
    confirmed = {tid for tid, h in tracker.hits.items() if h >= min_hits}
    det.loc[~det.track_id.isin(confirmed), "track_id"] = -1
    det.insert(1, "time_s", det.frame / fps)
    det.insert(2, "datetime_local", [(t0 + timedelta(seconds=s)).isoformat(timespec="milliseconds")
                                     for s in det.time_s])

    tracked = det[det.track_id >= 0]
    tracks = tracked.groupby("track_id").agg(
        first_time_s=("time_s", "min"), last_time_s=("time_s", "max"), n_detections=("frame", "size"),
        mean_score=("score", "mean"), **{f"mean_{c}": (c, "mean") for c in BOX_COLS}).reset_index()

    out_dir.mkdir(parents=True, exist_ok=True)
    det.to_csv(out_dir / f"{video.stem}_detections.csv", index=False, float_format="%.3f")
    tracks.to_csv(out_dir / f"{video.stem}_tracks.csv", index=False, float_format="%.3f")
    meta = dict(video=video.name, fps=fps, detect_every_n_frames=step, clip_start_local=t0.isoformat(),
                model=model, prompt=detector.text, box_threshold=box_threshold, text_threshold=text_threshold,
                nms_iou=nms_iou, group_box_filter=group_box_filter, tracker="IouTracker (ByteTrack-style, IoU only)",
                iou_match=iou_match, high_score=high_score, max_gap_s=max_gap_s, min_hits=min_hits,
                overlay_alpha=overlay_alpha, overlay_smooth_s=overlay_smooth_s,
                n_sampled_frames=int(det.frame.nunique()), n_detections=len(det), n_tracks=len(tracks))
    (out_dir / f"{video.stem}_detect_meta.json").write_text(json.dumps(meta, indent=2))
    if overlay:
        write_detect_overlay(video, det, out_dir, t0, fps / step, overlay_alpha, overlay_smooth_s)
    return det


def write_detect_overlay(video: Path, det: pd.DataFrame, out_dir: Path, t0, sample_fps: float, overlay_alpha: float,
                         overlay_smooth_s: float) -> None:
    """<stem>_detect_overlay.mp4 from a detections table (also used to re-make a missing overlay from the CSV)."""
    boxes = det.assign(
        key=det.track_id,
        label=[f"ID {t}" if t >= 0 else "" for t in det.track_id],  # Hershey fonts have no '#' glyph
        color=[TRACK_COLORS_BGR[t % len(TRACK_COLORS_BGR)] if t >= 0 else UNTRACKED_BGR for t in det.track_id])
    render_box_overlay(video, boxes, out_dir / f"{video.stem}_detect_overlay.mp4", t0, "tracked", overlay_alpha,
                       max(1, round(overlay_smooth_s * sample_fps)))


UNTRACKED_BGR = (160, 160, 160)


def _overlay_rows(boxes: pd.DataFrame, smooth_samples: int) -> dict[int, list[tuple]]:
    """Per video frame, the boxes to draw: (x1, y1, x2, y2, label, color, mark_xy | None).

    Boxes with ``key`` >= 0 (one animal's track/chain) are smoothed with a centred rolling mean over ``smooth_samples``
    sampled frames and linearly interpolated between consecutive samples; segments break where samples are more than
    two sampling steps apart. Boxes with key -1 (untracked) are held until the next sample. Label, colour and mark come
    from the most recent sample.
    """
    sampled = np.array(sorted(boxes.frame.unique()))
    step = int(np.median(np.diff(sampled))) if len(sampled) > 1 else 1
    has_marks = "mark_x" in boxes
    out: dict[int, list[tuple]] = {}

    def add(f: int, xyxy, row) -> None:
        mark = (row.mark_x, row.mark_y) if has_marks and not np.isnan(row.mark_x) else None
        out.setdefault(int(f), []).append((*xyxy, row.label, row.color, mark))

    for key, g in boxes.groupby("key"):
        g = g.sort_values("frame")
        if key < 0:
            for r in g.itertuples():
                for f in range(r.frame, r.frame + step):
                    add(f, (r.x1, r.y1, r.x2, r.y2), r)
            continue
        seg = (g.frame.diff() > 2 * step).cumsum()
        xy = g.groupby(seg)[BOX_COLS].transform(
            lambda c: c.rolling(smooth_samples, center=True, min_periods=1).mean()).to_numpy()
        rows = list(g.itertuples())
        for k, r in enumerate(rows):
            nxt = k + 1 < len(rows) and seg.iloc[k + 1] == seg.iloc[k]
            f1 = rows[k + 1].frame if nxt else r.frame + step
            for f in range(r.frame, f1):
                w = (f - r.frame) / (f1 - r.frame) if nxt else 0.0
                add(f, xy[k] + w * (xy[k + 1] - xy[k]) if nxt else xy[k], r)
    return out


def render_box_overlay(video: Path, boxes: pd.DataFrame, path: Path, t0, count_label: str, alpha: float,
                       smooth_samples: int) -> None:
    """Draw boxes on every frame, blended at ``alpha`` opacity, smoothed and interpolated per animal (_overlay_rows).

    ``boxes`` columns: frame, key (track/chain id, -1 = untracked), x1, y1, x2, y2, label (empty = thin unlabelled
    box), color (BGR tuple), and optionally mark_x, mark_y, mark_color (a circle where an identifying mark was seen).
    The header (opaque) shows the local time and ``count_label``: number of labelled boxes.
    """
    import cv2

    per_frame = _overlay_rows(boxes, smooth_samples)
    mark_color = boxes.mark_color.iloc[0] if "mark_color" in boxes and len(boxes) else None
    marks_by_label = ({lbl: c for lbl, c in zip(boxes.label, boxes.mark_color)} if mark_color is not None else {})
    cap, fps = open_video(video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = max(1, round(h / 720))
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.mp4"
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            cur = per_frame.get(i, [])
            if cur:
                layer, mask = fr.copy(), np.zeros((h, w), np.uint8)
                for x1, y1, x2, y2, label, color, mark in cur:
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    for img, col in ((layer, color), (mask, 255)):
                        if not label:
                            cv2.rectangle(img, p1, p2, col, 1 * s)
                            continue
                        cv2.rectangle(img, p1, p2, col, 3 * s)
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, 2 * s)
                        cv2.rectangle(img, (p1[0], p1[1] - th - 8 * s), (p1[0] + tw + 8 * s, p1[1]), col, -1)
                        if mark is not None:
                            cv2.circle(img, (int(mark[0]), int(mark[1])), 10 * s,
                                       marks_by_label.get(label, col) if img is layer else col, 2 * s, cv2.LINE_AA)
                    if label:
                        cv2.putText(layer, label, (p1[0] + 4 * s, p1[1] - 5 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                                    (255, 255, 255), 2 * s, cv2.LINE_AA)
                drawn = mask > 0   # blend only the drawn pixels (a full-frame float blend is slow at 4K)
                fr[drawn] = (fr[drawn] * (1 - alpha) + layer[drawn] * alpha).astype(np.uint8)
            n = sum(1 for b in cur if b[4])
            stamp = f"{t0 + timedelta(seconds=i / fps):%Y-%m-%d %H:%M:%S}  {count_label}: {n}"
            cv2.putText(fr, stamp, (10 * s, 28 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 0, 0), 4 * s, cv2.LINE_AA)
            cv2.putText(fr, stamp, (10 * s, 28 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), 2 * s,
                        cv2.LINE_AA)
            vw.write(fr)
            i += 1
        cap.release()
        vw.release()
        transcode_h264(raw, path)
