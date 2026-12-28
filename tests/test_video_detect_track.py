from pathlib import Path

import numpy as np
import pytest

from pyologger.process_data.video_detect_track import IouTracker, box_iou, drop_group_boxes
from pyologger.utils.media_paths import annotated_dir_for


def test_box_iou() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0]])
    assert box_iou(a, np.zeros((0, 4))).shape == (1, 0)


def test_drop_group_boxes_removes_box_around_two_animals() -> None:
    dets = np.array([[0, 0, 100, 100, 0.5],     # group box
                     [5, 5, 40, 90, 0.9],
                     [55, 5, 95, 90, 0.9],
                     [200, 0, 240, 90, 0.8]])
    kept = drop_group_boxes(dets)
    assert len(kept) == 3
    assert not any((kept[:, :4] == dets[0, :4]).all(axis=1))


def test_drop_group_boxes_keeps_overlapping_neighbours() -> None:
    dets = np.array([[0, 0, 50, 100, 0.9], [30, 0, 80, 100, 0.9], [60, 0, 110, 100, 0.9]])
    assert len(drop_group_boxes(dets)) == 3


def _box(x: float, score: float = 0.9) -> list[float]:
    return [x, 0, x + 20, 50, score]


def test_tracker_keeps_ids_for_moving_animals() -> None:
    tr = IouTracker(iou_match=0.3, high_score=0.45, max_misses=2)
    first = tr.update(np.array([_box(0), _box(100)]))
    assert list(first) == [1, 2]
    for step in range(1, 6):   # both move 3 px per step, listed in swapped order
        ids = tr.update(np.array([_box(100 + 3 * step), _box(3 * step)]))
        assert list(ids) == [2, 1]
    assert tr.hits == {1: 6, 2: 6}


def test_tracker_low_score_extends_but_never_starts_tracks() -> None:
    tr = IouTracker(iou_match=0.3, high_score=0.45, max_misses=2)
    assert list(tr.update(np.array([_box(0, 0.35)]))) == [-1]      # low score alone: no track
    assert list(tr.update(np.array([_box(0, 0.9)]))) == [1]
    assert list(tr.update(np.array([_box(1, 0.35)]))) == [1]       # low score continues track 1


def test_tracker_ends_track_after_gap() -> None:
    tr = IouTracker(iou_match=0.3, high_score=0.45, max_misses=1)
    tr.update(np.array([_box(0)]))
    tr.update(np.zeros((0, 5)))
    tr.update(np.zeros((0, 5)))           # unseen for 2 steps > max_misses -> ended
    assert list(tr.update(np.array([_box(0)]))) == [2]


def test_annotated_dir_for() -> None:
    v = Path("/m/ds/2026-11-22_apfo_media/02_processed-video/clip.mp4")
    assert annotated_dir_for(v) == Path("/m/ds/2026-11-22_apfo_media/03_annotated-video")
    with pytest.raises(ValueError):
        annotated_dir_for(Path("/m/ds/other/clip.mp4"))
