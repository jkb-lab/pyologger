import numpy as np
import pandas as pd

from pyologger.process_data.video_identity import (
    IdentityConstraints,
    Organism,
    assign_identities,
    cap_animals,
    classify_lab,
    eliminate,
    find_marks,
    link_tracks,
)

ORGS = [
    Organism("a-1", "Pink", np.array([100.0, 12, -3]), np.array([30.0, 5, 3]), (0, 0, 255)),
    Organism("a-2", "Teal", np.array([85.0, -12, -4]), np.array([25.0, 4, 4]), (0, 255, 0)),
    Organism("a-3", "Plain", None, None, (255, 0, 0)),
]
BLOB = dict(local_window_px=21, min_chroma=10, min_contrast_L=22, max_local_L=90, skip_head_frac=0.18,
            min_area_px=4, max_area_px=400, ring_px=4, ring_dark_L=75, ring_dark_frac=0.6)


def _constraints(**kw) -> IdentityConstraints:
    base = dict(max_animals=3, organisms=ORGS, blob=BLOB, link_max_gap_s=1.5, link_offset_tol=0.5,
                posture_min_iou=0.6, posture_aspect_tol=0.2, reentry_max_gap_s=30.0, reentry_margin=0.1,
                min_mark_frames=1, evidence_tau_s=3.0, evidence_hold_s=30.0, min_share=0.6, min_inferred_frames=1)
    base.update(kw)
    return IdentityConstraints(**base)


def test_classify_lab_matches_within_tolerance_only() -> None:
    assert classify_lab(np.array([100.0, 12, -3]), ORGS)[0] == 0
    assert classify_lab(np.array([80.0, -11, -5]), ORGS)[0] == 1
    assert classify_lab(np.array([80.0, -2, -4]), ORGS)[0] == -1     # neutral: no organism (Plain has no mark)


def _dark_bird_frame() -> np.ndarray:
    import cv2

    img = np.full((720, 1080, 3), 220, np.uint8)                       # snow (720 px high: reference scale)
    cv2.rectangle(img, (144, 72), (432, 684), (45, 40, 40), -1)        # dark bird 1
    cv2.rectangle(img, (576, 72), (864, 684), (45, 40, 40), -1)        # dark bird 2
    pink_bgr = cv2.cvtColor(np.uint8([[[100, 140, 125]]]), cv2.COLOR_LAB2BGR)[0, 0].tolist()  # L 100, a 12, b -3
    cv2.circle(img, (288, 324), 6, pink_bgr, -1)                       # pink mark on bird 1
    return img


def test_find_marks_finds_pink_on_dark_plumage() -> None:
    boxes = np.array([[144, 72, 432, 684], [576, 72, 864, 684]], float)
    hits = find_marks(_dark_bird_frame(), boxes, ORGS, BLOB)
    assert [(h["box"], h["org"]) for h in hits] == [(0, 0)]


def test_find_marks_credits_shared_blob_to_front_box() -> None:
    boxes = np.array([[144, 72, 432, 540], [108, 108, 450, 684]], float)  # box 1 overlaps, reaches lower (front)
    hits = find_marks(_dark_bird_frame(), boxes, ORGS, BLOB)
    assert [(h["box"], h["org"]) for h in hits] == [(1, 0)]


def _det(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "score", "track_id"]).assign(
        time_s=lambda d: d.frame / 10.0)


def test_cap_animals_keeps_highest_scores() -> None:
    det = _det([(0, 0, 0, 1, 1, 0.9, 1), (0, 0, 0, 1, 1, 0.5, 2), (0, 0, 0, 1, 1, 0.7, 3), (0, 0, 0, 1, 1, 0.8, -1)])
    assert list(cap_animals(det, 2)) == [True, False, True, False]


def test_link_tracks_follows_a_camera_jump() -> None:
    rows = []
    for f in range(0, 10):          # tracks 1, 2 before the jump
        rows += [(f, 100, 0, 140, 100, 0.9, 1), (f, 300, 0, 340, 100, 0.9, 2)]
    for f in range(12, 20):         # the camera shifted everything 150 px left; new IDs 3 (was 2) and 4 (was 1)
        rows += [(f, 150, 0, 190, 100, 0.9, 3), (f, -50, 0, -10, 100, 0.9, 4)]
    det = _det(rows)
    chain = link_tracks(det, 5, 0.5, _same_posture(det), 0.6, 0.2, reentry_max_gap_frames=50, reentry_margin=0.1)
    assert chain == {1: 1, 2: 2, 3: 2, 4: 1}


STANDING = (np.r_[np.ones(200, bool), np.zeros(88, bool)], 2.5)
LYING = (np.r_[np.zeros(144, bool), np.ones(144, bool)], 0.5)


def _same_posture(det: pd.DataFrame) -> dict:
    return {ix: STANDING for ix in det.index}


def test_link_tracks_rejoins_after_pan_only_with_same_posture() -> None:
    rows = [(f, 100, 0, 140, 100, 0.9, 1) for f in range(0, 10)]          # bird seen, camera pans away
    rows += [(f, 400, 0, 440, 100, 0.9, 2) for f in range(40, 50)]         # pans back 3 s later (gap > short link)
    det = _det(rows)
    same = link_tracks(det, 5, 0.5, _same_posture(det), 0.6, 0.2, reentry_max_gap_frames=50, reentry_margin=0.1)
    assert same == {1: 1, 2: 1}
    changed = {ix: (STANDING if r.track_id == 1 else LYING) for ix, r in det.iterrows()}
    moved = link_tracks(det, 5, 0.5, changed, 0.6, 0.2, reentry_max_gap_frames=50, reentry_margin=0.1)
    assert moved == {1: 1, 2: 2}                                            # posture changed: a new chain


def test_link_tracks_leaves_ambiguous_reentry_unlinked() -> None:
    rows = [(f, 100, 0, 140, 100, 0.9, 1) for f in range(0, 10)]
    rows += [(f, 300, 0, 340, 100, 0.9, 2) for f in range(0, 10)]           # two birds, same posture, both leave
    rows += [(f, 400, 0, 440, 100, 0.9, 3) for f in range(40, 50)]         # one comes back: could be either
    det = _det(rows)
    chain = link_tracks(det, 5, 0.5, _same_posture(det), 0.6, 0.2, reentry_max_gap_frames=50, reentry_margin=0.1)
    assert chain[3] == 3


def test_eliminate_names_the_last_box() -> None:
    det = _det([(0, 0, 0, 1, 1, 0.9, 1), (0, 0, 0, 1, 1, 0.9, 2), (0, 0, 0, 1, 1, 0.9, 3),
                (1, 0, 0, 1, 1, 0.9, 1), (1, 0, 0, 1, 1, 0.9, 3)]).assign(chain_id=lambda d: d.track_id)
    inferred = eliminate(det, np.array([0, 1, -1, 0, -1]), n_org=3, max_animals=3)
    assert list(inferred) == [-1, -1, 2, -1, -1]     # frame 1 has only 2 boxes: no elimination


def test_assign_identities_marks_then_elimination_propagates() -> None:
    rows = []
    for f in range(0, 30):
        rows += [(f, 0, 0, 1, 1, 0.9, 1), (f, 0, 0, 1, 1, 0.9, 2)]
        if f < 10:
            rows.append((f, 0, 0, 1, 1, 0.9, 3))     # third bird only visible in frames 0-9
    det = _det(rows).assign(chain_id=lambda d: d.track_id)
    hits = pd.DataFrame([dict(det_index=i, frame=r.frame, org=0 if r.track_id == 1 else 1)
                         for i, r in det.iterrows() if r.track_id in (1, 2) and r.frame % 5 == 0])
    org, source = assign_identities(det, hits, _constraints(), fps=10.0)
    d = det.assign(org=org, source=source)
    assert set(d[d.track_id == 1].org) == {0} and set(d[d.track_id == 2].org) == {1}
    t3 = d[d.track_id == 3]
    assert set(t3.org) == {2} and set(t3.source) == {"inferred"}
