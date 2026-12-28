import numpy as np
import pandas as pd

from pyologger.process_data.peak_review import beat_waterfall, match_beats


def test_match_beats_one_to_one_within_tolerance():
    ref = np.array([100, 200, 300, 400])
    cand = np.array([102, 205, 260, 399, 500])
    assert match_beats(ref, cand, tol_samples=5) == 3
    assert match_beats(ref, cand, tol_samples=50) == 4


def _peaks(idx, keys):
    return pd.DataFrame({"refined_index": idx, "key": keys})


def test_waterfall_counts_add_up():
    results = {"detected_peaks": np.arange(12), "unique_refined_indices": np.arange(11)}
    pre = _peaks(range(10), ["beat_auto_detect_accepted"] * 8 + ["beat_auto_detect_rejected"] * 2)
    # cleanup removes beats 0,1 (one by up-jump) and adds beat 50
    post = _peaks([0, 1, 2, 3, 4, 5, 6, 7, 50],
                  ["beat_auto_detect_rejected"] * 2 + ["beat_auto_detect_accepted"] * 6 + ["beat_auto_detect_suggested"])
    rows = {r["label"]: r["count"] for r in beat_waterfall(results, pre, post, {"rejected_up_jump_cleanup": 1})}
    assert rows["Candidates above peak threshold"] == 12
    assert rows["Merged by peak refinement"] == 1
    assert rows["Too close together"] == 1
    assert rows["Outside peak-height limits"] == 2
    assert rows["Detector accepted"] == 8
    assert rows["Cleanup: conflict pairs"] == 1
    assert rows["Cleanup: HR up-jumps"] == 1
    assert rows["Cleanup: missed-beat fill"] == 1
    assert rows["Final beats"] == 8 - 2 + 1


def test_waterfall_without_cleanup_stops_at_detector():
    results = {"detected_peaks": np.arange(5), "unique_refined_indices": np.arange(5)}
    pre = _peaks(range(5), ["beat_auto_detect_accepted"] * 5)
    assert beat_waterfall(results, pre, None, None)[-1] == {"label": "Detector accepted", "param": "", "kind": "total", "count": 5}
