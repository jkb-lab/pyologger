"""Helpers of workflows/07b_dive_dead_reckoning.py (event masking and sample-and-hold onto the IMU grid)."""
import importlib.util
import os

import numpy as np
import pandas as pd

_PATH = os.path.join(os.path.dirname(__file__), "..", "workflows", "07b_dive_dead_reckoning.py")
_spec = importlib.util.spec_from_file_location("dive_dead_reckoning", _PATH)
step07b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step07b)


def test_event_mask_marks_state_spans_only_for_requested_keys() -> None:
    times = pd.date_range("2026-11-27 00:00:00", periods=10, freq="1s", tz="Antarctica/McMurdo")
    events = pd.DataFrame({
        "datetime": [times[2], times[6]],
        "duration": [3.0, 2.0],
        "key": ["QC_raw_corrupt_imu", "dive"],
    })
    mask = step07b.event_mask(times, events, ["QC_raw_corrupt_imu"])
    assert mask.tolist() == [False, False, True, True, True, False, False, False, False, False]


def test_on_grid_holds_last_sample_and_blanks_stale_values() -> None:
    src_t = pd.DatetimeIndex(["2026-11-27 00:00:00.00", "2026-11-27 00:00:00.25", "2026-11-27 00:00:02.00"],
                             tz="Antarctica/McMurdo")
    src = pd.Series([1.0, 2.0, 3.0], index=src_t)
    grid = pd.DatetimeIndex(["2026-11-26 23:59:59.9", "2026-11-27 00:00:00.1", "2026-11-27 00:00:00.30",
                             "2026-11-27 00:00:01.50", "2026-11-27 00:00:02.10"], tz="Antarctica/McMurdo")
    out = step07b.on_grid(src, grid, max_gap_s=0.5)
    assert np.isnan(out[0])          # before the first sample
    assert out[1] == 1.0
    assert out[2] == 2.0
    assert np.isnan(out[3])          # last sample is 1.25 s old
    assert out[4] == 3.0
