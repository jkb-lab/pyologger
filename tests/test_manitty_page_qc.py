import numpy as np
import pandas as pd
import pytest

from pyologger.io_operations.manitty_page_qc import interpolate_short_gaps, run_page_qc, stream_of
from pyologger.process_data.peak_detect import peak_detect, process_rate

CFG = {
    "enabled": True, "page_bytes": 4096,
    "slow_tolerance_counts": {"magn_x": 150, "magn_y": 150, "magn_z": 150, "pressure": 40, "temperature": 40, "Tint": 40},
    "slow_fix_max_error_fraction": 0.4, "slow_median_window": 9, "bad_page_fraction": 0.05,
    "spike_jump_counts": 2048, "spike_return_counts": 512, "ephy_bad_page_spikes": 10,
    "interpolate_max_s": {"temperature_int": 600},
}
RNG = np.random.default_rng(0)


def _flip(x: np.ndarray, rows: np.ndarray, n_bits: int) -> np.ndarray:
    out = x.astype(np.int64).copy()
    for r in rows:
        for b in RNG.choice(16, n_bits, replace=False):
            out[r] ^= 1 << int(b)
    out &= 0xFFFF
    return np.where(out >= 0x8000, out - 0x10000, out).astype(np.int16)


def test_stream_mapping():
    assert [stream_of(l) for l in ("Tint", "M1", "acc_x", "gyro_z", "magn_y", "pressure", "temperature")] == \
        ["aux", "ephy", "imu", "imu", "imu", "depth", "depth"]


def test_dense_page_is_masked_and_sparse_flips_repaired():
    n = 1024 * 6                                   # depth: 4 B rows -> 1024 rows per 4 KB page
    p = (16440 + 5 * np.sin(np.arange(n) / 200)).astype(np.int16)
    t = (14580 + 0 * np.arange(n)).astype(np.int16)
    page2 = np.arange(2 * 1024, 3 * 1024)
    p_bad = _flip(p, RNG.choice(page2, 500, replace=False), 3)          # dense page
    p_bad = p_bad.copy()
    p_bad[[100, 4500]] ^= np.int16(1 << 12)                            # isolated high-bit flips elsewhere
    p_bad[5000] ^= np.int16((1 << 13) | (1 << 9) | (1 << 7))            # 3-bit flip: not repairable
    corrected, rep = run_page_qc({"pressure": p_bad, "temperature": t}, CFG)
    qc = rep["depth"]
    assert qc.row_bytes == 4 and qc.bad_pages == 1
    assert qc.bad_rows[page2].all() and qc.bad_rows.sum() == 1024
    assert corrected["pressure"][100] == p[100] and corrected["pressure"][4500] == p[4500]
    assert qc.runs() == [(2048, 3072)]
    assert qc.unresolved["pressure"].tolist() == [5000]


def test_imu_rows_straddling_a_bad_page_are_masked():
    n = 2000                                      # 18 B rows: page boundaries fall mid-row
    lab = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "magn_x", "magn_y", "magn_z"]
    dig = {l: (RNG.normal(0, 200, n) if l.startswith(("acc", "gyro")) else 50 + np.zeros(n)).astype(np.int16) for l in lab}
    rows_p1 = np.arange(n)[(np.arange(n) * 18) // 4096 == 1]
    for l in ("magn_x", "magn_y", "magn_z"):
        dig[l] = _flip(dig[l], rows_p1[::3], 4)
    corrected, rep = run_page_qc(dig, CFG)
    qc = rep["imu"]
    starts, ends = np.arange(n) * 18, np.arange(n) * 18 + 17
    expect = (starts // 4096 == 1) | (ends // 4096 == 1)
    assert (qc.bad_rows == expect).all()
    np.testing.assert_array_equal(corrected["acc_x"], dig["acc_x"])     # fast channels never altered


def test_ephy_page_flagged_by_out_and_back_spikes_only():
    n = 2048 * 4
    ecg = (300 * np.sin(np.arange(n) / 30)).astype(np.int16)
    ecg[np.arange(400, n, 256)] += 3000                                 # broad-ish R waves are not spikes
    ecg[np.arange(399, n, 256)] += 1500
    ecg[np.arange(401, n, 256)] += 1500
    bad = np.arange(2048, 4096)
    ecg = _flip(ecg, RNG.choice(bad, 400, replace=False), 3)
    _, rep = run_page_qc({"M1": ecg}, CFG)
    assert rep["ephy"].bad_pages == 1 and rep["ephy"].bad_rows[bad].all() and rep["ephy"].bad_rows.sum() == 2048


def test_interpolate_short_gaps_only():
    v = np.arange(20, dtype=float)
    v[3:5] = np.nan
    v[8:15] = np.nan
    v[0] = np.nan
    out = interpolate_short_gaps(v, 3)
    np.testing.assert_allclose(out[3:5], [3, 4])
    assert np.isnan(out[8:15]).all() and np.isnan(out[0])


def test_missing_config_key_fails_fast():
    cfg = {k: v for k, v in CFG.items() if k != "bad_page_fraction"}
    with pytest.raises(ValueError, match="bad_page_fraction"):
        run_page_qc({"Tint": np.zeros(10, np.int16)}, cfg)


def _beats(fs: float, n: int, period_s: float) -> np.ndarray:
    t = np.arange(n) / fs
    x = np.zeros(n)
    for b in np.arange(0.5, n / fs, period_s):
        x += np.exp(-0.5 * ((t - b) / 0.01) ** 2) * 1000
    return x


def test_peak_detect_keeps_beats_outside_gaps_and_blanks_rate_inside():
    fs, n = 256.0, 256 * 60
    x = _beats(fs, n, 1.0)
    dt = pd.Series(pd.date_range("2026-11-27", periods=n, freq=pd.Timedelta(seconds=1 / fs), tz="Antarctica/McMurdo"))
    kw = dict(broad_lowcut=1, broad_highcut=35, narrow_lowcut=5, narrow_highcut=20, filter_order=2,
              spike_threshold=400, smooth_sec_multiplier=0.05, window_size_multiplier=6, normalization_noise=1e-10,
              peak_height=-0.4, peak_distance_sec=0.3, search_radius_sec=0.1, min_peak_height=0,
              max_peak_height=1e9, enable_spike_removal=False, enable_refinement=False)
    full = peak_detect(pd.Series(x), fs, datetime_series=dt, **kw)
    gapped = x.copy()
    gapped[int(20 * fs):int(30 * fs)] = np.nan
    res = peak_detect(pd.Series(gapped), fs, datetime_series=dt, **kw)
    pk = res["peak_df"]["refined_index"].to_numpy() / fs
    assert not ((pk > 19) & (pk < 31)).any()
    n_full_outside = int((((full["peak_df"]["refined_index"] / fs) < 19) | ((full["peak_df"]["refined_index"] / fs) > 31)).sum())
    assert len(pk) == n_full_outside
    assert np.isnan(res["normalized"][int(20 * fs):int(30 * fs)]).all() and res["gap_mask"].sum() > 10 * fs

    class Pkl:
        signal_data, signal_info, animal_info = {}, {}, {}
        event_data = pd.DataFrame(columns=["key", "datetime", "type", "duration", "short_description"])
    res["peak_df"]["key"] = "beat_auto_detect_accepted"
    process_rate(Pkl(), res, pd.DataFrame({"datetime": dt, "ecg": gapped}), "ecg", {}, fs, "heart_rate")
    rate = Pkl.signal_data["heart_rate"]["heart_rate"].to_numpy()
    assert np.isnan(rate[int(19.6 * fs):int(30.4 * fs)]).all()          # no 1 bpm bridge across the gap
    assert np.nanmedian(rate) == pytest.approx(60, abs=1)


def test_peak_detect_all_blank_window_returns_empty_layout():
    fs, n = 256.0, 256 * 20
    dt = pd.Series(pd.date_range("2026-12-01", periods=n, freq=pd.Timedelta(seconds=1 / fs), tz="Antarctica/McMurdo"))
    res = peak_detect(pd.Series(np.full(n, np.nan)), fs, datetime_series=dt, broad_lowcut=1, broad_highcut=35,
                      narrow_lowcut=5, narrow_highcut=20, enable_spike_removal=False, enable_refinement=False)
    assert len(res["peak_df"]) == 0 and res["gap_mask"].all()
    assert len(res["smoothed"]) == n and np.isnan(res["smoothed"]).all()
