import numpy as np
import pandas as pd
import pytest

from pyologger.process_data import beat_model as bm
from pyologger.process_data import beat_review as br

TZ = "Antarctica/McMurdo"
FS = 256.0
T0 = pd.Timestamp("2026-11-26 18:00:00", tz=TZ)


def _events(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """rows = (key, seconds after T0, duration)."""
    return pd.DataFrame({
        "key": [k for k, _, _ in rows],
        "datetime": [T0 + pd.Timedelta(seconds=s) for _, s, _ in rows],
        "duration": [d for _, _, d in rows],
        "type": "point",
    })


def _ns(sec: float) -> int:
    return int((T0 + pd.Timedelta(seconds=sec)).tz_convert("UTC").value)


def test_beat_table_final_status_and_matching():
    ev = _events([
        ("heartbeat_auto_detect_accepted", 1.0, 0), ("heartbeat_auto_detect_accepted", 2.0, 0),
        ("heartbeat_auto_detect_suggested", 3.0, 0), ("heartbeat_auto_detect_rejected", 3.5, 0),
        ("heartbeat_manual_reject", 2.02, 0),   # matches the 2.0 s auto beat
        ("heartbeat_manual_ok", 3.49, 0),       # rescues the rejected 3.5 s beat
        ("heartbeat_manual_ok", 5.0, 0),        # added beat with no auto partner
        ("dive", 0.0, 100),
    ])
    beats = br.build_beat_table(ev)
    assert list(beats["auto"]) == ["accepted", "accepted", "suggested", "rejected", ""]
    assert list(beats["manual"]) == ["", "reject", "", "ok", "ok"]
    assert list(br.kept_mask(beats)) == [True, False, True, True, True]


def test_manual_layer_round_trip_preserves_other_events():
    ev = _events([
        ("heartbeat_auto_detect_accepted", 1.0, 0), ("heartbeat_auto_detect_accepted", 2.0, 0),
        ("heartbeat_auto_detect_accepted", 9.0, 0), ("heartbeat_auto_detect_rejected", 2.5, 0),
        ("dive", 0.0, 100),
    ])
    beats = br.build_beat_table(ev)
    beats.loc[beats["t"] == _ns(2.0), "manual"] = "reject"
    reviewed = [(_ns(0.5), _ns(4.0))]
    out = br.replace_manual_events(ev, beats, reviewed, TZ, unusable=[])
    assert (out["key"] == "dive").sum() == 1
    assert (out["key"] == "heartbeat_auto_detect_accepted").sum() == 3
    ok = out.loc[out["key"] == br.MANUAL_OK, "datetime"]
    assert list(ok) == [T0 + pd.Timedelta(seconds=1.0)]          # 9.0 s is outside the reviewed span
    assert (out["key"] == br.MANUAL_REJECT).sum() == 1
    again = br.build_beat_table(out)
    assert list(br.kept_mask(again)) == list(br.kept_mask(beats))
    assert br.reviewed_spans_from_events(out) == reviewed
    # Saving twice does not duplicate the manual layer.
    out2 = br.replace_manual_events(out, again, reviewed, TZ, unusable=[])
    assert len(out2) == len(out)


def test_flags_cluster_rr_jumps_and_rejections():
    times = np.r_[np.arange(0, 20, 1.0), 20.4, np.arange(21, 40, 1.0)]
    ev = _events([("heartbeat_auto_detect_accepted", s, 0) for s in times]
                 + [("heartbeat_auto_detect_rejected", 30.5, 0)])
    flags = br.compute_flags(br.build_beat_table(ev), [], br.FlagSettings(0.3, 200, 1.8, 2.0), [], [])
    assert len(flags) == 2
    assert "rr_jump" in flags["types"].iloc[0] and "hr_high" not in flags["types"].iloc[0]
    assert flags["types"].iloc[1] == ("rejected",)


def _synthetic_ecg(beat_s: np.ndarray, dur_s: float, polarity: float, seed: int = 0) -> bm.EcgArrays:
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    t_s = np.arange(n) / FS
    y = rng.normal(0, 0.05, n) + 0.3 * np.sin(2 * np.pi * 0.2 * t_s)  # noise + baseline wander
    for b in beat_s:
        y += polarity * np.exp(-0.5 * ((t_s - b) / 0.012) ** 2)          # narrow R wave
        y += -0.3 * polarity * np.exp(-0.5 * ((t_s - b - 0.03) / 0.015) ** 2)
    t = (T0.tz_convert("UTC").value + (t_s * 1e9)).astype(np.int64)
    return bm.EcgArrays(t=t, y=y.astype(np.float32), fs=FS)


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_click_snaps_to_true_r_peak(polarity):
    beat_s = np.arange(0.5, 60, 0.9)
    ecg = _synthetic_ecg(beat_s, 61, polarity)
    kept = np.array([_ns(s) for s in beat_s])
    pol = bm.estimate_polarity(ecg, kept)
    assert pol == polarity
    model = bm.BeatModel(polarity=pol, template=bm.build_template(ecg, kept, pol), fs=FS)
    target = beat_s[20]
    t, score = bm.best_peak_near(model, ecg, _ns(target + 0.12), np.delete(kept, 20), radius_s=0.25)
    assert abs((t - _ns(target)) / 1e9) <= 1.5 / FS
    assert score > 0.6


def test_model_learns_from_labels_and_round_trips(tmp_path):
    beat_s = np.arange(0.5, 120, 0.9)
    ecg = _synthetic_ecg(beat_s, 121, 1.0, seed=1)
    kept = np.array([_ns(s) for s in beat_s])
    model = bm.BeatModel(polarity=1.0, template=bm.build_template(ecg, kept, 1.0), fs=FS)
    noise_t = np.array([_ns(s + 0.45) for s in beat_s[:60]])                # mid-RR noise peaks
    x = bm.features(ecg, np.r_[kept[:60], noise_t], kept, 1.0, model.template)
    y = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    assert model.fit(x, y, "2026-11-26_apfo-005")
    test_x = bm.features(ecg, np.r_[kept[80:100], [_ns(s + 0.45) for s in beat_s[80:100]]], kept, 1.0,
                         model.template)
    p = model.score(test_x)
    assert (p[:20] > 0.5).all() and (p[20:] < 0.5).all()
    path = tmp_path / "m.joblib"
    model.save(str(path))
    again = bm.BeatModel.load(str(path))
    np.testing.assert_allclose(again.score(test_x), p)
    assert again.trained_on == ["2026-11-26_apfo-005"]


def test_model_waits_for_enough_labels():
    model = bm.BeatModel(polarity=1.0, template=np.ones(51), fs=FS)
    assert not model.fit(np.zeros((5, len(bm.FEATURES))), np.array([1, 1, 0, 0, 1], bool), "d")
    assert not model.trained


def test_logger_clock_correction_shifts_only_that_logger():
    from types import SimpleNamespace
    from pyologger.load_data.datareader import DataReader

    t = pd.date_range("2026-11-26 14:00:00", periods=4, freq="1h", tz=TZ)
    ll = pd.DataFrame({"datetime": t, "depth": [0.0, 1, 2, 3]})
    mn = pd.DataFrame({"datetime": t, "pressure": [0.0, 1, 2, 3]})
    corr = {"LL-05": {"offset_s": 2.0, "drift_s_per_hour": -0.1, "reference_time": "2026-11-26 14:00:00+13:00"}}
    pm = SimpleNamespace(get_from_config=lambda names, section: {"logger_clock_corrections": corr})
    fake = SimpleNamespace(param_manager=pm, signal_data={"depth": ll, "pressure": mn},
                           signal_info={"depth": {"logger_id": "LL-05"}, "pressure": {"logger_id": "MN-05"}})
    combined = pd.DataFrame({"datetime": t, "depth": [0.0, 1, 2, 3]})
    fake.event_data = pd.DataFrame({"key": ["old", "QC_raw_corrupt_x"], "datetime": [t[0], t[1]]})
    DataReader._apply_logger_clock_correction(fake, "LL-05", (combined, {}, {}, {}, {}), {("old", str(t[0]))})
    shift_s = (pd.Series(t) - fake.signal_data["depth"]["datetime"]).dt.total_seconds().to_numpy()
    np.testing.assert_allclose(shift_s, [2.0, 1.9, 1.8, 1.7])
    np.testing.assert_allclose((pd.Series(t) - combined["datetime"]).dt.total_seconds().to_numpy(), [2.0, 1.9, 1.8, 1.7])
    assert (fake.signal_data["pressure"]["datetime"] == t).all()
    assert fake.signal_info["depth"]["clock_correction"]["offset_s"] == 2.0
    assert fake.event_data["datetime"].iloc[0] == t[0]                                   # pre-existing event untouched
    assert (t[1] - fake.event_data["datetime"].iloc[1]).total_seconds() == pytest.approx(1.9)  # import event shifted


# ── edit operations, undo, and the durable GUI-notes copy ───────────────────

def test_edit_ops_and_revert_restore_the_table():
    ev = _events([("heartbeat_auto_detect_accepted", 1.0, 0), ("heartbeat_auto_detect_rejected", 2.0, 0),
                  ("heartbeat_auto_detect_accepted", 3.0, 0)])
    beats = br.build_beat_table(ev)
    before = beats.copy()
    ops = []
    i = br.find_beat(beats, _ns(1.0) + int(0.001e9), int(0.002e9))       # within 2 ms
    assert i == 0 and br.find_beat(beats, _ns(1.5), int(0.002e9)) is None
    beats, op = br.mark_beat(beats, i, False); ops.append(op)              # remove an auto beat
    beats, op = br.mark_beat(beats, 1, True); ops.append(op)               # accept the rejected one
    beats, op = br.add_beat(beats, _ns(2.5)); ops.append(op)               # add a manual beat ...
    beats, op = br.mark_beat(beats, br.find_beat(beats, _ns(2.5), 1), False); ops.append(op)  # ... and drop it
    assert list(beats["t"]) == [_ns(1.0), _ns(2.0), _ns(3.0)]
    assert list(beats["manual"]) == ["reject", "ok", ""]
    for op in reversed(ops):
        beats = br.revert(beats, op)
    pd.testing.assert_frame_equal(beats.reset_index(drop=True), before)


def _import_like_step00(tmp_path, dep: str, tz: str) -> pd.DataFrame:
    """Run the real DataReader.import_notes over tmp_path (00_Notes + 01_GUI_Notes)."""
    from types import SimpleNamespace
    from pyologger.load_data.datareader import DataReader
    reader = SimpleNamespace(deployment_info={"Time Zone": tz}, deployment_id=dep, data_folder=str(tmp_path))
    return DataReader.import_notes(reader)


def test_gui_notes_reproduce_review_after_reprocess(tmp_path):
    dep = "2026-11-26_apfo-005"
    auto = [("heartbeat_auto_detect_accepted", s, 0) for s in (1.0, 2.0, 3.0, 4.0, 9.0)]
    auto += [("heartbeat_auto_detect_rejected", 5.0, 0)]
    # hand-written notes: one beat the review keeps, one it removes later
    hand = pd.DataFrame({"date": "2026-11-26", "time": ["18:00:06.000000", "18:00:07.000000"], "type": "point",
                         "key": br.MANUAL_OK, "value": np.nan, "short_description": "hand", "long_description": np.nan})
    hand_path = tmp_path / f"{dep}_00_Notes.xlsx"
    hand.to_excel(hand_path, index=False)
    # mini-dash rows of another key must survive the review's rewrite
    pd.DataFrame({"date": ["2026-11-26"], "time": ["18:00:00.500000"], "type": ["point"], "key": ["exhalation_breath"],
                  "value": [np.nan], "short_description": ["breath (GUI)"], "deleted": [False]}).to_excel(
        tmp_path / f"{dep}_01_GUI_Notes.xlsx", index=False)

    ev0 = pd.concat([_events(auto), _import_like_step00(tmp_path, dep, TZ)[["key", "datetime", "duration", "type"]]],
                    ignore_index=True)
    beats = br.build_beat_table(ev0)
    notes: dict[int, tuple[str, str]] = {}
    beats, _ = br.mark_beat(beats, br.find_beat(beats, _ns(2.0), 1), False); notes[_ns(2.0)] = ("removed auto beat", "2026-12-14 15:00:00")
    beats, _ = br.mark_beat(beats, br.find_beat(beats, _ns(5.0), 1), True); notes[_ns(5.0)] = ("accepted rejected beat", "2026-12-14 15:00:01")
    beats, _ = br.mark_beat(beats, br.find_beat(beats, _ns(7.0), 1), False)   # drops the 00_Notes beat (manual-only)
    beats, _ = br.add_beat(beats, _ns(8.0)); notes[_ns(8.0)] = ("added (click snapped +4 ms)", "2026-12-14 15:00:02")
    reviewed = [(_ns(0.5), _ns(4.5))]

    hand_rows = br.read_note_times(hand_path, TZ)[["key", "t"]]
    path = tmp_path / f"{dep}_01_GUI_Notes.xlsx"
    br.write_gui_notes(path, br.gui_note_rows(beats, reviewed, notes, TZ, hand_rows, unusable=[]))

    written = pd.read_excel(path)
    assert (written["key"] == "exhalation_breath").sum() == 1
    deleted = written.loc[written["deleted"].astype(bool), "time"].astype(str)
    assert len(deleted) == 1 and deleted.iloc[0].startswith("18:00:07")   # the removed 00_Notes beat
    # the 18:00:06 hand beat is still wanted and is not duplicated in the GUI file
    assert not ((written["key"] == br.MANUAL_OK) & written["time"].astype(str).str.startswith("18:00:06")).any()

    # reprocess: step 00 imports both notes files; step 05 re-creates the same auto beats
    ev1 = pd.concat([_events(auto), _import_like_step00(tmp_path, dep, TZ)[["key", "datetime", "duration", "type"]]],
                    ignore_index=True)
    again = br.build_beat_table(ev1)
    assert list(again["t"]) == list(beats["t"])
    assert list(br.kept_mask(again)) == list(br.kept_mask(beats))
    assert br.reviewed_spans_from_events(ev1) == reviewed
    got = br.attach_notes(again["t"].to_numpy(), br.read_change_notes(path, TZ))
    assert got == notes

    # writing again from the re-imported state is stable (no growth, same rows)
    hand_rows = br.read_note_times(hand_path, TZ)[["key", "t"]]
    n1 = br.write_gui_notes(path, br.gui_note_rows(again, reviewed, got, TZ, hand_rows, unusable=[]))
    assert n1 == len(written)


def test_filter_stages_matches_the_step05_chain():
    from pyologger.process_data import peak_detect as pdt
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    p = {k: pdt.DETECTION_DEFAULTS[k] for k in ("BROAD_LOW_CUTOFF", "NARROW_LOW_CUTOFF", "NARROW_HIGH_CUTOFF")}
    st = pdt.filter_stages(x, FS, broad_lowcut=1.0, broad_highcut=35.0, narrow_lowcut=p["NARROW_LOW_CUTOFF"],
                           narrow_highcut=p["NARROW_HIGH_CUTOFF"], filter_order=2, spike_threshold=400,
                           smooth_sec_multiplier=0.36, window_size_multiplier=6.35, normalization_noise=1e-10,
                           enable_bandpass=True, enable_spike_removal=True, enable_absolute=True,
                           enable_smoothing=True, enable_normalization=True)
    nb = pdt.bandpass_filter(x, 5.0, 20.0, FS, 2)
    sm = pdt.smooth_signal(np.abs(pdt.remove_spikes(nb, 400)), 0.36, FS)
    np.testing.assert_allclose(st["narrow_bandpass"], nb)
    np.testing.assert_allclose(st["smoothed"], sm)
    np.testing.assert_allclose(st["normalized"], pdt.sliding_window_normalization(sm, int(6.35 * FS), 1e-10))
    assert st["enabled"] == ["broad_bandpass", "narrow_bandpass", "spikeless", "smoothed", "normalized"]


def test_unmatched_manual_marks_keep_exact_nanosecond_times():
    """A manual mark with no auto partner made the matched-time column float64 and broke matching
    for times that are not multiples of 256 ns (seen on oror-001)."""
    ev = _events([("heartbeat_auto_detect_accepted", 1.000000123, 0), ("heartbeat_auto_detect_accepted", 2.000000457, 0),
                  ("heartbeat_manual_reject", 1.000000123, 0), ("heartbeat_manual_ok", 5.0, 0)])
    ev["datetime"] = ev["datetime"].dt.as_unit("us")          # stored at microsecond resolution
    beats = br.build_beat_table(ev)
    assert list(beats["manual"]) == ["reject", "", "ok"]
    assert beats["t"].iloc[2] == _ns(5.0)


def test_flags_skip_blanked_raw_gaps():
    times = np.r_[np.arange(0, 20, 1.0), np.arange(30, 50, 1.0)]          # 10 s hole = blanked raw page
    ev = _events([("heartbeat_auto_detect_accepted", s, 0) for s in times])
    beats = br.build_beat_table(ev)
    st = br.FlagSettings(0.3, 200, 1.8, 2.0)
    assert len(br.compute_flags(beats, [], st, [], [])) >= 1
    assert len(br.compute_flags(beats, [], st, [], [(_ns(19.5), _ns(29.5))])) == 0


def test_model_scores_nan_for_blanked_ecg_and_skips_it():
    beat_s = np.arange(0.5, 60, 0.9)
    ecg = _synthetic_ecg(beat_s, 61, 1.0)
    ecg.y[int(20 * FS):int(28 * FS)] = np.nan                              # blanked raw page
    kept = np.array([_ns(s) for s in beat_s if not 19.8 < s < 28.2])
    model = bm.BeatModel(polarity=bm.estimate_polarity(ecg, kept), template=bm.build_template(ecg, kept, 1.0), fs=FS)
    assert np.isfinite(model.template).all()
    cands = bm.candidate_peaks(ecg, _ns(15), _ns(35), 1.0, 0.25)
    t = (cands - _ns(0)) / 1e9
    assert not ((t > 20) & (t < 28)).any()
    p = model.score(bm.features(ecg, np.array([_ns(20.05), _ns(10.4)]), kept, 1.0, model.template))
    assert np.isnan(p[0]) and np.isfinite(p[1])


def test_nudged_beat_survives_save_and_reload():
    """J/L nudge = reject at the auto beat + ok a few ms away; both are within MATCH_TOL_NS of the auto
    beat, so on reload they must not collapse onto it (seen on Music apfo-005)."""
    ev = _events([("heartbeat_auto_detect_accepted", s, 0) for s in (1.0, 2.0, 3.0)])
    beats = br.build_beat_table(ev)
    beats, _ = br.mark_beat(beats, 1, False)                          # old position: reject
    beats, _ = br.add_beat(beats, _ns(2.031))                         # nudged +31 ms: manual ok
    saved = br.replace_manual_events(ev, beats, [], TZ, unusable=[])
    again = br.build_beat_table(saved)
    assert list(again["t"]) == list(beats["t"])
    assert list(again["manual"]) == list(beats["manual"]) == ["", "reject", "ok", ""]


def test_manual_hr_only_spans_verified_rr_and_breaks_at_unchecked_beats():
    kt = np.array([_ns(s) for s in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)])
    ok = np.array([True, True, True, False, True, True])
    t, hr = br.manual_hr(kt, ok)
    assert list(t) == [kt[1], kt[2], kt[3], kt[5]]
    np.testing.assert_allclose(hr, [60.0, 60.0, np.nan, 60.0])     # NaN at the unchecked beat splits the line


def test_chunked_highpass_matches_whole_record_and_keeps_gaps():
    from scipy.signal import butter, sosfiltfilt
    from pyologger.process_data.peak_detect import highpass_filter_chunked
    rng = np.random.default_rng(0)
    n = int(FS * 120)
    t = np.arange(n) / FS
    y = 2.0 * np.sin(2 * np.pi * 0.05 * t) + np.sin(2 * np.pi * 8 * t) + rng.normal(0, 0.1, n)   # wander + "ECG"
    ref = sosfiltfilt(butter(2, 1.0 / (0.5 * FS), btype="highpass", output="sos"), y)
    got = highpass_filter_chunked(y, FS, 1.0, chunk_s=20.0, pad_s=10.0)
    core = slice(int(10 * FS), n - int(10 * FS))
    np.testing.assert_allclose(got[core], ref[core], atol=2e-3)
    assert np.abs(got[core]).max() < 1.6                       # the 0.05 Hz wander is gone
    y[1000:1100] = np.nan
    gap = highpass_filter_chunked(y, FS, 1.0, chunk_s=20.0, pad_s=10.0)
    assert np.isnan(gap[1000:1100]).all() and np.isfinite(gap[:1000]).all() and np.isfinite(gap[1100:]).all()


def test_annotations_reload_onto_new_auto_beats(tmp_path):
    """Saving annotations (GUI notes only) and reloading them onto a re-run step 05's auto beats keeps
    every manual mark, even when the auto beats changed."""
    dep = "2026-11-26_apfo-005"
    (tmp_path / br.NOTES_SUBFOLDER).mkdir()
    old_auto = _events([("heartbeat_auto_detect_accepted", s, 0) for s in (1.0, 2.0, 3.0, 4.0)])
    beats = br.build_beat_table(old_auto)
    beats, _ = br.mark_beat(beats, 0, True)                    # confirm 1.0
    beats, _ = br.mark_beat(beats, 1, False)                   # remove 2.0
    beats, _ = br.add_beat(beats, _ns(2.5))                    # add 2.5
    reviewed = [(_ns(0.5), _ns(3.2))]
    br.write_gui_notes(br.gui_notes_path(tmp_path, dep), br.gui_note_rows(beats, reviewed, {}, TZ, None, unusable=[]))
    man = br.manual_events_from_notes(tmp_path, dep, TZ)
    new_auto = _events([("heartbeat_auto_detect_accepted", s, 0) for s in (1.0, 3.0, 4.0, 5.0)]
                       + [("heartbeat_auto_detect_rejected", 2.0, 0)])          # step 05 re-run changed things
    again = br.build_beat_table(pd.concat([new_auto, man[["key", "datetime", "duration", "type"]]], ignore_index=True))
    got = dict(zip(again["t"], again["manual"]))
    assert got[_ns(1.0)] == "ok" and got[_ns(2.0)] == "reject" and got[_ns(2.5)] == "ok"
    assert got[_ns(3.0)] == "ok"                                # kept beat inside the reviewed span
    assert got[_ns(5.0)] == ""                                  # new auto beat, untouched
    assert br.reviewed_spans_from_events(man) == reviewed


def test_unusable_spans_survive_save_and_reimport(tmp_path):
    dep = "2026-11-26_apfo-005"
    (tmp_path / br.NOTES_SUBFOLDER).mkdir()
    beats = br.build_beat_table(_events([("heartbeat_auto_detect_accepted", s, 0) for s in (1.0, 2.0)]))
    unusable = [(_ns(5.0), _ns(9.5)), (_ns(20.0), _ns(21.25))]
    br.write_gui_notes(br.gui_notes_path(tmp_path, dep), br.gui_note_rows(beats, [], {}, TZ, None, unusable=unusable))
    man = br.manual_events_from_notes(tmp_path, dep, TZ)
    assert br.spans_from_events(man, br.UNUSABLE) == unusable
    ev = br.replace_manual_events(_events([("dive", 0.0, 50)]), beats, [], TZ, unusable=unusable)
    assert br.spans_from_events(ev, br.UNUSABLE) == unusable and (ev["key"] == "dive").sum() == 1


def test_stray_auto_beats_inside_checked_ecg():
    """After a step-05 re-run: an unmarked auto beat between two manual beats one RR apart, or inside a reviewed
    span, is stray; one in a long (unchecked-looking) manual gap or outside checked ECG is left alone."""
    man = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 9.0]               # 5 -> 8 s is a 3 s gap (> 1.5 x RR): not tight
    rows = [("heartbeat_auto_detect_accepted", s, 0) for s in man]
    rows += [("heartbeat_manual_ok", s, 0) for s in man]
    rows += [("heartbeat_auto_detect_accepted", s, 0) for s in (2.5, 6.5, 12.0, 21.0)]
    beats = br.build_beat_table(_events(rows))
    stray = beats["t"].to_numpy()[br.stray_auto_beats(beats, reviewed=[(_ns(20.0), _ns(22.0))], min_rr_ns=int(0.23e9))]
    assert list(stray) == [_ns(2.5), _ns(21.0)]
    # a re-detected auto beat 117 ms from a reviewer-placed beat, inheriting a manual mark, is a duplicate
    rows2 = [("heartbeat_auto_detect_accepted", 30.117, 0), ("heartbeat_manual_ok", 30.117, 0), ("heartbeat_manual_ok", 30.0, 0)]
    b2 = br.build_beat_table(_events(rows2))
    assert list(b2["t"].to_numpy()[br.stray_auto_beats(b2, [], int(0.23e9))]) == [_ns(30.117)]
