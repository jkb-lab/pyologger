import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from pyologger.process_data.video_tag_sync import (
    apply_offsets,
    body_axes_matrix,
    circular_mean_offset,
    estimate_time_offset,
    sample_tag,
    tag_orientation,
    three_quaternions,
)

AXES = {"forward": "+z", "left": "+x", "up": "+y"}
INCLINATION = np.radians(-80.0)  # McMurdo-like steep field: mostly vertical


def _tag_frames(hpr: np.ndarray, fs: float = 32.0, t0: str = "2026-10-24 11:00:00") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic animal-frame acc/mag for a body at heading/pitch/roll (head-forward convention, magnetic)."""
    body_in_tag = body_axes_matrix(AXES)  # rows f, l, u in tag coords
    frd_in_tag = np.stack([body_in_tag[0], -body_in_tag[1], -body_in_tag[2]], axis=1)  # columns F, R, D
    up_ned = np.array([0.0, 0.0, -1.0])
    field_ned = np.array([np.cos(INCLINATION), 0.0, -np.sin(INCLINATION)])
    acc, mag = [], []
    for h, p, r in hpr:
        ned_from_frd = Rotation.from_euler("ZYX", [h, p, r], degrees=True).as_matrix()
        tag_from_ned = frd_in_tag @ ned_from_frd.T
        acc.append(tag_from_ned @ up_ned)
        mag.append(tag_from_ned @ field_ned * 50)
    idx = pd.date_range(t0, periods=len(hpr), freq=pd.Timedelta(seconds=1 / fs), tz="Antarctica/McMurdo")
    return (pd.DataFrame(acc, columns=["ax", "ay", "az"], index=idx),
            pd.DataFrame(mag, columns=["mx", "my", "mz"], index=idx))


def test_body_axes_matrix_rejects_left_handed() -> None:
    np.testing.assert_allclose(body_axes_matrix(AXES), [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="right-handed"):
        body_axes_matrix({"forward": "+z", "left": "+x", "up": "-y"})


def test_standing_reads_pitch_90_and_prone_reads_zero() -> None:
    acc, mag = _tag_frames(np.array([[0, 90, 0], [0, 0, 0]]))
    acc.iloc[0] = [0, 0, 1]  # standing on a step-03-levelled tag: static acc on +z
    out = tag_orientation(acc, mag, AXES, static_window_s=0)
    assert out.pitch_deg.iloc[0] == pytest.approx(90, abs=1e-6)
    np.testing.assert_allclose(out[["heading_deg", "pitch_deg", "roll_deg"]].iloc[1], 0, atol=1e-6)


@pytest.mark.parametrize("hpr", [(30, -20, 40), (-120, 45, -10), (170, 10, 170)])
def test_tag_orientation_recovers_known_pose(hpr: tuple[float, float, float]) -> None:
    acc, mag = _tag_frames(np.array([hpr] * 4))
    out = tag_orientation(acc, mag, AXES, static_window_s=0)
    np.testing.assert_allclose(out[["heading_deg", "pitch_deg", "roll_deg"]].iloc[0], hpr, atol=1e-6)


def test_apply_offsets_adds_heading_and_roll() -> None:
    acc, mag = _tag_frames(np.array([[10, 20, 30]] * 4))
    out = apply_offsets(tag_orientation(acc, mag, AXES, static_window_s=0), 25, -15)
    np.testing.assert_allclose(out[["heading_deg", "pitch_deg", "roll_deg"]].iloc[0], (35, 20, 15), atol=1e-6)


def test_circular_mean_offset_wraps() -> None:
    assert circular_mean_offset(np.array([179.0, -179.0]), np.array([0.0, 0.0])) == pytest.approx(180, abs=1e-6)


def test_time_offset_recovered() -> None:
    t = np.arange(0, 40, 1 / 32)
    pitch = 40 * np.sin(2 * np.pi * t / 7) + 20 * np.sin(2 * np.pi * t / 2.3)
    acc, mag = _tag_frames(np.column_stack([np.zeros_like(t), pitch, np.zeros_like(t)]))
    tag = tag_orientation(acc, mag, AXES, static_window_s=0)
    shift = 3.25  # tag clock is ahead of the video clock
    video_t = np.arange(10, 30, 1 / 30)
    video = pd.DataFrame({"datetime": tag.index[0] + pd.to_timedelta(video_t - shift, unit="s"),
                          "pitch_deg": np.interp(video_t, t, pitch)})
    off, err = estimate_time_offset(video, tag, max_offset_s=6, step_s=1 / 32)
    assert off == pytest.approx(shift, abs=1 / 32) and err < 1.0


def test_sample_tag_outside_record_is_nan() -> None:
    acc, mag = _tag_frames(np.zeros((64, 3)))
    tag = tag_orientation(acc, mag, AXES, static_window_s=0)
    times = pd.DatetimeIndex([tag.index[10], tag.index[-1] + pd.Timedelta(seconds=5)])
    out = sample_tag(tag, times)
    assert out.pitch_deg.notna().tolist() == [True, False]


def test_three_quaternion_standing_facing_camera() -> None:
    """Standing (pitch 90), heading 0: model head -> three +y, chest -> three +z (toward the viewer)."""
    q = Rotation.from_euler("ZYX", [0, 90, 0], degrees=True).as_quat()[None]
    m = Rotation.from_quat(three_quaternions(q)).as_matrix()[0]
    np.testing.assert_allclose(m @ [0, 1, 0], [0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(m @ [0, 0, 1], [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(m @ [1, 0, 0], [1, 0, 0], atol=1e-9)  # its left = viewer's right


def _axis_angle(axis: list[float], deg: float) -> Rotation:
    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, dtype=float))


@pytest.mark.parametrize("hpr", [(0, 0, 0), (30, 0, 0), (0, 40, 0), (0, 0, 50), (35, -20, 60), (-150, 75, -110)])
def test_three_quaternion_is_roll_then_pitch_then_heading(hpr: tuple[float, float, float]) -> None:
    """Same composition as the EcoPhysVideoViz / LifeInTheDeep viewers: starting from the reference pose
    (prone, head toward the camera), roll about the body's forward axis first, then pitch about its right axis,
    then heading about the vertical, all about the fixed reference axes in Three.js world
    (x = image right, y = up, z = toward camera)."""
    h, p, r = hpr
    reference = _axis_angle([1, 0, 0], 90)  # model head (+y) -> +z toward camera, chest (+z) -> down
    roll = _axis_angle([0, 0, 1], r)        # about forward (+z); + = right side down
    pitch = _axis_angle([-1, 0, 0], p)      # about the body's right (-x, image left); + = head up
    heading = _axis_angle([0, -1, 0], h)    # about down (-y); + = clockwise seen from above
    expected = heading * pitch * roll * reference
    q = Rotation.from_euler("ZYX", hpr, degrees=True).as_quat()[None]
    got = Rotation.from_quat(three_quaternions(q))[0]
    assert np.degrees((got * expected.inv()).magnitude()) < 1e-6
