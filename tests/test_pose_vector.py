from datetime import datetime

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyologger.process_data.pose_vector import (
    PRESETS,
    quality_gate,
    body_axes,
    core_vector_table,
    start_time_from_filename,
    world_basis,
)

NAMES = ["left_hip", "right_hip", "left_shoulder", "right_shoulder"]
# human trunk in body FLU coordinates (forward = toward head, left, up = dorsal), metres
BODY_FLU = np.array([[0.0, 0.15, 0.0], [0.0, -0.15, 0.0], [0.5, 0.2, 0.0], [0.5, -0.2, 0.0]])
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


def _keypoints(heading: float, pitch: float, roll: float, n: int = 10, camera_pitch_deg: float = 0.0,
               drop: slice | None = None) -> dict:
    """Synthetic MediaPipe-like keypoints for a trunk at a known heading/pitch/roll (aerospace, FRD -> NED)."""
    frd_to_ned = Rotation.from_euler("ZYX", [heading, pitch, roll], degrees=True).as_matrix()
    ned_to_cam = world_basis(camera_pitch_deg).T  # basis rows are n, e, d in camera coords
    cam = (ned_to_cam @ frd_to_ned @ FLU_TO_FRD @ BODY_FLU.T).T
    xyz = np.repeat(cam[None], n, axis=0)
    conf = np.ones((n, len(NAMES)))
    if drop is not None:
        conf[drop] = 0.0
    return dict(names=NAMES, xy=xyz[..., :2] * 400 + 500, conf=conf, xyz=xyz, t=np.arange(n) / 30.0, fps=30.0,
                skeleton=[])


def _table(kp: dict, camera_pitch_deg: float = 0.0):
    return core_vector_table(kp, PRESETS["human"], min_conf=0.3, smooth=1, max_gap=5,
                             camera_pitch_deg=camera_pitch_deg)


def test_prone_head_toward_camera_is_zero() -> None:
    df = _table(_keypoints(0, 0, 0))
    np.testing.assert_allclose(df[["heading_deg", "pitch_deg", "roll_deg"]], 0.0, atol=1e-6)
    np.testing.assert_allclose(df[["fwd_n", "left_e", "up_u"]], [[1.0, -1.0, 1.0]] * len(df), atol=1e-9)


def test_standing_facing_camera_is_pitch_90() -> None:
    """Standing, chest to camera: forward (head) is world-up, left is image-right, dorsal points away."""
    df = _table(_keypoints(0, 90, 0))
    np.testing.assert_allclose(df.pitch_deg, 90.0, atol=1e-6)
    np.testing.assert_allclose(df[["fwd_u", "left_e", "up_n"]], [[1.0, -1.0, -1.0]] * len(df), atol=1e-9)
    r = df.iloc[0]
    assert r.fwd_tip_y < r.centre_y and abs(r.fwd_tip_x - r.centre_x) < 1e-6
    assert r.left_tip_x > r.centre_x and abs(r.left_tip_y - r.centre_y) < 1e-6
    np.testing.assert_allclose([r.up_tip_x, r.up_tip_y], [r.centre_x, r.centre_y], atol=1e-6)


@pytest.mark.parametrize("hpr", [(90, 0, 0), (-90, 0, 0), (35, -20, 10), (-150, 30, -40), (10, 0, 60)])
def test_recovers_known_orientation(hpr: tuple[float, float, float]) -> None:
    df = _table(_keypoints(*hpr))
    np.testing.assert_allclose(df[["heading_deg", "pitch_deg", "roll_deg"]].iloc[0], hpr, atol=1e-6)


def test_heading_plus_90_faces_image_left() -> None:
    r = _table(_keypoints(90, 0, 0)).iloc[0]
    assert r.fwd_tip_x < r.centre_x


def test_camera_pitch_is_removed() -> None:
    df = _table(_keypoints(20, -10, 5, camera_pitch_deg=25), camera_pitch_deg=25)
    np.testing.assert_allclose(df[["heading_deg", "pitch_deg", "roll_deg"]].iloc[0], (20, -10, 5), atol=1e-6)


def test_quaternion_matches_angles_and_gaps_fill() -> None:
    hpr = (35, -20, 10)
    df = _table(_keypoints(*hpr, n=20, drop=slice(8, 11)))
    assert df.heading_deg.notna().all()
    q = df[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy()
    expected = Rotation.from_euler("ZYX", hpr, degrees=True)
    assert np.degrees((Rotation.from_quat(q) * expected.inv()).magnitude()).max() < 1e-6
    np.testing.assert_allclose(df.core_conf.iloc[9], 0.0)


def test_body_axes_forward_core_and_degenerate() -> None:
    core, left = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0.3, 1.0, 0.0], [0.0, 3.0, 0.0]])
    f, lat, u = body_axes(core, left, "forward")
    np.testing.assert_allclose([f[0], lat[0], u[0]], np.eye(3), atol=1e-12)
    assert np.isnan(u[1]).all()
    with pytest.raises(ValueError, match="core_axis"):
        body_axes(core, left, "sideways")


def test_core_angle_convention_up_is_plus_90() -> None:
    df = _table(_keypoints(0, 90, 0, n=3))
    np.testing.assert_allclose(df.core_angle_deg, 90.0)


def test_missing_keypoint_lists_available() -> None:
    with pytest.raises(KeyError, match="available"):
        core_vector_table(_keypoints(0, 0, 0, n=3), dict(PRESETS["human"], tail=["pelvis"]), min_conf=0.3,
                          smooth=1, max_gap=5)


def test_start_time_from_filename() -> None:
    name = "2026-10-24_hosa-001_IP-01_2026-10-24_10-59-55_11-00-17.mp4"
    assert start_time_from_filename(name) == datetime(2026, 10, 24, 10, 59, 55)
    assert start_time_from_filename("clip.mp4") is None


def test_gate_manual_exclusion() -> None:
    kp = _keypoints(0, 0, 0, n=12)
    _, qc = quality_gate(kp, PRESETS["human"], min_conf=0.3, exclude_intervals_s=[(0.0, 0.1)])
    assert (qc[:4] == "excluded_manual").all() and (qc[4:] == "ok").all()  # t = 0, 1/30, 2/30, 3/30
    with pytest.raises(ValueError, match="start < end"):
        quality_gate(kp, PRESETS["human"], min_conf=0.3, exclude_intervals_s=[(1.0, 0.5)])


def test_gate_rejects_isolated_flip_and_gap_fills_it() -> None:
    kp = _keypoints(0, 90, 0, n=30)  # standing
    flipped = _keypoints(0, -90, 0, n=30)  # upside down (head-down), e.g. a misread close-up
    for key in ("xy", "xyz"):
        kp[key][15] = flipped[key][15]
    _, qc = quality_gate(kp, PRESETS["human"], min_conf=0.3)
    assert qc[15] == "inconsistent_orientation" and (qc[np.arange(30) != 15] == "ok").all()
    df = _table(kp)
    assert df.pitch_deg.iloc[15] == pytest.approx(90, abs=1e-6)  # bridged from accepted neighbours


def test_gate_drops_isolated_detection() -> None:
    kp = _keypoints(0, 90, 0, n=30, drop=slice(0, 30))
    kp["conf"][10] = 1.0  # a single detection surrounded by misses
    _, qc = quality_gate(kp, PRESETS["human"], min_conf=0.3)
    assert qc[10] == "inconsistent_orientation"
