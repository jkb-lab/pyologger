from unittest.mock import patch

import numpy as np
import pytest

from pyologger.calibrate_data.reference_posture import horizontal_reference_abar0, upright_yaw_rotation
from pyologger.calibrate_data.tag2animal import levelling_rotation, orientation_and_heading_correction

INCLINATION_DEG = -80.0   # McMurdo-like: field points up
DECLINATION_DEG = 140.0
F_NAV = np.array([0.0, 0.0, 1.0])  # specific force in [north, east, up]
M_NAV = np.array([np.cos(np.radians(INCLINATION_DEG)), 0.0, -np.sin(np.radians(INCLINATION_DEG))])  # magnetic north


def animal_fru(p: float, r: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Specific force and field in the tagtools FRU animal frame for pitch p (nose up +), roll r (right side up +),
    magnetic heading h (clockwise from magnetic north), all radians."""
    fwd = np.array([np.cos(p) * np.cos(h), np.cos(p) * np.sin(h), np.sin(p)])
    up0 = np.array([-np.sin(p) * np.cos(h), -np.sin(p) * np.sin(h), np.cos(p)])
    right0 = np.cross(up0, fwd)
    right = np.cos(r) * right0 + np.sin(r) * up0
    up = -np.sin(r) * right0 + np.cos(r) * up0
    R = np.column_stack([fwd, right, up])
    return R.T @ F_NAV, R.T @ M_NAV


def rot(axis: int, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    out = np.eye(3)
    out[i, i], out[i, j], out[j, i], out[j, j] = c, -s, s, c
    return out


def tag_readings(truth: np.ndarray, s: int, f: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-handed sensor, +x toward the head (f=+1) or the tail (f=-1), z dorsal, rolled 35 deg on the animal
    (a tilt the calm-horizontal levelling undoes exactly for either sign); reports s * specific force."""
    mount = rot(0, np.radians(-35))
    A, M = [], []
    for p, r, h in truth:
        a, m = animal_fru(p, r, h)
        to_sensor = lambda v: mount @ np.array([f * v[0], -f * v[1], v[2]])  # FRU -> (x fwd/aft, y, z up)  # noqa: E731
        A.append(s * to_sensor(a))
        M.append(to_sensor(m))
    return np.array(A), np.array(M)


def field_patch():
    calculator = patch("pyologger.calibrate_data.tag2animal.MagneticFieldCalculator")
    return calculator


def run_case(s: int, f: int, depth_rate: np.ndarray, truth: np.ndarray, upright: bool = False):
    A, M = tag_readings(truth, s, f)
    abar0 = tag_readings(np.array([[0.0, 0.0, 0.0]]), s, f)[0][0]
    upright_acc = tag_readings(np.array([[np.pi / 2 - 1e-6, 0.0, 0.0]]), s, f)[0][0] if upright else None
    with field_patch() as calculator:
        calculator.return_value.calculate.return_value = {"field-value": {
            "declination": {"value": DECLINATION_DEG}, "inclination": {"value": INCLINATION_DEG}}}
        return orientation_and_heading_correction(abar0, A, M, -77.8, 166.5, depth_rate, gyr_data=None,
                                                  upright_reference_acc=upright_acc)


def dive_truth(n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Descent (nose down, depth increasing) then ascent, with roll and turning heading."""
    t = np.linspace(0, 1, n)
    pitch = np.where(t < 0.5, -0.9, 0.7) + 0.1 * np.sin(20 * t)
    roll = 0.4 * np.sin(7 * t)
    heading = 2 * np.pi * t
    depth_rate = -1.5 * np.sin(pitch)  # descending (positive) when pitch < 0
    return np.column_stack([pitch, roll, heading]), depth_rate


@pytest.mark.parametrize("s", [1, -1])
@pytest.mark.parametrize("f", [1, -1])
def test_tagtools_angles_for_any_sensor_convention_and_mounting(s: int, f: int) -> None:
    truth, depth_rate = dive_truth()
    pitch, roll, heading, _, _, frame = run_case(s, f, depth_rate, truth)
    assert (frame["acc_sign"], frame["forward_sign"]) == (s, f)
    np.testing.assert_allclose(pitch, np.degrees(truth[:, 0]), atol=1e-6)
    np.testing.assert_allclose(roll, np.degrees(truth[:, 1]), atol=1e-6)
    dh = (heading - (np.degrees(truth[:, 2]) + DECLINATION_DEG) + 180) % 360 - 180
    np.testing.assert_allclose(dh, 0, atol=1e-6)
    assert np.median(pitch[depth_rate > 0]) < 0 < np.median(pitch[depth_rate < 0])


@pytest.mark.parametrize("s", [1, -1])
@pytest.mark.parametrize("f", [1, -1])
def test_upright_reference_resolves_forward_without_dives(s: int, f: int) -> None:
    truth, _ = dive_truth()
    pitch, _, _, _, _, frame = run_case(s, f, np.full(len(truth), np.nan), truth, upright=True)
    assert frame["forward_source"] == "upright reference posture"
    np.testing.assert_allclose(pitch, np.degrees(truth[:, 0]), atol=1e-4)


def test_no_upright_and_no_dives_fails() -> None:
    truth, _ = dive_truth()
    with pytest.raises(ValueError, match="which tag end is forward"):
        run_case(1, 1, np.full(len(truth), np.nan), truth)


def test_levelling_maps_reference_to_plus_z() -> None:
    measured = np.array([-0.166357, 0.674706, 0.287830])
    for sign in (1, -1):
        abar0 = horizontal_reference_abar0(measured, [0, 0, sign])
        levelled = measured @ levelling_rotation(abar0)
        np.testing.assert_allclose(levelled / np.linalg.norm(measured), [0, 0, sign], atol=1e-12)


def test_upright_yaw_puts_nose_up_on_minus_x() -> None:
    back = np.array([-0.166357, 0.674706, 0.287830])
    upright = np.array([-0.823227, 0.166411, -0.579187])
    W = levelling_rotation(-back, upright)
    levelled = upright @ W
    assert levelled[1] == pytest.approx(0, abs=1e-12)
    assert levelled[0] < 0
    np.testing.assert_allclose((-back) @ W / np.linalg.norm(back), [0, 0, 1], atol=1e-12)


@pytest.mark.parametrize('measured,expected', [
    ([0, 0, 0], [0, 0, 1]),
    ([np.nan, 1, 1], [0, 0, -1]),
    ([1, 2, 3], [1, 0, 0]),
])
def test_invalid_reference_fails(measured: list[float], expected: list[float]) -> None:
    with pytest.raises(ValueError):
        horizontal_reference_abar0(np.array(measured), expected)


def test_parallel_reference_is_rejected() -> None:
    with pytest.raises(ValueError, match='independent'):
        upright_yaw_rotation(np.array([0.0, 0.0, 1.0]))
