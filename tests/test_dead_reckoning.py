import numpy as np
import pytest

from pyologger.process_data.dead_reckoning import (
    a2pr,
    body_axes,
    fir_nodelay,
    fit_tracks,
    fix_offset_3d,
    frame_to_fru,
    htrack,
    lalo2llf,
    llf2lalo,
    m2h,
    ptrack,
)

FS = 32.0
INCLINATION = np.radians(-80.0)  # McMurdo: field points up out of the ground


def _level_AM(heading_rad: np.ndarray, pitch_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """FRU A and M for a body at the given heading (and pitch), in a field of the given inclination."""
    n = len(heading_rad)
    b, v = np.cos(INCLINATION), -np.sin(INCLINATION)  # horizontal (north) and up components
    north_body = np.column_stack([np.cos(heading_rad), -np.sin(heading_rad), np.zeros(n)])
    M = b * north_body + v * np.array([0, 0, 1.0])
    A = np.tile([0.0, 0.0, 1.0], (n, 1))
    if pitch_rad:  # rotate both vectors into a nose-up pitched body (rotation about the right axis)
        c, s = np.cos(pitch_rad), np.sin(pitch_rad)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        A, M = A @ R.T, M @ R.T
    return A, M


def test_fir_nodelay_passes_dc_and_has_no_delay() -> None:
    t = np.arange(0, 60, 1 / FS)
    x = 2.0 + np.sin(2 * np.pi * 0.05 * t)
    y = fir_nodelay(x, int(4 * FS / 0.2), 0.2 / (FS / 2))
    mid = slice(len(t) // 4, 3 * len(t) // 4)
    np.testing.assert_allclose(y[mid], x[mid], atol=0.02)  # 0.05 Hz well inside the 0.2 Hz pass band, no lag


def test_a2pr_level_and_nose_up() -> None:
    p, r = a2pr(np.array([[0, 0, 1.0], [np.sin(0.3), 0, np.cos(0.3)]]))
    np.testing.assert_allclose(p, [0, 0.3], atol=1e-12)
    np.testing.assert_allclose(r, [0, 0], atol=1e-12)


@pytest.mark.parametrize("pitch", [0.0, 0.4, -0.6])
def test_m2h_recovers_heading_with_tilt(pitch: float) -> None:
    h = np.radians(np.array([0, 45, 90, 170, -100]))
    A, M = _level_AM(h, pitch)
    np.testing.assert_allclose(np.angle(np.exp(1j * (m2h(M, A, FS, None) - h))), 0, atol=1e-9)


def test_body_axes_forward_axis_in_navigation_frame() -> None:
    A, M = _level_AM(np.radians(np.array([0.0, 90.0])))
    W = body_axes(A, M, FS, None)
    np.testing.assert_allclose(W["x"], [[1, 0, 0], [0, 1, 0]], atol=1e-9)  # north, then east
    np.testing.assert_allclose(W["z"], [[0, 0, 1], [0, 0, 1]], atol=1e-9)


def test_htrack_and_ptrack_straight_line_east() -> None:
    n = 320
    A, M = _level_AM(np.full(n, np.pi / 2))
    T, hd = htrack(A, M, 1.5, FS, fc=None)
    np.testing.assert_allclose(T[-1], [0, 1.5 * n / FS], atol=1e-9)
    np.testing.assert_allclose(hd, np.pi / 2, atol=1e-9)
    T3 = ptrack(A, M, 1.5, FS, fc=None)
    np.testing.assert_allclose(T3[-1], [0, 1.5 * n / FS, 0], atol=1e-9)


def test_htrack_heading_offset_rotates_track() -> None:
    A, M = _level_AM(np.zeros(64))
    T, _ = htrack(A, M, 1.0, FS, fc=None, heading_offset_rad=np.pi / 2)
    assert T[-1, 1] > 0 and abs(T[-1, 0]) < 1e-9


def test_fix_offset_3d_recovers_hard_iron_offset() -> None:
    rng = np.random.default_rng(0)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    true_offset = np.array([1.2, -0.7, 0.4])
    X = 5 * u + true_offset
    Y, off = fix_offset_3d(X)
    np.testing.assert_allclose(off, -true_offset, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(Y, axis=1), 5, atol=1e-9)


def test_fix_offset_3d_rejects_poor_coverage() -> None:
    t = np.linspace(0, 2 * np.pi, 200)
    with pytest.raises(ValueError, match="condition"):
        fix_offset_3d(np.column_stack([np.cos(t), np.sin(t), np.full_like(t, 3.0)]))  # one plane only


def test_lalo2llf_round_trip_and_scale() -> None:
    pt = np.array([-77.847254, 166.667257])
    trk = pt + np.array([[0, 0], [1 / 60, 0], [0.001, 0.002]])
    NE = lalo2llf(trk, pt)
    assert NE[1, 0] == pytest.approx(1852.0)  # one minute of latitude = 1 nautical mile
    np.testing.assert_allclose(llf2lalo(NE, pt), trk, atol=1e-12)


def test_fit_tracks_passes_through_fixes() -> None:
    D = np.cumsum(np.tile([[0.1, 0.0]], (100, 1)), axis=0)
    P = np.array([[0.0, 0.0], [5.0, 3.0], [9.0, 5.0]])
    Tfix = np.array([0.0, 4.0, 8.0])  # seconds, fs = 10 Hz
    Dfit, C, Tc = fit_tracks(P, Tfix, D, 10.0)
    np.testing.assert_allclose(Dfit[[0, 40, 80]], P, atol=1e-9)
    assert C.shape == (2, 2) and np.allclose(Tc, [2.0, 6.0])


def test_frame_to_fru_reorders_and_signs() -> None:
    X = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(frame_to_fru(X, {"forward": "+x", "right": "-y", "up": "+z"}), [[1, -2, 3]])
    with pytest.raises(ValueError, match="exactly once"):
        frame_to_fru(X, {"forward": "+x", "right": "+x", "up": "+z"})
