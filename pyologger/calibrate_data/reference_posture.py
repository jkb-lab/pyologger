"""Prepare a known horizontal posture for the existing tag rotation."""

import numpy as np


def horizontal_reference_abar0(
    measured_acc: np.ndarray, expected_animal_acc_unit_vector: list[float]
) -> np.ndarray:
    """Return a belly-horizontal equivalent, including for back-horizontal rests.

    A gravity reference alone cannot resolve mounting yaw. General nonhorizontal
    target vectors require a separate rotation method and are rejected here.
    """
    measured = np.asarray(measured_acc, dtype=float)
    expected = np.asarray(expected_animal_acc_unit_vector, dtype=float)
    if measured.shape != (3,) or not np.isfinite(measured).all() or np.linalg.norm(measured) == 0:
        raise ValueError("Reference posture requires a finite, nonzero acceleration vector of length 3")
    if expected.shape != (3,) or not (
        np.array_equal(expected, [0, 0, 1]) or np.array_equal(expected, [0, 0, -1])
    ):
        raise ValueError("Horizontal reference posture requires expected animal acceleration [0, 0, 1] or [0, 0, -1]")
    return measured * expected[2]


def upright_yaw_rotation(levelled_upright_acc: np.ndarray) -> np.ndarray:
    """Resolve yaw toward -x (pitch up in step 03), preserving the dorsal axis.

    The primary horizontal reference remains exact. Nonorthogonality between
    the two measured postures remains visible as residual upright pitch error.
    """
    v = np.asarray(levelled_upright_acc, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v[:2]) < 1e-8 * np.linalg.norm(v):
        raise ValueError("Upright reference must be finite and independent of the horizontal gravity reference")
    angle = np.pi - np.arctan2(v[1], v[0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
