"""Tag -> animal frame (step 03) with tagtools conventions.

The tag is levelled with the calm-horizontal reference ``abar0`` (mean acceleration while the animal lies still and
horizontal, e.g. on the procedure table after the ECG electrodes are plugged in), optionally yawed with an upright
reference posture. ``corrected_acc/mag/gyr`` are the tag data in that LEVELLED frame (unchanged behaviour).

Pitch, roll and heading are then computed in the tagtools animal frame ([forward, right, up] (FRU), navigation
frame [north, east, up]; see tt_a2pr.m / tt_body_axes.m): a level, still animal reads A = [0, 0, +1] g; a
descending animal has NEGATIVE pitch; an animal rolled with its right side up has POSITIVE roll; heading is
clockwise from true north. Two signs relate the levelled frame to FRU and are resolved from the data, not assumed:

  s  accelerometer convention: +1 if the logger reports specific force (+1 g on the axis pointing up),
     -1 if it reports the gravity vector (-1 g on the up axis, e.g. CATS-style [0, 0, -9.8] when level).
     Resolved with the magnetometer: the angle between "up" and the field must match the WMM inclination.
  f  forward axis: +1 if the tag's +x points to the animal's head, -1 if to the tail (tag mounted reversed).
     Resolved by the upright reference posture when given, else by dives (descending = nose down).

With a right-handed sensor:  A_fru = (s f ax, -f ay, az),  M_fru = (f mx, -s f my, s mz)  (levelled frame).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from magnetic_field_calculator import MagneticFieldCalculator

from pyologger.calibrate_data.reference_posture import upright_yaw_rotation
from pyologger.process_data.dead_reckoning import a2pr, body_axes, frame_to_fru

# The magnetometer resolves the accelerometer sign only where the field is clearly inclined and the data agree.
MIN_ABS_INCLINATION_DEG = 20.0
MIN_ABS_DIP_COSINE = 0.2
# Dive evidence for the forward axis: |corr(pitch, depth rate)| below this cannot decide which end is the head.
MIN_ABS_DIVE_PITCH_CORR = 0.1


def levelling_rotation(abar0: np.ndarray, upright_reference_acc: np.ndarray | None = None) -> np.ndarray:
    """Rotation W (tag -> levelled frame, row vectors: X @ W) that maps the calm-horizontal reference onto +z,
    optionally followed by the upright-reference yaw (nose-up acceleration toward -x)."""
    abar = np.asarray(abar0, dtype=float)
    abar = abar / np.linalg.norm(abar)
    p0 = -np.arcsin(abar[0])
    r0 = np.arctan2(abar[1], abar[2])

    def rot_p(p: float) -> np.ndarray:
        return np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])

    def rot_r(r: float) -> np.ndarray:
        return np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])

    W = (rot_p(p0) @ rot_r(r0)).T
    if upright_reference_acc is not None:
        W = W @ upright_yaw_rotation(np.asarray(upright_reference_acc, dtype=float) @ W)
    return W


def fru_axes(s: int, f: int) -> tuple[dict[str, str], dict[str, str]]:
    """frame_to_fru specs (levelled frame -> FRU) for the accelerometer and the magnetometer."""
    sign = lambda k: "+" if k > 0 else "-"  # noqa: E731
    acc = {"forward": f"{sign(s * f)}x", "right": f"{sign(-f)}y", "up": "+z"}
    mag = {"forward": f"{sign(f)}x", "right": f"{sign(-s * f)}y", "up": f"{sign(s)}z"}
    return acc, mag


def acc_sign_from_magnetometer(acc_levelled: np.ndarray, mag_levelled: np.ndarray,
                               inclination_deg: float) -> tuple[int, dict]:
    """s = +1 (specific force) or -1 (gravity vector), from the median cosine between A and M versus the WMM
    inclination (positive = field below the horizon). For specific force, up . M_hat = -sin(inclination)."""
    if abs(inclination_deg) < MIN_ABS_INCLINATION_DEG:
        raise ValueError(f"WMM inclination {inclination_deg:.1f} deg is too shallow to resolve the accelerometer "
                         "sign convention from the magnetometer")
    ok = np.isfinite(acc_levelled).all(1) & np.isfinite(mag_levelled).all(1)
    a = acc_levelled[ok] / np.linalg.norm(acc_levelled[ok], axis=1, keepdims=True)
    m = mag_levelled[ok] / np.linalg.norm(mag_levelled[ok], axis=1, keepdims=True)
    cos_am = float(np.median(np.sum(a * m, axis=1)))
    if abs(cos_am) < MIN_ABS_DIP_COSINE:
        raise ValueError(f"median cos(A, M) = {cos_am:.2f} is too close to 0 to resolve the accelerometer sign "
                         "convention; check the magnetometer calibration / axis map")
    expected = -np.sin(np.radians(inclination_deg))
    s = 1 if np.sign(cos_am) == np.sign(expected) else -1
    dip_deg = float(np.degrees(np.arcsin(np.clip(-s * cos_am, -1, 1))))
    return s, {"median_cos_acc_mag": cos_am, "wmm_inclination_deg": float(inclination_deg),
               "measured_inclination_deg": dip_deg,
               "acc_convention": "specific force (+1 g on up axis)" if s > 0 else "gravity vector (-1 g on up axis)"}


def forward_sign_from_dives(pitch_if_forward_plus_x: np.ndarray, depth_rate: np.ndarray) -> tuple[int | None, dict]:
    """f from dives: pitch must be negative while descending (depth rate > 0). ``depth_rate`` is NaN outside dives.
    Returns (None, evidence) when the dives cannot decide."""
    k = np.isfinite(pitch_if_forward_plus_x) & np.isfinite(depth_rate)
    if k.sum() < 60:
        return None, {"dive_samples": int(k.sum()), "decided": False}
    r = float(np.corrcoef(pitch_if_forward_plus_x[k], depth_rate[k])[0, 1])
    evidence = {"dive_samples": int(k.sum()), "corr_pitch_depth_rate_if_forward_plus_x": r}
    if abs(r) < MIN_ABS_DIVE_PITCH_CORR:
        evidence["decided"] = False
        return None, evidence
    evidence["decided"] = True
    return (1 if r < 0 else -1), evidence


def dive_depth_rate(data_pkl, datetimes: pd.Series) -> np.ndarray:
    """Depth rate (m/s, positive = descending) at ``datetimes`` inside step-01 'dive' events, NaN elsewhere.
    All NaN when the deployment has no depth signal or no dives (then only an upright reference posture can resolve
    which tag end is forward)."""
    t_ns = pd.to_datetime(datetimes).astype("int64").to_numpy()
    out = np.full(len(t_ns), np.nan)
    if "depth" not in data_pkl.signal_data or data_pkl.event_data is None:
        return out
    dives = data_pkl.event_data[data_pkl.event_data["key"] == "dive"]
    if dives.empty:
        return out
    depth = data_pkl.signal_data["depth"]
    d_ns = pd.to_datetime(depth["datetime"]).astype("int64").to_numpy()
    rate = np.interp(t_ns, d_ns, np.gradient(depth["depth"].to_numpy(dtype=float), d_ns / 1e9),
                     left=np.nan, right=np.nan)
    starts = pd.to_datetime(dives["datetime"]).astype("int64").to_numpy()
    ends = starts + (dives["duration"].to_numpy(dtype=float) * 1e9).astype("int64")
    for a, b in zip(np.searchsorted(t_ns, starts), np.searchsorted(t_ns, ends)):
        out[a:b] = rate[a:b]
    return out


def orientation_and_heading_correction(abar0: np.ndarray, acc_data: np.ndarray, mag_data: np.ndarray,
                                       latitude: float, longitude: float, depth_rate: np.ndarray,
                                       gyr_data: np.ndarray | None = None,
                                       upright_reference_acc: np.ndarray | None = None) -> tuple:
    """Level the tag with ``abar0`` and return tagtools pitch, roll and true heading (degrees) plus the levelled
    corrected_acc / corrected_mag (/ corrected_gyr) and a ``frame`` dict recording how the FRU frame was resolved.

    ``depth_rate`` (m/s, positive = descending) on the acc samples, NaN outside dives; used to decide which tag
    end is forward when no upright reference posture is given. Raises if neither can decide.
    """
    W = levelling_rotation(abar0, upright_reference_acc)
    acc_corr = np.asarray(acc_data, dtype=float) @ W
    mag_corr = np.asarray(mag_data, dtype=float) @ W
    gyr_corr = None if gyr_data is None else np.asarray(gyr_data, dtype=float) @ W

    field = MagneticFieldCalculator().calculate(latitude=latitude, longitude=longitude)["field-value"]
    declination_deg = float(field["declination"]["value"])
    inclination_deg = float(field["inclination"]["value"])
    s, frame = acc_sign_from_magnetometer(acc_corr[::10], mag_corr[::10], inclination_deg)

    pitch_plus_x = np.degrees(a2pr(frame_to_fru(acc_corr, fru_axes(s, 1)[0]))[0])
    dive_f, dive_evidence = forward_sign_from_dives(pitch_plus_x, depth_rate)
    frame["dive_evidence"] = dive_evidence
    if upright_reference_acc is not None:
        # upright_yaw_rotation puts nose-up acceleration on -x of the levelled frame: A_x = s f = -1
        f = -s
        frame["forward_source"] = "upright reference posture"
        if dive_f is not None and dive_f != f:
            raise ValueError(f"upright reference posture puts the head at {'+' if f > 0 else '-'}x but dives say "
                             f"{'+' if dive_f > 0 else '-'}x ({dive_evidence}); check the reference windows")
    elif dive_f is not None:
        f = dive_f
        frame["forward_source"] = "dives (descent = nose down)"
    else:
        raise ValueError(f"cannot tell which tag end is forward: no upright_reference_posture and dives are not "
                         f"decisive ({dive_evidence})")
    acc_fru, mag_fru = fru_axes(s, f)
    frame.update(acc_sign=s, forward_sign=f, acc_to_fru=acc_fru, mag_to_fru=mag_fru,
                 declination_deg=declination_deg,
                 convention="tagtools FRU: descending = negative pitch, right side up = positive roll, "
                            "heading clockwise from true north (body_axes forward axis + declination)")

    A = frame_to_fru(acc_corr, acc_fru)
    M = frame_to_fru(mag_corr, mag_fru)
    pitch_rad, roll_rad = a2pr(A)
    good = np.isfinite(A).all(1) & np.isfinite(M).all(1)
    heading_deg = np.full(len(A), np.nan)
    fwd = body_axes(A[good], M[good], fs=1.0, fc=None)["x"]
    heading_deg[good] = (np.degrees(np.arctan2(fwd[:, 1], fwd[:, 0])) + declination_deg) % 360
    pitch_deg, roll_deg = np.degrees(pitch_rad), np.degrees(roll_rad)

    if gyr_corr is not None:
        return pitch_deg, roll_deg, heading_deg, acc_corr, mag_corr, gyr_corr, frame
    return pitch_deg, roll_deg, heading_deg, acc_corr, mag_corr, frame
