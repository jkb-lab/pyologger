"""Merge video pose orientation (step V1) with tag-derived orientation recorded at the same time.

Both sides are expressed in the same body convention as ``pose_vector`` (forward / left / up, heading / pitch /
roll in aerospace intrinsic Z-Y-X order, body FRD -> world NED):

  video  world = camera-relative (n = toward camera), from MediaPipe 3D landmarks.
  tag    world = magnetic (n = magnetic north), from the animal-frame ``corrected_acc`` / ``corrected_mag``
         (step 03). Static acceleration gives up; the horizontal part of the field gives north. No Euler
         angles are used to build the frame (tagtools ``body_axes`` style), so the tag frame has no gimbal lock.

Which tag axis is the body forward / left / up is a per-deployment declaration (``tag_body_axes``), e.g.
``{forward: "+z", left: "+x", up: "+y"}`` when step 03 levelled the tag on a standing human (tag z = head).

Free parameters, fitted on the overlap and reported (never silently assumed):
  time offset     tag clock - video clock, minimising median |pitch difference| (pitch has no other free
                  parameter)
  heading offset  camera azimuth relative to magnetic north (rotation of the world about up)
  roll offset     rotation of the tag about the body forward axis (tag orientation in its housing)
Pitch is compared with no fitted rotation at all, so it is the direct test of agreement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from pyologger.process_data.pose_vector import orientation_from_world_axes

AXIS_LETTERS = {"x": 0, "y": 1, "z": 2}
# FRD body -> NED world (aerospace) to Three.js world (x = -e, y = up, z = n = toward camera) ...
NED_TO_THREE = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
# ... and a glTF model (x = its left, y = head, z = chest) to body FRD (head-forward convention)
MODEL_TO_FRD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
PITCH_LIMIT_FOR_HEADING_ROLL = 60.0  # heading/roll offsets are fitted only where both |pitch| are below this
PITCH_AGREEMENT_FOR_OFFSETS = 20.0  # ... and where video and tag pitch agree within this (same posture)


def body_axes_matrix(tag_body_axes: dict[str, str]) -> np.ndarray:
    """Rows = body forward, left, up as unit vectors in tag coordinates, from e.g. {"forward": "+z", ...}."""
    rows = []
    for key in ("forward", "left", "up"):
        spec = tag_body_axes[key]
        if len(spec) != 2 or spec[0] not in "+-" or spec[1] not in AXIS_LETTERS:
            raise ValueError(f"tag_body_axes.{key} must look like '+x' or '-z', got {spec!r}")
        v = np.zeros(3)
        v[AXIS_LETTERS[spec[1]]] = 1.0 if spec[0] == "+" else -1.0
        rows.append(v)
    m = np.array(rows)
    if not np.isclose(np.linalg.det(m), 1.0):
        raise ValueError(f"tag_body_axes {tag_body_axes} is not a right-handed frame (forward x left must = up)")
    return m


def tag_orientation(acc: pd.DataFrame, mag: pd.DataFrame, tag_body_axes: dict[str, str],
                    static_window_s: float) -> pd.DataFrame:
    """Per-sample tag orientation (magnetic world) from animal-frame acc ``ax/ay/az`` and mag ``mx/my/mz``.

    Both frames are indexed by the same tz-aware datetimes. Static acceleration = centred rolling mean over
    ``static_window_s`` (the same low-pass is applied to mag so both share a delay).
    """
    if not acc.index.equals(mag.index):
        raise ValueError("corrected_acc and corrected_mag must share timestamps")
    fs = 1.0 / np.median(np.diff(acc.index.asi8)) * 1e9
    win = max(1, int(round(static_window_s * fs)))
    a = acc[["ax", "ay", "az"]].rolling(win, center=True, min_periods=1).mean().to_numpy()
    m = mag[["mx", "my", "mz"]].rolling(win, center=True, min_periods=1).mean().to_numpy()
    up = a / np.linalg.norm(a, axis=1, keepdims=True)
    north = m - np.sum(m * up, axis=1, keepdims=True) * up
    north /= np.linalg.norm(north, axis=1, keepdims=True)
    east = np.cross(north, up)
    world = np.stack([north, east, -up], axis=1)  # rows n, e, d in tag coordinates, per sample
    f, lft, u = (world @ v for v in body_axes_matrix(tag_body_axes))
    out = orientation_from_world_axes(f, lft, u)
    out.index = acc.index
    return out


def _rotations(df: pd.DataFrame) -> Rotation:
    return Rotation.from_quat(df[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy())


def _angles(rot: Rotation) -> np.ndarray:
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Gimbal lock detected")
        return rot.as_euler("ZYX", degrees=True)


def sample_tag(tag: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Tag orientation at ``times`` (slerp between samples); rows outside the tag record are NaN."""
    t_tag = tag.index.asi8.astype(float)
    t = times.asi8.astype(float)
    inside = (t >= t_tag[0]) & (t <= t_tag[-1])
    q = np.full((len(t), 4), np.nan)
    if inside.any():
        q[inside] = Slerp(t_tag, _rotations(tag))(t[inside]).as_quat()
    out = pd.DataFrame(q, columns=["quat_x", "quat_y", "quat_z", "quat_w"], index=times)
    e = np.full((len(t), 3), np.nan)
    if inside.any():
        e[inside] = _angles(Rotation.from_quat(q[inside]))
    out["heading_deg"], out["pitch_deg"], out["roll_deg"] = e[:, 0], e[:, 1], e[:, 2]
    return out


def estimate_time_offset(video: pd.DataFrame, tag: pd.DataFrame, max_offset_s: float,
                         step_s: float) -> tuple[float, float]:
    """Offset (s) to add to video timestamps that minimises the median absolute pitch difference (video - tag).

    Pitch has no free rotation, so absolute agreement is the right criterion; the median keeps frames where the
    video pose is wrong (subject partly out of frame) from steering the fit. Correlation is NOT used: it rewards
    offsets where the tag barely moves. Returns (offset_s, median_abs_pitch_error_deg).
    """
    valid = video.pitch_deg.notna().to_numpy()
    if valid.sum() < 10:
        raise ValueError(f"only {valid.sum()} video frames have a pitch; cannot estimate the time offset")
    times = pd.DatetimeIndex(video.datetime[valid])
    video_pitch = video.pitch_deg.to_numpy()[valid]
    tag_t, tag_pitch = tag.index.asi8.astype(float), tag.pitch_deg.to_numpy()
    best = (np.nan, np.inf)
    for off in np.arange(-max_offset_s, max_offset_s + step_s / 2, step_s):
        t = (times + pd.Timedelta(seconds=float(off))).asi8.astype(float)
        p = np.interp(t, tag_t, tag_pitch, left=np.nan, right=np.nan)
        ok = ~np.isnan(p)
        if ok.sum() < 0.9 * len(p):  # require the tag to cover the clip at this offset
            continue
        err = float(np.median(np.abs(video_pitch[ok] - p[ok])))
        if err < best[1]:
            best = (float(off), err)
    if np.isnan(best[0]):
        raise ValueError("tag record does not cover the video at any tested time offset")
    return best


def circular_mean_offset(a_deg: np.ndarray, b_deg: np.ndarray) -> float:
    """Mean of (a - b) on the circle, degrees in (-180, 180]."""
    d = np.radians(a_deg - b_deg)
    return float(np.degrees(np.arctan2(np.nanmean(np.sin(d)), np.nanmean(np.cos(d)))))


def wrap180(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def apply_offsets(tag: pd.DataFrame, heading_offset_deg: float, roll_offset_deg: float) -> pd.DataFrame:
    """Rotate the tag world about up by the heading offset and the tag body about forward by the roll offset."""
    out = tag.copy()
    ok = out.quat_w.notna().to_numpy()
    rot = (Rotation.from_euler("Z", heading_offset_deg, degrees=True) * _rotations(out[ok])
           * Rotation.from_euler("X", roll_offset_deg, degrees=True))
    out.loc[ok, ["quat_x", "quat_y", "quat_z", "quat_w"]] = rot.as_quat()
    out.loc[ok, ["heading_deg", "pitch_deg", "roll_deg"]] = _angles(rot)
    return out


def fit_heading_roll_offsets(video: pd.DataFrame, tag_at_video: pd.DataFrame) -> tuple[float, float, int]:
    """Constant heading / roll offsets (video - tag) over frames where both pitches are away from +-90 and agree
    within PITCH_AGREEMENT_FOR_OFFSETS (frames where the two disagree on posture would bias the offsets)."""
    vp, tp = video.pitch_deg.to_numpy(), tag_at_video.pitch_deg.to_numpy()
    with np.errstate(invalid="ignore"):
        level = ((np.abs(vp) < PITCH_LIMIT_FOR_HEADING_ROLL) & (np.abs(tp) < PITCH_LIMIT_FOR_HEADING_ROLL)
                 & (np.abs(vp - tp) < PITCH_AGREEMENT_FOR_OFFSETS))
    if level.sum() < 10:
        raise ValueError(f"only {level.sum()} frames have |pitch| < {PITCH_LIMIT_FOR_HEADING_ROLL} in both video "
                         f"and tag with pitch agreeing within {PITCH_AGREEMENT_FOR_OFFSETS}; heading/roll offsets "
                         "cannot be fitted")
    v, t = video[level], tag_at_video[level]
    return (circular_mean_offset(v.heading_deg.to_numpy(), t.heading_deg.to_numpy()),
            circular_mean_offset(v.roll_deg.to_numpy(), t.roll_deg.to_numpy()), int(level.sum()))


def three_quaternions(quat_frd_to_ned: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) that orients a glTF model (x = left, y = head, z = chest) in Three.js world."""
    out = np.full_like(quat_frd_to_ned, np.nan)
    ok = ~np.isnan(quat_frd_to_ned).any(axis=1)
    if ok.any():
        m = NED_TO_THREE @ Rotation.from_quat(quat_frd_to_ned[ok]).as_matrix() @ MODEL_TO_FRD
        out[ok] = Rotation.from_matrix(m).as_quat()
    return out
