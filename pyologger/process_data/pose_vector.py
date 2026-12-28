"""Body axes (forward / left / up) + heading, pitch, roll from video, for any organism.

Pipeline:  video -> keypoints (backend) -> core axis (tail -> head) + lateral axis (right -> left)
           -> orthonormal body frame -> per-frame table.
Backends:  mediapipe (humans; 2D + metric 3D, via the MediaPipe Tasks PoseLandmarker)
           dlc       (DeepLabCut SuperAnimal inference, or an existing DLC .h5/.csv from your own project)

Outputs written by ``estimate_pose_vector`` (one set per clip, into ``out_dir``):
    <stem>_pose_vector.csv     one row per processed frame (time, 2D core vector, 3D body axes + angles)
    <stem>_keypoints.csv       wide table of all keypoints (x, y, conf [, x3d, y3d, z3d])
    <stem>_pose_meta.json      conventions + parameters used
    <stem>_pose_overlay.mp4    (optional) H.264 video with skeleton + body-axis arrows drawn on (browser-playable)

Conventions:
  2D     image frame, pixels, x right, y DOWN. core_angle_deg = atan2(-dy, dx): 0 = pointing right, +90 = up.
  Body   forward / left / up (FLU, right-handed: forward x left = up). The core axis (tail -> head) is the
         ``forward`` axis for every preset (core_axis="forward"): humans are treated like animals, so forward = hips
         -> shoulders (head direction), left = the organism's own left, up = dorsal (out of the back).
         core_axis="up" is available for organisms where the core should be the vertical axis instead.
  World  camera-relative, gravity-levelled (assumes the camera is pitched down by ``camera_pitch_deg``, no roll):
         n = horizontal direction from subject TOWARD the camera, e = n rotated 90 deg clockwise seen from above
         (= image LEFT for a level camera), u = up. Columns fwd_*/left_*/up_* are unit vectors in (n, e, u).
  Angles aerospace order (intrinsic Z-Y-X, body FRD -> world NED):
         heading_deg  0 = forward faces the camera, +90 = faces image-left, -90 = faces image-right, 180 = away
         pitch_deg    elevation of forward above horizontal (+ = forward axis tilted up)
         roll_deg     rotation about forward (+ = right side down)
         Human lying on the belly with the head toward the camera = (0, 0, 0); standing upright = pitch +90.
         Heading and roll are ill-defined (gimbal lock) when |pitch| -> 90, e.g. a human standing upright; use the
         axis vectors or quaternion there.
  quat_* scalar-last (x, y, z, w), same rotation as the angles: body FRD (forward, right, down) -> world NED
         (n, e, down).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# tail/head = keypoints averaged for the two ends of the core axis; left/right = keypoints averaged for the two
# sides (lateral axis, needed for the 3D body frame); core_axis = which body axis tail -> head represents.
PRESETS: dict[str, dict] = {
    "human": dict(backend="mediapipe", tail=["left_hip", "right_hip"], head=["left_shoulder", "right_shoulder"],
                  left=["left_shoulder", "left_hip"], right=["right_shoulder", "right_hip"], core_axis="forward"),
    "quadruped": dict(backend="dlc", dlc_model="superanimal_quadruped", tail=["tail_base"], head=["neck_base"],
                      left=None, right=None, core_axis="forward"),
    "mouse": dict(backend="dlc", dlc_model="superanimal_topviewmouse", tail=["tail_base"], head=["neck"],
                  left=["left_ear"], right=["right_ear"], core_axis="forward"),
    # supply tail/head (and left/right for 3D) explicitly
    "custom": dict(backend="dlc", tail=[], head=[], left=None, right=None, core_axis="forward"),
}
CORE_AXES = ("up", "forward")
# quality gate (see quality_gate)
CONSISTENCY_WINDOW_S = 0.5       # orientation must agree with most accepted frames in this centred window ...
CONSISTENCY_MAX_DEG = 60.0       # ... within this rotation angle
CONSISTENCY_MIN_SUPPORT = 0.5    # fraction of accepted frames in the window that must agree
CONSISTENCY_MIN_FRAMES = 3       # and at least this many (incl. the frame itself); isolated detections are dropped
ARROW_LENGTH_M = 0.3  # drawn length of each body-axis arrow in the overlay
# overlay colours (BGR): forward = red, left = green, up = blue (FLU = RGB)
AXIS_COLOURS = {"fwd": (0, 0, 255), "left": (0, 200, 0), "up": (255, 80, 0)}

# BlazePose 33-landmark order (MediaPipe PoseLandmarker output order).
MEDIAPIPE_POSE_NAMES: list[str] = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
MEDIAPIPE_SKELETON: list[tuple[str, str]] = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]
MEDIAPIPE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                       "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task")
MODEL_CACHE_DIR = Path.home() / ".cache" / "pyologger" / "models"

_FILENAME_START_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})")


# ---------------------------------------------------------------- video helpers
def open_video(video: Path):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video}; transcode to H.264 for pose work if it is HEVC.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError(f"OpenCV reported no frame rate for {video}")
    return cap, float(fps)


def mediapipe_model_path(variant: str) -> Path:
    """Return the cached PoseLandmarker .task file for ``variant`` (lite|full|heavy), downloading it once."""
    if variant not in {"lite", "full", "heavy"}:
        raise ValueError(f"mediapipe model variant must be lite|full|heavy, got {variant!r}")
    path = MODEL_CACHE_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL.format(variant=variant), tmp)
        tmp.rename(path)
    return path


# ---------------------------------------------------------------- backends
def run_mediapipe(video: Path, stride: int = 1, model_variant: str = "heavy") -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    names = MEDIAPIPE_POSE_NAMES
    cap, fps = open_video(video)
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(mediapipe_model_path(model_variant))),
                                    running_mode=RunningMode.VIDEO, num_poses=1)
    xy, cf, xyz, t = [], [], [], []
    nan2, nan3 = np.full((len(names), 2), np.nan), np.full((len(names), 3), np.nan)
    i = 0
    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                h, w = fr.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                r = landmarker.detect_for_video(image, int(round(i / fps * 1000)))
                if r.pose_landmarks:
                    lm, wl = r.pose_landmarks[0], r.pose_world_landmarks[0]
                    if len(lm) != len(names):
                        raise RuntimeError(f"expected {len(names)} pose landmarks, MediaPipe returned {len(lm)}")
                    xy.append([[p.x * w, p.y * h] for p in lm])
                    cf.append([min(p.visibility, p.presence) for p in lm])
                    xyz.append([[p.x, p.y, p.z] for p in wl])
                else:
                    xy.append(nan2)
                    cf.append(np.zeros(len(names)))
                    xyz.append(nan3)
                t.append(i / fps)
            i += 1
    cap.release()
    if not t:
        raise RuntimeError(f"no frames decoded from {video}")
    return dict(names=names, xy=np.array(xy), conf=np.array(cf), xyz=np.array(xyz), t=np.array(t), fps=fps,
                skeleton=MEDIAPIPE_SKELETON)


def run_dlc(video: Path, model: str | None, outdir: Path, h5: Path | None = None, stride: int = 1) -> dict:
    """Run DLC SuperAnimal on the video, or load an existing DLC .h5/.csv (your own project or earlier run)."""
    if h5 is None:
        if model is None:
            raise ValueError("DLC inference needs a SuperAnimal model name (preset dlc_model) or an existing dlc_h5")
        import deeplabcut
        deeplabcut.video_inference_superanimal([str(video)], model, videotype=video.suffix,
                                               dest_folder=str(outdir), max_individuals=1)
        found = sorted(outdir.glob(f"{video.stem}*.h5"))
        if not found:
            raise FileNotFoundError(f"DeepLabCut wrote no .h5 for {video.stem} in {outdir}")
        h5 = found[-1]
    df = pd.read_hdf(h5) if str(h5).endswith(".h5") else pd.read_csv(h5, header=[0, 1, 2], index_col=0)
    if "individuals" in df.columns.names:  # multi-animal layout: keep first individual
        df = df.xs(df.columns.get_level_values("individuals")[0], axis=1, level="individuals")
    df.columns = df.columns.droplevel(0)  # drop scorer
    names = list(dict.fromkeys(df.columns.get_level_values(0)))
    cap, fps = open_video(video)
    cap.release()
    xy = np.stack([df[n][["x", "y"]].to_numpy() for n in names], 1)[::stride]
    cf = np.stack([df[n]["likelihood"].to_numpy() for n in names], 1)[::stride]
    return dict(names=names, xy=xy, conf=cf, xyz=None, t=np.arange(len(df))[::stride] / fps, fps=fps, skeleton=[])


# ---------------------------------------------------------------- core vector maths
def _group(arr: np.ndarray, conf: np.ndarray, names: list[str], group: list[str], thr: float) -> np.ndarray:
    missing = [g for g in group if g not in names]
    if missing:
        raise KeyError(f"keypoints {missing} not in model output; available: {names}")
    idx = [names.index(g) for g in group]
    a = np.where((conf[:, idx] >= thr)[..., None], arr[:, idx], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames -> NaN, expected
        return np.nanmean(a, axis=1)


def _smooth(a: np.ndarray, win: int, max_gap: int) -> np.ndarray:
    d = pd.DataFrame(a).interpolate(limit=max_gap, limit_area="inside")
    return d.rolling(win, center=True, min_periods=1).mean().to_numpy() if win > 1 else d.to_numpy()


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 1e-9, v / norm, np.nan)


def body_axes(core: np.ndarray, left: np.ndarray, core_axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (forward, left, up) from a core vector (tail -> head) and a lateral vector (right -> left).

    The core axis is kept exactly; the lateral axis is made orthogonal to it. Rows (frames) with a missing or
    degenerate input come back NaN.
    """
    if core_axis not in CORE_AXES:
        raise ValueError(f"core_axis must be one of {CORE_AXES}, got {core_axis!r}")
    c = _unit(core)
    lat = _unit(left - np.sum(left * c, axis=-1, keepdims=True) * c)
    if core_axis == "up":
        return np.cross(lat, c), lat, c
    return c, lat, np.cross(c, lat)


def world_basis(camera_pitch_deg: float) -> np.ndarray:
    """Rows = world n (toward camera, horizontal), e, d (down), expressed in MediaPipe camera coordinates
    (x image-right, y image-down, z away from camera), for a camera pitched down by ``camera_pitch_deg``."""
    a = np.radians(camera_pitch_deg)
    up = np.array([0.0, -np.cos(a), -np.sin(a)])
    n = np.array([0.0, np.sin(a), -np.cos(a)])
    return np.vstack([n, np.cross(n, up), -up])


def orientation_from_axes(fwd: np.ndarray, left: np.ndarray, up: np.ndarray, basis: np.ndarray) -> pd.DataFrame:
    """Per-frame world-frame axis vectors, heading/pitch/roll and quaternion (see module docstring).

    ``fwd``/``left``/``up`` are body axes in the source frame; ``basis`` rows are world n, e, d in that frame.
    """
    return orientation_from_world_axes(*(v @ basis.T for v in (fwd, left, up)))


def orientation_from_world_axes(fwd: np.ndarray, left: np.ndarray, up: np.ndarray) -> pd.DataFrame:
    """Same as ``orientation_from_axes`` for body axes already expressed in world (n, e, d) coordinates."""
    from scipy.spatial.transform import Rotation

    w = {"fwd": fwd, "left": left, "up": up}
    out = pd.DataFrame(index=range(len(fwd)))
    for k, v in w.items():
        out[f"{k}_n"], out[f"{k}_e"], out[f"{k}_u"] = v[:, 0], v[:, 1], -v[:, 2]
    frd = np.stack([w["fwd"], -w["left"], -w["up"]], axis=-1)  # columns = body F, R, D in world NED
    ok = ~np.isnan(frd).any(axis=(1, 2))
    q, e = np.full((len(fwd), 4), np.nan), np.full((len(fwd), 3), np.nan)
    if ok.any():
        rot = Rotation.from_matrix(frd[ok])
        q[ok] = rot.as_quat()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Gimbal lock detected")  # |pitch| ~ 90; documented, still valid
            e[ok] = rot.as_euler("ZYX", degrees=True)
    out["heading_deg"], out["pitch_deg"], out["roll_deg"] = e[:, 0], e[:, 1], e[:, 2]
    out[["quat_x", "quat_y", "quat_z", "quat_w"]] = q
    return out


def _trunk_keypoints(cfg: dict) -> list[str]:
    return list(dict.fromkeys(cfg["tail"] + cfg["head"] + (cfg["left"] or []) + (cfg["right"] or [])))


def _orientation_signature(kp: dict, cfg: dict, conf: np.ndarray, min_conf: float) -> np.ndarray:
    """Per-frame raw (unsmoothed) orientation used for the consistency check: 3x3 body axes (3D) or a 2D core
    direction padded into the first column. NaN where the trunk is missing."""
    n = kp["names"]
    if kp["xyz"] is not None and cfg["left"]:
        core = _group(kp["xyz"], conf, n, cfg["head"], min_conf) - _group(kp["xyz"], conf, n, cfg["tail"], min_conf)
        lat = _group(kp["xyz"], conf, n, cfg["left"], min_conf) - _group(kp["xyz"], conf, n, cfg["right"], min_conf)
        return np.stack(body_axes(core, lat, cfg["core_axis"]), axis=-1)
    d = _group(kp["xy"], conf, n, cfg["head"], min_conf) - _group(kp["xy"], conf, n, cfg["tail"], min_conf)
    sig = np.zeros((len(d), 3, 3))
    sig[:, :2, 0] = _unit(d)
    return sig


def quality_gate(kp: dict, cfg: dict, min_conf: float,
                 exclude_intervals_s: list[tuple[float, float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reject frames whose trunk pose cannot be trusted; returns (gated confidence, per-frame qc label).

      excluded_manual          frame time falls in a reviewed ``exclude_intervals_s`` window (start, end) in s
      no_detection             a trunk keypoint is missing or below ``min_conf``
      inconsistent_orientation the frame's orientation differs by > CONSISTENCY_MAX_DEG from most accepted
                               frames within +-CONSISTENCY_WINDOW_S / 2 (sudden flips are not physical)
    Pose models report high confidence for poses they hallucinate, and a consistently wrong pose (e.g. a torso
    close-up read upside down for many frames) passes every automatic check, hence the reviewed exclusions.
    Landmarks extrapolated outside the image are NOT rejected: for a subject partly out of frame they are often
    right. Rejected frames get confidence 0 for every keypoint, so smoothing only bridges gaps between accepted
    frames.
    """
    names = kp["names"]
    trunk = _trunk_keypoints(cfg)
    missing = [k for k in trunk if k not in names]
    if missing:
        raise KeyError(f"keypoints {missing} not in model output; available: {names}")
    idx = [names.index(k) for k in trunk]
    excluded = np.zeros(len(kp["t"]), dtype=bool)
    for start, end in exclude_intervals_s or []:
        if not start < end:
            raise ValueError(f"exclude interval must be (start, end) with start < end, got {(start, end)}")
        excluded |= (kp["t"] >= start) & (kp["t"] <= end)
    detected = (kp["conf"][:, idx] >= min_conf).all(axis=1)
    qc = np.where(excluded, "excluded_manual", np.where(~detected, "no_detection", "ok")).astype(object)

    conf = np.where((qc == "ok")[:, None], kp["conf"], 0.0)
    sig = _orientation_signature(kp, cfg, conf, min_conf)
    ok = (qc == "ok") & ~np.isnan(sig).any(axis=(1, 2))
    k = max(1, int(round(CONSISTENCY_WINDOW_S / 2 / np.median(np.diff(kp["t"])))))  # half-window, in samples
    cos_max = np.cos(np.radians(CONSISTENCY_MAX_DEG))
    for i in np.flatnonzero(ok):
        j = np.flatnonzero(ok[max(0, i - k): i + k + 1]) + max(0, i - k)
        if kp["xyz"] is not None and cfg["left"]:
            cos = (np.einsum("ab,nab->n", sig[i], sig[j]) - 1) / 2  # cos of relative rotation angle
        else:
            cos = sig[j, :, 0] @ sig[i, :, 0]
        agree = int((cos >= cos_max).sum())  # includes the frame itself
        if agree < CONSISTENCY_MIN_FRAMES or agree < CONSISTENCY_MIN_SUPPORT * len(j):
            qc[i] = "inconsistent_orientation"
    conf = np.where((qc == "ok")[:, None], kp["conf"], 0.0)
    return conf, qc


def core_vector_table(kp: dict, cfg: dict, min_conf: float, smooth: int, max_gap: int,
                      camera_pitch_deg: float = 0.0,
                      exclude_intervals_s: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    n = kp["names"]
    c, qc = quality_gate(kp, cfg, min_conf, exclude_intervals_s)

    def track(arr: np.ndarray, group: list[str]) -> np.ndarray:
        return _smooth(_group(arr, c, n, group, min_conf), smooth, max_gap)

    tail, head = track(kp["xy"], cfg["tail"]), track(kp["xy"], cfg["head"])
    d = head - tail
    out = pd.DataFrame({"time_s": kp["t"], "tail_x": tail[:, 0], "tail_y": tail[:, 1], "head_x": head[:, 0],
                        "head_y": head[:, 1], "core_len_px": np.linalg.norm(d, axis=1)})
    out["core_ux"], out["core_uy"] = d[:, 0] / out.core_len_px, d[:, 1] / out.core_len_px
    out["core_angle_deg"] = np.degrees(np.arctan2(-d[:, 1], d[:, 0]))
    out["qc"] = qc  # "ok", or why the frame's pose was rejected (values there are gap-filled or NaN)
    out["core_conf"] = np.nanmin([_group(c[..., None], c, n, cfg["tail"], 0)[:, 0],
                                  _group(c[..., None], c, n, cfg["head"], 0)[:, 0]], axis=0)
    if kp["xyz"] is None or not cfg["left"]:  # 2D only (e.g. DLC): no 3D body frame
        return out

    core3 = track(kp["xyz"], cfg["head"]) - track(kp["xyz"], cfg["tail"])
    lat3 = track(kp["xyz"], cfg["left"]) - track(kp["xyz"], cfg["right"])
    fwd, left, up = body_axes(core3, lat3, cfg["core_axis"])
    out = pd.concat([out, orientation_from_axes(fwd, left, up, world_basis(camera_pitch_deg))], axis=1)

    # 2D overlay arrows: project the camera-frame axes into the image, scaled px/m from the trunk itself
    lat2 = track(kp["xy"], cfg["left"]) - track(kp["xy"], cfg["right"])
    with np.errstate(invalid="ignore", divide="ignore"):
        px_per_m = ((out.core_len_px.to_numpy() + np.linalg.norm(lat2, axis=1))
                    / (np.linalg.norm(core3[:, :2], axis=1) + np.linalg.norm(lat3[:, :2], axis=1)))
    centre = (tail + head) / 2
    out["centre_x"], out["centre_y"] = centre[:, 0], centre[:, 1]
    for k, v in (("fwd", fwd), ("left", left), ("up", up)):
        tip = centre + v[:, :2] * (px_per_m * ARROW_LENGTH_M)[:, None]
        out[f"{k}_tip_x"], out[f"{k}_tip_y"] = tip[:, 0], tip[:, 1]
    return out


def start_time_from_filename(name: str) -> datetime | None:
    """First ``YYYY-MM-DD_HH-MM-SS`` in a media filename (standard Media-Datasets naming), else None."""
    m = _FILENAME_START_RE.search(name)
    return datetime.strptime(f"{m[1]} {m[2]}", "%Y-%m-%d %H-%M-%S") if m else None


# ---------------------------------------------------------------- public entry point
def estimate_pose_vector(video: str | Path, organism: str = "human", out_dir: str | Path | None = None,
                         backend: str | None = None, dlc_h5: str | Path | None = None, stride: int = 1,
                         min_conf: float = 0.3, smooth: int = 5, max_gap: int = 10,
                         tail: list[str] | None = None, head: list[str] | None = None,
                         left: list[str] | None = None, right: list[str] | None = None,
                         core_axis: str | None = None, camera_pitch_deg: float = 0.0, overlay: bool = False,
                         model_variant: str = "heavy",
                         exclude_intervals_s: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    """Estimate per-frame body axes + heading/pitch/roll for ``video``; write CSV/JSON (+ overlay) to ``out_dir``."""
    video = Path(video)
    if organism not in PRESETS:
        raise ValueError(f"unknown organism preset {organism!r}; choose from {list(PRESETS)}")
    cfg = dict(PRESETS[organism])
    backend = backend or cfg["backend"]
    for key, value in (("tail", tail), ("head", head), ("left", left), ("right", right)):
        if value:
            cfg[key] = list(value)
    if core_axis:
        cfg["core_axis"] = core_axis
    if not cfg["tail"] or not cfg["head"]:
        raise ValueError(f"organism {organism!r} needs explicit tail and head keypoints")
    if bool(cfg["left"]) != bool(cfg["right"]):
        raise ValueError(f"left and right keypoint groups must be given together, got {cfg['left']} / {cfg['right']}")
    out_dir = Path(out_dir) if out_dir else video.parent / "pose"
    out_dir.mkdir(parents=True, exist_ok=True)

    if backend == "mediapipe":
        kp = run_mediapipe(video, stride, model_variant)
    elif backend == "dlc":
        kp = run_dlc(video, cfg.get("dlc_model"), out_dir, Path(dlc_h5) if dlc_h5 else None, stride)
    else:
        raise ValueError(f"backend must be mediapipe|dlc, got {backend!r}")

    df = core_vector_table(kp, cfg, min_conf, smooth, max_gap, camera_pitch_deg, exclude_intervals_s)
    t0 = start_time_from_filename(video.name)
    if t0 is not None:
        df.insert(1, "datetime_local", [t0 + timedelta(seconds=float(s)) for s in df.time_s])

    wide = {"time_s": kp["t"]}
    for j, name in enumerate(kp["names"]):
        wide.update({f"{name}_x": kp["xy"][:, j, 0], f"{name}_y": kp["xy"][:, j, 1], f"{name}_conf": kp["conf"][:, j]})
        if kp["xyz"] is not None:
            wide.update({f"{name}_{a}3d": kp["xyz"][:, j, k] for k, a in enumerate("xyz")})
    pd.DataFrame(wide).to_csv(out_dir / f"{video.stem}_keypoints.csv", index=False)
    df.to_csv(out_dir / f"{video.stem}_pose_vector.csv", index=False)
    (out_dir / f"{video.stem}_pose_meta.json").write_text(json.dumps(
        dict(video=video.name, organism=organism, backend=backend, config=cfg,
             model_variant=model_variant if backend == "mediapipe" else None, fps=kp["fps"], stride=stride,
             min_conf=min_conf, smooth_frames=smooth, max_gap_frames=max_gap, camera_pitch_deg=camera_pitch_deg,
             exclude_intervals_s=exclude_intervals_s, qc_counts=df.qc.value_counts().to_dict(),
             start_time_local=t0.isoformat() if t0 else None, frames=int(len(df)),
             valid_fraction=float(df.core_ux.notna().mean()),
             orientation_valid_fraction=float(df.heading_deg.notna().mean()) if "heading_deg" in df else None,
             conventions=dict(
                 body="forward/left/up (FLU, right-handed)", world="n = toward camera (horizontal), e, u = up",
                 heading="0 = facing camera, +90 = facing image-left, -90 = image-right, 180 = away",
                 pitch="+ = forward axis above horizontal", roll="+ = right side down",
                 quat="scalar-last, body FRD -> world NED, same rotation as heading/pitch/roll (intrinsic ZYX)"),
             note="see pyologger.process_data.pose_vector docstring for full conventions"), indent=2, default=list))
    if overlay:
        render_overlay(video, df, kp, out_dir / f"{video.stem}_pose_overlay.mp4", stride, min_conf, cfg["core_axis"])
    return df.set_index("time_s", drop=False)


def _pt(x: float, y: float) -> tuple[int, int]:
    return int(round(x)), int(round(y))


def render_overlay(video: Path, df: pd.DataFrame, kp: dict, path: Path, stride: int, min_conf: float,
                   core_axis: str) -> None:
    """Draw skeleton (thin grey), body-axis arrows (forward red, left green, up blue) and angle text per frame.

    An axis pointing mostly toward / away from the camera is foreshortened; it also gets a filled (toward) or
    hollow (away) circle at its tip so its direction is readable.
    """
    import cv2
    cap, fps = open_video(video)
    names = kp["names"]
    edges = [(names.index(a), names.index(b)) for a, b in kp["skeleton"]]
    has_axes = "fwd_tip_x" in df
    tmp_dir = tempfile.TemporaryDirectory()
    raw_path = Path(tmp_dir.name) / "overlay_mp4v.mp4"
    vw = None
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0 and i // stride < len(df):
            j = i // stride
            if vw is None:
                h, w = fr.shape[:2]
                vw = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                if not vw.isOpened():
                    raise RuntimeError(f"OpenCV could not open a writer for {raw_path}")
            s = max(1, round(fr.shape[1] / 640))
            pts, conf = kp["xy"][j], kp["conf"][j]
            r = df.iloc[j]
            bone = (200, 200, 200) if r.qc == "ok" else (40, 40, 170)  # rejected pose drawn dark red
            for a, b in edges:
                if conf[a] >= min_conf and conf[b] >= min_conf:
                    cv2.line(fr, _pt(*pts[a]), _pt(*pts[b]), bone, s, cv2.LINE_AA)
            lines = [f"t={r.time_s:6.2f}s" + ("" if r.qc == "ok" else f"  rejected: {r.qc.replace('_', ' ')}")]
            if has_axes and not np.isnan(r.heading_deg):
                origin = _pt(r.centre_x, r.centre_y)
                for k in ("up", "left", "fwd"):  # forward drawn last = on top
                    tip = _pt(r[f"{k}_tip_x"], r[f"{k}_tip_y"])
                    cv2.arrowedLine(fr, origin, tip, AXIS_COLOURS[k], 3 * s, cv2.LINE_AA, tipLength=0.25)
                    toward = r[f"{k}_n"]  # component toward the camera
                    if abs(toward) > 0.7:
                        cv2.circle(fr, tip, 6 * s, AXIS_COLOURS[k], -1 if toward > 0 else 2 * s, cv2.LINE_AA)
                lines.append(f"heading {r.heading_deg:+4.0f}  pitch {r.pitch_deg:+4.0f}  roll {r.roll_deg:+4.0f}"
                             + ("" if r.qc == "ok" else "  (gap-filled)"))
            elif not np.isnan(r.core_ux):  # 2D only: core arrow, coloured as the axis it represents
                colour = AXIS_COLOURS["up" if core_axis == "up" else "fwd"]
                cv2.arrowedLine(fr, _pt(r.tail_x, r.tail_y), _pt(r.head_x, r.head_y), colour, 3 * s, cv2.LINE_AA,
                                tipLength=0.2)
                lines.append(f"core {r.core_angle_deg:+.0f} deg (2D only)")
            else:
                lines.append("no detection")
            _draw_legend(fr, lines, s, has_axes)
            vw.write(fr)
        i += 1
    cap.release()
    if vw is None:
        raise RuntimeError(f"no frames written to overlay {path}")
    vw.release()
    transcode_h264(raw_path, path)
    tmp_dir.cleanup()


def transcode_h264(src: Path, dst: Path) -> None:
    """Re-encode ``src`` to browser-playable H.264 at ``dst`` (OpenCV wheels can only write mp4v).

    macOS: built-in ``avconvert``; elsewhere: ``ffmpeg`` on PATH.
    """
    if sys.platform == "darwin":
        cmd = ["avconvert", "--preset", "PresetHighestQuality", "--replace", "--source", str(src), "--output", str(dst)]
    elif shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "20", str(dst)]
    else:
        raise RuntimeError("H.264 overlay needs avconvert (macOS) or ffmpeg on PATH")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not dst.exists():
        raise RuntimeError(f"transcoding {src} -> {dst} failed: {result.stdout} {result.stderr}")


def _draw_legend(fr: np.ndarray, lines: list[str], s: int, has_axes: bool) -> None:
    """Text block on a dark band in the top-left corner, plus the axis colour key."""
    import cv2
    font, fs, th, lh = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, max(1, s), int(26 * s)
    key = [("forward", "fwd"), ("left", "left"), ("up", "up")] if has_axes else []
    width = max(cv2.getTextSize(t, font, fs, th)[0][0] for t in lines) + 20 * s
    height = lh * (len(lines) + (1 if key else 0)) + 10 * s
    band = fr[:height, :width]
    band[:] = (band * 0.35).astype(fr.dtype)
    for n, text in enumerate(lines):
        cv2.putText(fr, text, (10 * s, lh * (n + 1)), font, fs, (255, 255, 255), th, cv2.LINE_AA)
    x = 10 * s
    for label, k in key:
        cv2.putText(fr, label, (x, lh * (len(lines) + 1)), font, fs, AXIS_COLOURS[k], th + 1, cv2.LINE_AA)
        x += cv2.getTextSize(label, font, fs, th)[0][0] + 15 * s
