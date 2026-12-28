"""Dead reckoning, ported from Mark Johnson's tagtools (MATLAB, https://github.com/animaltags/tagtools_matlab).

Each function below is a line-for-line port of the tagtools function of the same name; the MATLAB sources are
kept next to the hosa-001 handoff in ``00_processing-notes/reference_sources/tt_*.m``. Conventions are tagtools':

  local (animal) frame     [forward, right, up] (FRU); a level, still animal reads A = [0, 0, +1] g
  navigation frame         [north, east, up]; heading is clockwise from (magnetic) north, radians
  tracks                   T = [northing, easting] in metres from the first sample (local level frame)

Additions that are NOT in tagtools are marked as such (``heading_offset_rad``, ``llf2lalo``,
``frame_to_fru``); tagtools applies declination / mounting yaw by rotating A and M with ``rotframe`` before
calling ``htrack``, which for a level body is the same as adding a constant to the heading.

CAUTION (from htrack.m): dead-reckoned tracks are usually very inaccurate. They are useful to get an idea of HOW
animals move rather than WHERE they go.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter

NAUTICAL_MILE_M = 1852.0  # lalo2llf.m: 1 minute of latitude
AXIS_LETTERS = {"x": 0, "y": 1, "z": 2}


def fir_nodelay(x: np.ndarray, n: int, fp: float) -> np.ndarray:
    """tagtools fir_nodelay.m: low-pass FIR (fir1, Hamming) of length n+1, normalised cut-off ``fp`` (0-1 of
    Nyquist), with the group delay removed and the ends padded by reflection. Columns are filtered separately."""
    x = np.asarray(x, dtype=float)
    col = x.ndim == 1
    x = x[:, None] if col else x
    n = int(n // 2 * 2)  # n must be even for an integer group delay
    h = firwin(n + 1, fp)  # == fir1(n, fp)
    noffs = n // 2
    padded = np.vstack([x[noffs - 1:0:-1], x, x[-2:-noffs - 2:-1]])
    y = lfilter(h, 1.0, padded, axis=0)[n - 1:n - 1 + len(x)]
    return y[:, 0] if col else y


def _lowpass(x: np.ndarray, fs: float, fc: float | None) -> np.ndarray:
    """The filtering step shared by m2h.m / body_axes.m: nf = round(4*fs/fc), applied only if the data are
    longer than the filter."""
    if fc is None:
        return x
    nf = int(round(4 * fs / fc))
    return fir_nodelay(x, nf, fc / (fs / 2)) if len(x) > nf else x


def a2pr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """tagtools a2pr.m (no filtering): pitch and roll in radians from acceleration in the FRU frame."""
    v = np.linalg.norm(A, axis=1)
    return np.arcsin(A[:, 0] / v), np.real(np.arctan2(A[:, 1], A[:, 2]))


def m2h(M: np.ndarray, A: np.ndarray, fs: float, fc: float | None) -> np.ndarray:
    """tagtools m2h.m: tilt-compensated heading (radians, clockwise from magnetic north) of the forward axis."""
    M, A = _lowpass(M, fs, fc), _lowpass(A, fs, fc)
    p, r = a2pr(A)
    cp, sp, cr, sr = np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    Tx = np.column_stack([cp, -sr * sp, -cr * sp])
    Ty = np.column_stack([np.zeros_like(cp), cr, -sr])
    Mh = np.column_stack([np.sum(M * Tx, axis=1), np.sum(M * Ty, axis=1)])
    return np.arctan2(-Mh[:, 1], Mh[:, 0])  # heading estimate in FRU system


def body_axes(A: np.ndarray, M: np.ndarray, fs: float, fc: float | None) -> dict[str, np.ndarray]:
    """tagtools body_axes.m: the animal's forward (x), transverse (y) and dorsal (z) axes in the [north, east,
    up] navigation frame, one row per sample, built from A and M by cross products (no Euler angles)."""
    M, A = _lowpass(M, fs, fc), _lowpass(A, fs, fc)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    incl = np.arccos(np.sum(A * M, axis=1)) - np.pi / 2  # inclination angle from the data
    Mh = (M + np.sin(incl)[:, None] * A) / np.cos(incl)[:, None]
    Mh /= np.linalg.norm(Mh, axis=1, keepdims=True)
    N = -np.cross(Mh, A)  # for FRU axes
    w = np.stack([Mh, N, A], axis=1)  # w[k] rows = navigation axes expressed in the animal frame
    return {"x": w[:, :, 0], "y": w[:, :, 1], "z": w[:, :, 2]}


def interpnan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """tagtools htrack.m helper: fill NaN rows (duplicate at the ends, linear inside); returns (filled, nan rows)."""
    x = np.asarray(x, dtype=float)
    x2 = x[:, None] if x.ndim == 1 else x.copy()
    bad = np.isnan(x2).any(axis=1)
    if bad.all():
        raise ValueError("interpnan: no valid samples")
    good = np.flatnonzero(~bad)
    idx = np.arange(len(x2))
    filled = np.column_stack([np.interp(idx, good, x2[good, j]) for j in range(x2.shape[1])])
    return (filled[:, 0] if x.ndim == 1 else filled), np.flatnonzero(bad)


def htrack(A: np.ndarray, M: np.ndarray, s: np.ndarray | float, fs: float, fc: float | None = 0.2,
           heading_offset_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """tagtools htrack.m: horizontal dead-reckoned track from speed and heading, ignoring body pitch (suits
    animals that do not always move along their longitudinal axis). Returns (T [northing, easting] in m,
    heading in radians). ``heading_offset_rad`` (NOT in tagtools) is added to the m2h heading: declination
    and/or the angle from the tag's forward axis to the direction of travel."""
    A, ka = interpnan(A)
    M, km = interpnan(M)
    hd = m2h(M, A, fs, fc) + heading_offset_rad
    if np.ndim(s) == 0:
        step, ks = np.full(len(hd), float(s) / fs), np.array([], dtype=int)
    else:
        s, ks = interpnan(np.asarray(s, dtype=float))
        step = s / fs
    T = np.cumsum(step[:, None] * np.column_stack([np.cos(hd), np.sin(hd)]), axis=0)
    T[np.concatenate([ka, km, ks]).astype(int)] = np.nan
    return T, hd


def ptrack(A: np.ndarray, M: np.ndarray, s: np.ndarray | float, fs: float,
           fc: float | None = None) -> np.ndarray:
    """tagtools ptrack.m: 3D pseudo-track [northing, easting, up] integrating speed along the body's forward
    axis (body_axes W.x). Samples with NaN in A or M are left NaN."""
    fc = min(fs / 4, 0.2) if fc is None else fc
    kg = ~np.isnan(np.column_stack([A, M])).any(axis=1)
    W = body_axes(A[kg], M[kg], fs, fc)
    step = (np.full(kg.sum(), float(s)) if np.ndim(s) == 0 else np.asarray(s, dtype=float)[kg]) / fs
    T = np.full((len(A), 3), np.nan)
    T[kg] = np.cumsum(step[:, None] * W["x"], axis=0)
    return T


def fit_tracks(P: np.ndarray, T: np.ndarray, D: np.ndarray,
               fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tagtools fit_tracks.m: merge sparse accurate positions P (at times T, s since the start of D) with the
    regularly sampled track D by a constant 'current' between consecutive fixes. Returns (fitted D, C, Tc) with
    C reported as in fit_tracks.m (``C/fs``) at the midpoint times Tc of each pair of fixes."""
    D = np.asarray(D, dtype=float).copy()
    kg = np.flatnonzero((T >= 0) & (T < len(D) / fs))
    k = np.round(T[kg] * fs).astype(int)
    if len(k) == 1:
        return D - D[k[0]], np.empty((0, 2)), np.empty(0)
    P = P[kg]
    D1 = D[k[0]].copy()
    C = np.full((len(k) - 1, 2), np.nan)
    for g in range(len(k) - 1):
        kk = np.arange(k[g], k[g + 1] + 1)
        d = D[kk] + (P[g] - D[kk[0]])
        C[g] = (P[g + 1] - d[-1]) / (len(kk) - 1)
        D[kk[:-1]] = d[:-1] + C[g] * np.arange(len(kk) - 1)[:, None]
    kk = np.arange(0, k[0])  # points before the first fix: use the first current estimate
    if len(kk):
        D[kk] = D[kk] + (P[0] - D1) + C[0] * np.arange(-len(kk), 0)[:, None]
    kk = np.arange(k[-1], len(D))  # points after the last fix: use the last current estimate
    if len(kk):
        D[kk] = D[kk] + (P[-1] - D[k[-1]]) + C[-1] * np.arange(len(kk))[:, None]
    Tf = T[kg]
    return D, C / fs, (Tf[:-1] + Tf[1:]) / 2


def lalo2llf(trk: np.ndarray, pt: np.ndarray | None = None) -> np.ndarray:
    """tagtools lalo2llf.m: [lat, lon] (degrees) to a local level frame [northing, easting] (m) about ``pt``
    (default: first row), flat-earth approximation."""
    trk = np.asarray(trk, dtype=float)
    pt = trk[0] if pt is None else np.asarray(pt, dtype=float)
    d = trk - pt
    d[:, 1] = (d[:, 1] + 180) % 360 - 180
    return np.column_stack([d[:, 0] * NAUTICAL_MILE_M * 60,
                            d[:, 1] * NAUTICAL_MILE_M * 60 * np.cos(np.radians(pt[0]))])


def llf2lalo(NE: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Exact inverse of ``lalo2llf`` (NOT in tagtools): [northing, easting] (m) about ``pt`` to [lat, lon]."""
    NE = np.asarray(NE, dtype=float)
    pt = np.asarray(pt, dtype=float)
    lat = pt[0] + NE[:, 0] / (NAUTICAL_MILE_M * 60)
    lon = pt[1] + NE[:, 1] / (NAUTICAL_MILE_M * 60 * np.cos(np.radians(pt[0])))
    return np.column_stack([lat, (lon + 180) % 360 - 180])


def frame_to_fru(X: np.ndarray, axes: dict[str, str]) -> np.ndarray:
    """NOT in tagtools: reorder / re-sign sensor axes into FRU, e.g. {"forward": "+x", "right": "-y",
    "up": "+z"}. A mapping with determinant -1 converts a left-handed sensor frame (the axes must still be the
    sensor's own, measured, convention)."""
    rows = []
    for key in ("forward", "right", "up"):
        spec = axes[key]
        if len(spec) != 2 or spec[0] not in "+-" or spec[1] not in AXIS_LETTERS:
            raise ValueError(f"axes.{key} must look like '+x' or '-z', got {spec!r}")
        v = np.zeros(3)
        v[AXIS_LETTERS[spec[1]]] = 1.0 if spec[0] == "+" else -1.0
        rows.append(v)
    m = np.array(rows)
    if not np.isclose(abs(np.linalg.det(m)), 1.0):
        raise ValueError(f"axes {axes} must use each sensor axis exactly once")
    return np.asarray(X, dtype=float) @ m.T


def fix_offset_3d(X: np.ndarray, max_cond: float = 1e3) -> tuple[np.ndarray, np.ndarray]:
    """tagtools fix_offset_3d.m: hard-iron offset of a 3-axis field sensor by least squares on a sphere, from
    data spanning many orientations (e.g. the tag turned every way by hand). Returns (corrected X, offset)
    where offset is ADDED to X (G.poly(:,2) in tagtools). Raises if the orientations are too few to solve
    reliably (tagtools' cond(R) > 1e3 check)."""
    X = np.asarray(X, dtype=float)
    x = X[~np.isnan(X).any(axis=1)]
    bsq = np.sum(x ** 2, axis=1)
    mb = np.sqrt(np.mean(bsq))
    XX = np.column_stack([2 * x, np.full(len(x), mb)])
    R = XX.T @ XX
    if np.linalg.cond(R) > max_cond:
        raise ValueError(f"fix_offset_3d: condition {np.linalg.cond(R):.0f} too poor to get a reliable solution; "
                         "the window does not span enough orientations")
    P = np.sum(bsq[:, None] * XX, axis=0)
    H = -np.linalg.solve(R, P)
    return X + H[:3], H[:3]
