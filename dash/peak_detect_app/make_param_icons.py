"""Generate the small per-setting icons used in the peak review app (assets_review/icons/<KEY>.png).

Each icon is a 64x40 px pictogram on a transparent background: light-blue line art for the
signal, an accent colour for the part the setting controls. Regenerate after editing:

    cd pyologger
    ../venv/bin/python dash/peak_detect_app/make_param_icons.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).parent / "assets_review" / "icons"
LINE, ACCENT, WARN, KEEP, MUTED = "#95ccfe", "#ffb38a", "#ff8a80", "#9be29b", "#5d7f99"
X = np.linspace(0, 1, 400)


def beats(xs, width=0.012, heights=None):
    y = np.zeros_like(X)
    for i, x0 in enumerate(xs):
        h = 1.0 if heights is None else heights[i]
        y += h * np.exp(-((X - x0) / width) ** 2)
    return y


def canvas():
    fig = plt.figure(figsize=(0.64, 0.40), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.25, 1.25)
    ax.axis("off")
    return fig, ax


def save(fig, key):
    fig.savefig(OUT / f"{key}.png", transparent=True)
    plt.close(fig)


def peak_height(ax):
    y = beats([0.15, 0.4, 0.65, 0.88], heights=[1, 0.45, 0.9, 0.35])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.axhline(0.6, color=ACCENT, lw=1.2, ls=(0, (2, 1.5)))
    for x0, h in [(0.15, 1), (0.65, 0.9)]:
        ax.plot(x0, h + 0.12, marker="v", color=KEEP, ms=3.5)


def peak_distance(ax):
    y = beats([0.3, 0.7])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.annotate("", xy=(0.3, 1.1), xytext=(0.7, 1.1), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.1))


def min_peak_height(ax):
    y = beats([0.25, 0.55, 0.82], heights=[1, 0.3, 0.9])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.axhline(0.45, color=ACCENT, lw=1.2)
    ax.plot(0.55, 0.22, marker="x", color=WARN, ms=4, mew=1.3)


def max_peak_height(ax):
    y = beats([0.25, 0.55, 0.82], heights=[0.55, 1.15, 0.5])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.axhline(0.85, color=ACCENT, lw=1.2)
    ax.plot(0.55, 1.18, marker="x", color=WARN, ms=4, mew=1.3)


def gap_factor(ax):
    y = beats([0.2, 0.56, 0.64, 0.95], heights=[1, 1, 0.8, 1])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.plot(0.64, 1.02, marker="x", color=WARN, ms=4, mew=1.3)
    ax.plot([0.56, 0.64], [-0.12, -0.12], color=ACCENT, lw=1.6, solid_capstyle="butt")


def hr_jump(ax):
    xs = [0.05, 0.35, 0.35, 0.62, 0.62, 0.95]
    ys = [0.25, 0.25, 0.95, 0.95, 0.35, 0.35]
    ax.plot(xs, ys, color=LINE, lw=1.4)
    ax.annotate("", xy=(0.43, 0.95), xytext=(0.43, 0.25), arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.1))


def min_rr(ax):
    y = beats([0.25, 0.45, 0.8])
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.annotate("", xy=(0.25, 1.12), xytext=(0.45, 1.12), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.1, shrinkA=0, shrinkB=0))


def hr_limit(upper: bool):
    def draw(ax):
        t = np.linspace(0, 1, 200)
        y = 0.55 + 0.3 * np.sin(t * 9) * (1 if upper else -1) + (0.15 if upper else -0.15)
        ax.plot(t, np.clip(y, -0.1, 1.05) if upper else np.clip(y, 0.05, 1.2), color=LINE, lw=1.4)
        ax.axhline(1.0 if upper else 0.1, color=ACCENT, lw=1.3)
    return draw


def band(lo, hi, edge):
    def draw(ax):
        f = np.linspace(0, 1, 300)
        resp = 1 / (1 + ((lo / np.maximum(f, 1e-3)) ** 6)) / (1 + (f / hi) ** 6)
        ax.plot(f, resp, color=LINE, lw=1.4)
        ax.axvline(lo if edge == "low" else hi, color=ACCENT, lw=1.3, ls=(0, (2, 1.5)))
    return draw


def filter_order(ax):
    f = np.linspace(0, 1, 300)
    for order, c in [(2, MUTED), (8, LINE)]:
        ax.plot(f, 1 / (1 + (f / 0.5) ** order), color=c, lw=1.4)
    ax.annotate("", xy=(0.62, 0.15), xytext=(0.42, 0.85), arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1))


def spike(ax):
    rng = np.random.default_rng(3)
    y = 0.35 + 0.08 * rng.standard_normal(len(X))
    y[190:200] += 0.75
    ax.plot(X, y, color=LINE, lw=1.0)
    ax.axhline(0.8, color=ACCENT, lw=1.2, ls=(0, (2, 1.5)))
    ax.plot(0.48, 1.15, marker="x", color=WARN, ms=4, mew=1.3)


def smooth(ax):
    rng = np.random.default_rng(1)
    base = 0.5 + 0.3 * np.sin(X * 12)
    ax.plot(X, base + 0.12 * rng.standard_normal(len(X)), color=MUTED, lw=0.8)
    ax.plot(X, base, color=ACCENT, lw=1.6)


def window(ax):
    y = beats([0.15, 0.35, 0.55, 0.75, 0.95], heights=[0.6, 1, 0.5, 0.9, 0.7])
    ax.plot(X, y, color=LINE, lw=1.3)
    ax.add_patch(plt.Rectangle((0.3, -0.18), 0.4, 1.35, fill=False, ec=ACCENT, lw=1.2))


def noise_floor(ax):
    rng = np.random.default_rng(5)
    ax.plot(X, 0.15 + 0.05 * rng.standard_normal(len(X)) + beats([0.5], heights=[0.9]), color=LINE, lw=1.0)
    ax.axhspan(0.05, 0.25, color=ACCENT, alpha=0.35, lw=0)


def search_radius(ax):
    y = beats([0.5], width=0.04)
    ax.plot(X, y, color=LINE, lw=1.4)
    ax.axvspan(0.38, 0.62, color=ACCENT, alpha=0.3, lw=0)
    ax.plot(0.5, 1.12, marker="v", color=KEEP, ms=3.5)


def rolling_window(ax):
    y = beats([0.1, 0.27, 0.44, 0.61, 0.78, 0.95])
    ax.plot(X, y, color=LINE, lw=1.2)
    ax.annotate("", xy=(0.2, -0.12), xytext=(0.8, -0.12), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.1))


ICONS = {
    "PEAK_HEIGHT": peak_height,
    "PEAK_DISTANCE_SEC": peak_distance,
    "MIN_PEAK_HEIGHT": min_peak_height,
    "MAX_PEAK_HEIGHT": max_peak_height,
    "ANTI_DOUBLE_GAP_FACTOR": gap_factor,
    "HR_JUMP_FRAC": hr_jump,
    "MIN_RR_SEC": min_rr,
    "MAX_HR_BPM": hr_limit(upper=True),
    "MIN_HR_BPM": hr_limit(upper=False),
    "BROAD_LOW_CUTOFF": band(0.12, 0.85, "low"),
    "BROAD_HIGH_CUTOFF": band(0.12, 0.85, "high"),
    "NARROW_LOW_CUTOFF": band(0.35, 0.6, "low"),
    "NARROW_HIGH_CUTOFF": band(0.35, 0.6, "high"),
    "FILTER_ORDER": filter_order,
    "SPIKE_THRESHOLD": spike,
    "SMOOTH_SEC_MULTIPLIER": smooth,
    "WINDOW_SIZE_MULTIPLIER": window,
    "NORMALIZATION_NOISE": noise_floor,
    "SEARCH_RADIUS_SEC": search_radius,
    "ANTI_DOUBLE_ROLLING_WINDOW_SEC": rolling_window,
}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for key, draw in ICONS.items():
        fig, ax = canvas()
        draw(ax)
        save(fig, key)
    print(f"wrote {len(ICONS)} icons to {OUT}")
