#!/usr/bin/env python3
"""Propeller-logger speed calibration page figure, built from data.pkl.

Reuses the same method as the original make_calibration_figure.py
(2024-06-06_boat-001 Claude-outputs script, see that folder's
README_for_claude_code.md for the full spec) but reads everything from
pyologger's processed DataReader pickle instead of raw files:

  - propeller counts: signal_data['propeller'/'propeller_2'/...], looked up by
    the logger_id each one came from (signal_info[name]['logger_id'])
  - gold-standard speed track: signal_data['location'/'location_2'...],
    whichever one belongs to the Garmin watch logger (GD-01)
  - boat speed-run ground truth: event_data rows with key == 'boat_speed_run'
    (one row per buoy-to-buoy run, with 'value' = planned kph and 'duration'
    = run length in seconds), imported from the deployment's reshaped
    01_raw-data/<deployment>_00_Notes.xlsx

Fits speed = slope*count + intercept on 20 s bins taken from the runs,
excludes stalled / stall-impacted bins, handles a logger's propeller fouling
with a second (clean-bin) fit if configured, and writes one page-sized figure
(PNG + editable SVG + PDF) plus two CSVs. A labeled rudder photo is optional
(pass --rudder-photo / --fouling-photo if you have them; the panel is
skipped otherwise).

Run:
  python scripts/make_calibration_figure_from_pkl.py \\
      --deployment-folder "<datasets root>/testing-and-calibration_JKB/2024-06-06_boat-001_Speed-Cals"
"""
from __future__ import annotations

import argparse
import os
import pickle

import matplotlib
import matplotlib.dates as md
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- CONFIG (override per deployment) --------------------------------------------
BIN_S = 20  # bin length (s); bins sit inside constant-speed runs, 2 s trimmed each end
ZERO_COUNT_MAX, MIN_MOVING_MPS = 2, 0.8  # stalled bin: mean count < 2 while Strava > 0.8 m/s
IMPACT_SD, IMPACT_SPEED_FRAC = 1.0, 0.8  # stall-impacted: >1 SD below fit AND speed >= 0.8 * first stalled speed
LOGGER_COLORS = {"LL-04": "#2a78d6", "LL-05": "#eb6834", "LL-06": "#1baf7a"}
INK, MUT, GRID = "#1a1a19", "#6b6a63", "#e4e3dc"
KN = 1.943844
# -----------------------------------------------------------------------------------


def load_data_pkl(deployment_folder: str):
    pkl_path = os.path.join(deployment_folder, "outputs", "data.pkl")
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def find_signals_by_manufacturer(data_pkl, manufacturer: str, parent_signal_prefix: str) -> dict[str, str]:
    """Return {logger_id: signal_name} for every signal_data entry whose
    source logger matches `manufacturer` and whose base name starts with
    `parent_signal_prefix` (e.g. 'propeller', 'location')."""
    found = {}
    for name, info in data_pkl.signal_info.items():
        base = name.split("_")[0] if "_" in name and name.rsplit("_", 1)[1].isdigit() else name
        if not name.startswith(parent_signal_prefix):
            continue
        if info.get("logger_manufacturer") != manufacturer:
            continue
        found[info["logger_id"]] = name
    return found


def propeller_signals_for_loggers(data_pkl, logger_ids: list[str]) -> dict[str, pd.Series]:
    """Return {logger_id: 1 Hz propeller count Series} for the requested LL loggers."""
    by_logger = find_signals_by_manufacturer(data_pkl, "Little Leonardo", "propeller")
    out = {}
    for lid in logger_ids:
        if lid not in by_logger:
            raise KeyError(f"No propeller signal found for logger '{lid}' in data.pkl. Found: {list(by_logger)}")
        df = data_pkl.signal_data[by_logger[lid]].set_index("datetime")["propeller"]
        # Propeller was merge_asof'd onto the ~32 Hz accelerometer axis at
        # ingest; collapse back to a clean 1 Hz series by resampling to the
        # mean per second (matches the original script's native 1 Hz read).
        out[lid] = df.resample("1s").mean()
    return out


def strava_track_for_deployment(data_pkl, deployment_tz: str) -> pd.Series:
    """Return the Garmin watch track's 1 Hz interpolated speed (m/s), gold standard,
    indexed in the deployment's local timezone."""
    by_logger = find_signals_by_manufacturer(data_pkl, "Garmin", "location")
    # The watch track is the Garmin location signal with a heart_rate sibling
    # signal from the same logger (the waypoint-only GPS logger has none).
    track_logger = None
    for lid in by_logger:
        hr_signals = find_signals_by_manufacturer(data_pkl, "Garmin", "heart_rate")
        if lid in hr_signals:
            track_logger = lid
            break
    if track_logger is None:
        raise KeyError(f"No Garmin track-with-heart-rate logger found. Location loggers: {list(by_logger)}")

    track = data_pkl.signal_data[by_logger[track_logger]].set_index("datetime").sort_index()
    if track.index.tz is not None:
        track.index = track.index.tz_convert(deployment_tz)
    la, lo = np.radians(track["latitude"].to_numpy()), np.radians(track["longitude"].to_numpy())
    d = 2 * 6371000 * np.arcsin(np.sqrt(
        np.sin(np.diff(la) / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2
    ))
    cum = np.r_[0, np.cumsum(d)]
    t0 = track.index[0]
    secs_since_start = (track.index - t0).total_seconds().to_numpy()
    sec_index = pd.date_range(track.index[0].ceil("s"), track.index[-1].floor("s"), freq="s")
    secs_grid = (sec_index - t0).total_seconds().to_numpy()
    cd = pd.Series(np.interp(secs_grid, secs_since_start, cum), sec_index)
    return (cd.diff(5) / 5).shift(-2)  # centered 5 s difference, m/s


def boat_speed_runs_from_events(data_pkl) -> list[tuple[pd.Timestamp, pd.Timestamp, float]]:
    """Return [(run_start, run_end, planned_speed_kph), ...] from the
    'boat_speed_run' events written by DataReader.import_notes()."""
    events = data_pkl.event_data
    runs_df = events[events["key"] == "boat_speed_run"].copy()
    if runs_df.empty:
        raise ValueError(
            "No 'boat_speed_run' events found in event_data. Was the deployment's "
            "01_raw-data/<deployment>_00_Notes.xlsx reshaped into the long "
            "date/time/type/key/value/duration format and re-ingested via step 00?"
        )
    runs_df["start"] = pd.to_datetime(runs_df["datetime"])
    runs_df["end"] = runs_df["start"] + pd.to_timedelta(runs_df["duration"], unit="s")
    return sorted(
        (row.start, row.end, float(row.value))
        for row in runs_df.itertuples()
    )


def twenty_second_bins(runs, strava_speed: pd.Series, propeller: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for a, b, planned_kph in runs:
        if planned_kph <= 0:
            continue  # dock/zero-speed runs carry no calibration information
        t = a + pd.Timedelta(seconds=2)
        while t + pd.Timedelta(seconds=BIN_S) <= b - pd.Timedelta(seconds=2):
            e = t + pd.Timedelta(seconds=BIN_S)
            window = strava_speed.loc[t:e - pd.Timedelta(seconds=1)]
            if len(window) >= BIN_S * 0.5:
                row = {"t0": t, "strava_mps": window.mean(), "planned_mps": planned_kph / 3.6}
                for lid, series in propeller.items():
                    row[lid] = series.loc[t:e - pd.Timedelta(seconds=1)].mean()
                rows.append(row)
            t = e
    return pd.DataFrame(rows)


def fit_loggers(B: pd.DataFrame, logger_ids: list[str], fouling_cutoff: dict[str, pd.Timestamp] | None = None):
    fit = {}
    fouling_cutoff = fouling_cutoff or {}
    for lid in logger_ids:
        zero = (B[lid] < ZERO_COUNT_MAX) & (B.strava_mps > MIN_MOVING_MPS)
        ok = ~zero
        a, b = np.polyfit(B[lid][ok], B.strava_mps[ok], 1)
        res = B.strava_mps - (a * B[lid] + b)
        sd = res[ok].std()
        imp = pd.Series(False, index=B.index)
        if zero.any():
            imp = (~zero) & (res > IMPACT_SD * sd) & (B.strava_mps >= IMPACT_SPEED_FRAC * B.strava_mps[zero].min())
        stall = zero | imp
        B[lid + "_zero"], B[lid + "_impacted"], B[lid + "_stall"] = zero, imp, stall
        ok = ~stall
        a, b = np.polyfit(B[lid][ok], B.strava_mps[ok], 1)
        r2 = np.corrcoef(B.strava_mps[ok], B[lid][ok])[0, 1] ** 2
        rmse = np.sqrt(np.mean((a * B[lid][ok] + b - B.strava_mps[ok]) ** 2))
        a2, b2 = np.polyfit(B[lid], B.strava_mps, 1)
        r22 = np.corrcoef(B.strava_mps, B[lid])[0, 1] ** 2
        onset = B.strava_mps[stall].min() if stall.any() else np.nan
        fit[lid] = dict(
            slope=a, intercept=b, R2=r2, RMSE_mps=rmse, n_bins=int(ok.sum()), n_excluded=int(stall.sum()),
            n_zero_count=int(zero.sum()), n_impacted_1SD=int(imp.sum()), stall_onset_mps=onset,
            stall_first_time=(B.t0[stall].min() if stall.any() else pd.NaT),
            R2_all_bins=r22, slope_all=a2, intercept_all=b2,
        )
        if lid in fouling_cutoff:
            cutoff = fouling_cutoff[lid]
            cl = B.t0 < cutoff
            if cl.sum() < 2:
                print(
                    f"⚠️ Only {int(cl.sum())} bin(s) before fouling cutoff {cutoff} for {lid}; "
                    "skipping the clean-bin fit (need at least 2 to fit a line)."
                )
                continue
            B[lid + "_fouled"] = ~cl
            ac, bc = np.polyfit(B[lid][cl], B.strava_mps[cl], 1)
            r2c = np.corrcoef(B.strava_mps[cl], B[lid][cl])[0, 1] ** 2
            fit[lid].update(
                clean_slope=ac, clean_intercept=bc, clean_R2=r2c,
                clean_RMSE_mps=float(np.sqrt(np.mean((ac * B[lid][cl] + bc - B.strava_mps[cl]) ** 2))),
                clean_n=int(cl.sum()), fouled_n=int((~cl).sum()), fouling_onset=str(cutoff),
            )
    return fit


def make_figure(B, fit, strava_speed, propeller, logger_ids, window, outdir, prefix,
                 rudder_photo=None, fouling_photo=None, fouling_logger=None):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUT,
        "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False,
    })
    T0, T1 = window
    has_photo = rudder_photo and os.path.exists(rudder_photo)
    n_loggers = len(logger_ids)

    fig = plt.figure(figsize=(8.5, 11))
    height_ratios = [6.4, 3.2] if has_photo or n_loggers else [1, 0.01]
    gs = GridSpec(2, 1, height_ratios=[6.4, 3.2], hspace=.16, left=.075, right=.97, top=.915, bottom=.085, figure=fig)
    width_ratios = [5.2, 2.8] if has_photo else [1, 0.001]
    top = gs[0].subgridspec(n_loggers, 2, width_ratios=width_ratios, wspace=.22, hspace=.18)

    axs = []
    for i, lid in enumerate(logger_ids):
        ax = fig.add_subplot(top[i, 0], sharex=axs[0] if axs else None)
        axs.append(ax)
        f = fit[lid]
        fp = dict(slope=f["clean_slope"], intercept=f["clean_intercept"]) if "clean_slope" in f else f
        color = LOGGER_COLORS.get(lid, "#444444")
        ax.plot(strava_speed.index, strava_speed.values, color="#6b6a63", alpha=.45, lw=1.4,
                label="GD-01 watch (gold standard)")
        cs = propeller[lid].rolling(5, center=True, min_periods=1).mean()
        p = (cs * fp["slope"] + fp["intercept"])[T0:T1].where(cs[T0:T1] >= 0.5, 0.0)
        ax.plot(p.index, p.values, color=color, lw=1.3, label=f"{lid} propeller-predicted")
        for _, r_ in B[B[lid + "_stall"]].iterrows():
            ax.axvspan(r_.t0, r_.t0 + pd.Timedelta(seconds=BIN_S), color="#c4382b", alpha=.12, lw=0)
        ax.set_xlim(T0, T1)
        ax.set_ylim(0, 5)
        ax.set_ylabel("Speed (m/s)")
        ax.grid(axis="y", color=GRID, lw=.6)
        sec_ = ax.secondary_yaxis(
            "right",
            functions=(lambda y, f=fp: (y - f["intercept"]) / f["slope"], lambda c, f=fp: c * f["slope"] + f["intercept"]),
        )
        sec_.set_ylabel(f"{lid} propeller count (per s)", color=color)
        sec_.tick_params(colors=color)
        sec_.spines["right"].set_color(color)
        if not pd.isna(f["stall_first_time"]):
            t_ = f["stall_first_time"]
            ax.annotate("propeller stalls\nfrom here", xy=(t_, 0.15), xytext=(t_ - pd.Timedelta(minutes=9), 0.45),
                        fontsize=7, color="#c4382b", fontweight="bold", ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color="#c4382b", lw=1.4))
        ax.text(.005, .93, lid, transform=ax.transAxes, color=color, fontsize=11, fontweight="bold", va="top")
        if lid == fouling_logger and "clean_slope" in f:
            if fouling_photo and os.path.exists(fouling_photo):
                from PIL import Image
                ins = ax.inset_axes([.005, .50, .17, .49])
                ins.imshow(Image.open(fouling_photo))
                ins.set_xticks([]); ins.set_yticks([])
                for sp in ins.spines.values():
                    sp.set_edgecolor(color); sp.set_linewidth(1.5)
            pc = ((cs * f["slope"] + f["intercept"])[T0:T1]).where(cs[T0:T1] >= 0.5, 0.0)
            ax.plot(pc.index, pc.values, color="#0b5a3e", lw=1.1, ls="--")
            onset_ts = pd.Timestamp(f["fouling_onset"])
            ax.axvline(onset_ts, color="#0b5a3e", lw=.8, ls=":")
            ax.annotate(f"fouling onset {onset_ts.strftime('%H:%M:%S')}", xy=(onset_ts, 4.4),
                        xytext=(onset_ts + pd.Timedelta(minutes=7), 4.6), fontsize=6.3, color="#0b5a3e",
                        fontweight="bold", ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>", color="#0b5a3e", lw=1.1))
            ax.text(onset_ts + pd.Timedelta(seconds=70), 3.85, "solid: clean-bin fit; dashed: all-bin fit",
                     fontsize=6, color=INK, ha="left", va="center")
        if i == 0:
            ax.legend(loc="lower left", fontsize=6.5, frameon=False, bbox_to_anchor=(0, 1.0), ncol=2)
        if i < n_loggers - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            # matplotlib's date formatter displays in UTC unless told otherwise,
            # even when the underlying data is a tz-aware local index.
            ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M", tz=T0.tzinfo))
            ax.set_xlabel(f"Local time ({T0.tzname()}), {T0.strftime('%Y-%m-%d')}")

    fig.suptitle("Speed calibration: Little Leonardo propeller loggers vs GD-01 watch", x=.075, ha="left",
                 fontsize=11, fontweight="bold", y=.985)
    fig.text(.075, .944,
              "Colored = propeller count converted to speed with each logger's 20 s regression; right axes show the matching counts.\n"
              "Red bands = stalled or stall-impacted 20 s bins (excluded from fits).",
              fontsize=6.8, color=MUT, ha="left")

    if has_photo:
        from PIL import Image
        rc = top[:, 1].subgridspec(1, 1)
        axp = fig.add_subplot(rc[0])
        im = Image.open(rudder_photo)
        axp.imshow(im)
        axp.axis("off")

    bot = gs[1].subgridspec(1, n_loggers, wspace=.28)
    RED = "#c4382b"
    for i, lid in enumerate(logger_ids):
        ax = fig.add_subplot(bot[i])
        f = fit[lid]
        st = B[lid + "_stall"]
        color = LOGGER_COLORS.get(lid, "#444444")
        has_clean = "clean_slope" in f
        if has_clean:
            fo = B[lid + "_fouled"]
            ax.scatter(B.strava_mps[~fo], B[lid][~fo], s=14, color=color, alpha=.9, lw=0)
            ax.scatter(B.strava_mps[fo], B[lid][fo], s=20, facecolor="none", edgecolor=color, lw=1.1)
        else:
            ax.scatter(B.strava_mps[~st], B[lid][~st], s=14, color=color, alpha=.85, lw=0)
            ax.scatter(B.strava_mps[st], B[lid][st], s=30, facecolor="none", edgecolor=RED, lw=1.3)
        xx = np.linspace(0, 5, 50)
        ax.plot(xx, (xx - f["intercept"]) / f["slope"], color=INK, lw=1.2, ls="--" if has_clean else "-")
        if has_clean:
            xc = np.linspace(0, B.strava_mps[~B[lid + "_fouled"]].max(), 20)
            ax.plot(xc, (xc - f["clean_intercept"]) / f["clean_slope"], color="#0b5a3e", lw=1.5, ls="-")
            xe = np.linspace(B.strava_mps[~B[lid + "_fouled"]].max(), 5, 20)
            ax.plot(xe, (xe - f["clean_intercept"]) / f["clean_slope"], color="#0b5a3e", lw=1, ls=":")
        ymax = max(250, float(B[lid].max()) * 1.1)
        ax.set_xlim(0, 5); ax.set_ylim(0, ymax); ax.grid(color=GRID, lw=.6); ax.spines["right"].set_visible(False)
        ax.set_xlabel("GD-01 speed (m/s), 20 s bin")
        if i == 0:
            ax.set_ylabel("Propeller count (mean per s)")
        ax.set_title(lid, color=color, fontsize=10, fontweight="bold", loc="left")
        if has_clean:
            ax.text(.25, 1.02, f"clean (solid): speed = {f['clean_slope']:.4f} c + {f['clean_intercept']:.2f}; R2 {f['clean_R2']:.2f}\n"
                                f"all bins (dashed): {f['slope']:.4f} c + {f['intercept']:.2f}; R2 {f['R2']:.2f}",
                    transform=ax.transAxes, va="bottom", fontsize=5.6, color=INK)
        else:
            ax.text(.26, 1.02, f"speed = {f['slope']:.4f} x count + {f['intercept']:.2f} (m/s)\n"
                                f"R2 = {f['R2']:.2f}, RMSE = {f['RMSE_mps']:.2f} m/s, n = {f['n_bins']}",
                    transform=ax.transAxes, va="bottom", fontsize=6, color=INK)
        if st.any():
            on = f["stall_onset_mps"]
            ax.axvline(on, color=RED, ls="--", lw=.9, alpha=.8)
            ax.text(on + .06, ymax * .9, f"stall onset\n~{on:.1f} m/s", fontsize=6.4, color=RED, fontweight="bold",
                    ha="left", va="top")
            sx, sy = B.strava_mps[st].mean(), B[lid][st].mean()
            ax.annotate(f"n = {int(st.sum())} excluded", xy=(sx, sy + ymax * .03), xytext=(4.2, ymax * .46),
                        fontsize=6.6, color=RED, fontweight="bold", ha="center", va="center",
                        bbox=dict(fc="white", ec="none", alpha=.85, pad=1.5),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3))

    scales = {lid: 1 / (fit[lid].get("clean_slope") or fit[lid]["slope"]) for lid in logger_ids}
    scale_text = "   |   ".join(f"{lid} ~{v:.0f}" for lid, v in scales.items())
    fig.text(.075, .022, f"Propeller scale (counts per s for each 1 m/s of boat speed, approx.): {scale_text}\n"
                          "Speed (m/s) = count / scale.", fontsize=7, color=INK, ha="left", va="center")

    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    O = outdir.rstrip("/") + "/"
    fig.savefig(O + prefix + "speed_calibration_page_figure_editable.svg")
    fig.savefig(O + prefix + "speed_calibration_page_figure.png", dpi=200)
    fig.savefig(O + prefix + "speed_calibration_page_figure.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deployment-folder", required=True, help="Deployment folder containing outputs/data.pkl")
    ap.add_argument("--loggers", nargs="+", default=["LL-04", "LL-05", "LL-06"], help="LL logger IDs to calibrate")
    ap.add_argument("--window-start", default=None, help="Local time window start shown in time series, e.g. 13:15:00")
    ap.add_argument("--window-end", default=None, help="Local time window end shown in time series, e.g. 13:56:00")
    ap.add_argument("--fouling-logger", default=None, help="Logger ID to apply a clean-bin fouling fit to, if any")
    ap.add_argument("--fouling-cutoff", default=None, help="Local timestamp before which --fouling-logger's bins are 'clean', e.g. '2024-06-06 13:29:00'")
    ap.add_argument("--rudder-photo", default=None, help="Optional labeled rudder-mount photo")
    ap.add_argument("--fouling-photo", default=None, help="Optional fouling close-up photo for --fouling-logger")
    ap.add_argument("--outdir", default=None, help="Defaults to <deployment-folder>/outputs/figures")
    ap.add_argument("--prefix", default=pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M_"))
    args = ap.parse_args()

    outdir = args.outdir or os.path.join(args.deployment_folder, "outputs", "figures")
    os.makedirs(outdir, exist_ok=True)

    print(f"Loading data.pkl from {args.deployment_folder} ...")
    data_pkl = load_data_pkl(args.deployment_folder)
    deployment_tz = data_pkl.deployment_info.get("Time Zone") or "UTC"

    propeller = propeller_signals_for_loggers(data_pkl, args.loggers)
    strava_speed = strava_track_for_deployment(data_pkl, deployment_tz)
    runs = boat_speed_runs_from_events(data_pkl)
    print(f"Found {len(runs)} boat_speed_run events ({sum(1 for *_, s in runs if s > 0)} moving).")

    B = twenty_second_bins(runs, strava_speed, propeller)
    print(f"Built {len(B)} 20 s bins across {len(args.loggers)} logger(s).")

    fouling_cutoff = None
    if args.fouling_logger and args.fouling_cutoff:
        cutoff_ts = pd.Timestamp(args.fouling_cutoff)
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize(deployment_tz)
        fouling_cutoff = {args.fouling_logger: cutoff_ts}

    fit = fit_loggers(B, args.loggers, fouling_cutoff)

    fit_df = pd.DataFrame(fit).T
    O, P = outdir.rstrip("/") + "/", args.prefix
    fit_df.to_csv(O + P + "propeller_vs_gd01_fit_20s_bins.csv")
    B.to_csv(O + P + "20s_bins_gd01_vs_propeller.csv", index=False)
    print(fit_df.round(4).to_string())

    if args.window_start and args.window_end:
        date_str = B.t0.iloc[0].strftime("%Y-%m-%d")
        window = (
            pd.Timestamp(f"{date_str} {args.window_start}").tz_localize(deployment_tz),
            pd.Timestamp(f"{date_str} {args.window_end}").tz_localize(deployment_tz),
        )
    else:
        pad = pd.Timedelta(minutes=2)
        window = (B.t0.min() - pad, B.t0.max() + pd.Timedelta(seconds=BIN_S) + pad)

    make_figure(B, fit, strava_speed, propeller, args.loggers, window, outdir, P,
                rudder_photo=args.rudder_photo, fouling_photo=args.fouling_photo,
                fouling_logger=args.fouling_logger)
    print(f"Wrote figure + CSVs to {outdir} with prefix '{P}'")


if __name__ == "__main__":
    main()
