"""Leave-one-deployment-out (LODO) validation and training diagram for the supervised RF stage.

The supervised stage's random holdout splits labeled *windows*, so windows from
the same deployment (often the same bout) land in both train and test. This
module adds a leave-one-deployment-out evaluation: for each deployment with
labels, fit a fresh estimator on every other deployment and predict the held-out
one, then pool the predictions.

The unit is the deployment rather than the organism, because logger settings
(sampling rate, attachment, firmware) can differ between deployments of the
same animal.

Outputs (in ``out_dir``):
    lodo_predictions.parquet   one row per labeled window
    lodo_per_deployment.csv    accuracy etc. per held-out deployment
    lodo_classification_report.csv  pooled per-class + overall
    lodo_confusion_matrix.csv  rows = true, cols = predicted
    lodo_vs_random_split.csv   per-class F1 and overall, both schemes
    lodo_per_deployment_accuracy.png
    training_diagram.{png,pdf}               data flow, labels, both split schemes, confusion matrices, per-class performance
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402

DEPLOYMENT_COL = "deployment_id"
NOISY_DEPLOYMENT_THRESHOLD = 10

# Validated default categorical slots (dataviz reference palette), fixed order.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#cfcfcf"
CONFUSION_INK = "#2e4057"  # single neutral hue for confusion shading, so it never reads as a class colour
INK = "#191919"
INK2 = "#666666"
GRID = "#d9d9d9"
UNLABELED = "#ececec"
TRAIN = "#b3b3b3"  # light enough not to read as a dark class colour (e.g. Resting); dark text on it


@dataclass
class RandomSplit:
    """The supervised stage's random window-level holdout, for comparison."""

    y_true: pd.Series
    y_pred: pd.Series
    test_keys: set


@dataclass
class LodoResult:
    predictions: pd.DataFrame
    per_deployment: pd.DataFrame
    pooled_report: pd.DataFrame
    random_report: pd.DataFrame
    confusion: pd.DataFrame
    comparison: pd.DataFrame
    folds: List[Dict]
    summary: Dict


# --------------------------------------------------------------------------- evaluation


def feature_matrix(df: pd.DataFrame, feat_cols: Sequence[str]) -> pd.DataFrame:
    """Same cleaning as the supervised stage: ±inf -> NaN -> 0."""
    return df[list(feat_cols)].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def leave_one_deployment_out(
    labeled_df: pd.DataFrame,
    feat_cols: Sequence[str],
    make_estimator: Callable[[], object],
) -> Tuple[pd.DataFrame, List[Dict]]:
    """Fit a fresh estimator per held-out deployment; return pooled predictions and fold notes."""
    X = feature_matrix(labeled_df, feat_cols)
    y = labeled_df["observed_label"].astype(str)
    groups = labeled_df[DEPLOYMENT_COL].astype(str)
    all_classes = sorted(y.unique())
    frames, folds = [], []
    for fold, (train_idx, test_idx) in enumerate(LeaveOneGroupOut().split(X, y, groups)):
        est = make_estimator()
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = est.predict_proba(X.iloc[test_idx])
        held = groups.iloc[test_idx].iloc[0]
        frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "window_key": labeled_df["window_key"].iloc[test_idx].values,
                    DEPLOYMENT_COL: held,
                    "y_true": y.iloc[test_idx].values,
                    "y_pred": est.classes_[proba.argmax(axis=1)],
                    "pred_confidence": proba.max(axis=1),
                }
            )
        )
        folds.append(
            {
                "fold": fold,
                "held_out": held,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "classes_missing_from_train": sorted(set(all_classes) - set(est.classes_)),
            }
        )
    preds = pd.concat(frames, ignore_index=True)
    preds["correct"] = preds["y_true"] == preds["y_pred"]
    return preds, folds


def per_deployment_metrics(preds: pd.DataFrame, deployment_group: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for ind, g in preds.groupby(DEPLOYMENT_COL):
        present = sorted(g["y_true"].unique())
        rows.append(
            {
                DEPLOYMENT_COL: ind,
                "group": deployment_group[ind],
                "n_labeled": int(len(g)),
                "accuracy": accuracy_score(g["y_true"], g["y_pred"]),
                "balanced_accuracy": balanced_accuracy_score(g["y_true"], g["y_pred"]),
                # Macro F1 over the classes this deployment has labels for.
                "macro_f1": f1_score(g["y_true"], g["y_pred"], labels=present, average="macro", zero_division=0),
                "classes_present": ";".join(present),
                "class_counts": ";".join(f"{k}:{v}" for k, v in g["y_true"].value_counts().sort_index().items()),
            }
        )
    return pd.DataFrame(rows).sort_values(["group", DEPLOYMENT_COL]).reset_index(drop=True)


def pooled_report(y_true: pd.Series, y_pred: pd.Series, label_order: List[str], scheme: str) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=label_order, output_dict=True, zero_division=0)
    rows = [
        {"scheme": scheme, "label": lbl, "precision": rep[lbl]["precision"], "recall": rep[lbl]["recall"],
         "f1": rep[lbl]["f1-score"], "support": int(rep[lbl]["support"])}
        for lbl in label_order
    ]
    n = int(len(y_true))
    rows += [
        {"scheme": scheme, "label": "accuracy", "f1": accuracy_score(y_true, y_pred), "support": n},
        {"scheme": scheme, "label": "balanced_accuracy", "f1": balanced_accuracy_score(y_true, y_pred), "support": n},
        {"scheme": scheme, "label": "macro_f1",
         "f1": f1_score(y_true, y_pred, labels=label_order, average="macro", zero_division=0), "support": n},
    ]
    return pd.DataFrame(rows)


def evaluate(
    labeled_df: pd.DataFrame,
    feat_cols: Sequence[str],
    label_order: List[str],
    make_estimator: Callable[[], object],
    random_split: RandomSplit,
    deployments_in_scope: Sequence[str],
    deployment_group: Dict[str, str],
) -> LodoResult:
    """Leave-one-deployment-out over the labeled set, compared with the random split.

    Raises ValueError when fewer than two deployments have labels; callers decide
    whether that is a skip or an error.
    """
    labeled_deployments = sorted(labeled_df[DEPLOYMENT_COL].astype(str).unique())
    if len(labeled_deployments) < 2:
        raise ValueError(
            f"Leave-one-deployment-out (LODO) validation needs labels from at least 2 deployments; "
            f"found {len(labeled_deployments)} ({labeled_deployments})."
        )
    preds, folds = leave_one_deployment_out(labeled_df, feat_cols, make_estimator)
    preds["group"] = preds[DEPLOYMENT_COL].map(deployment_group)
    per_ind = per_deployment_metrics(preds, deployment_group)

    lolo_rep = pooled_report(preds["y_true"], preds["y_pred"], label_order, "lodo")
    rand_rep = pooled_report(random_split.y_true, random_split.y_pred, label_order, "random_split")
    cm = confusion_matrix(preds["y_true"], preds["y_pred"], labels=label_order)
    confusion = pd.DataFrame(cm, index=pd.Index(label_order, name="true"), columns=label_order)

    comparison = pd.concat([rand_rep, lolo_rep], ignore_index=True).pivot(index="label", columns="scheme", values="f1")
    comparison = comparison.loc[label_order + ["accuracy", "balanced_accuracy", "macro_f1"],
                                ["random_split", "lodo"]]
    comparison["delta"] = comparison["lodo"] - comparison["random_split"]
    comparison.index.name = "metric (per-class rows are F1)"

    summary = {
        "unit": DEPLOYMENT_COL,
        "n_deployments_in_scope": len(deployments_in_scope),
        "n_deployments_with_labels": len(labeled_deployments),
        "n_windows": int(len(labeled_df)),
        "deployments_without_labels": sorted(set(deployments_in_scope) - set(labeled_deployments)),
        "noisy_deployments_lt_10_windows": per_ind.loc[per_ind["n_labeled"] < NOISY_DEPLOYMENT_THRESHOLD, DEPLOYMENT_COL].tolist(),
        "pooled": {
            scheme: {m: float(comparison.loc[m, scheme]) for m in ("accuracy", "balanced_accuracy", "macro_f1")}
            for scheme in ("random_split", "lodo")
        },
        "per_class_f1": {
            lbl: {"random_split": float(comparison.loc[lbl, "random_split"]),
                  "lodo": float(comparison.loc[lbl, "lodo"])}
            for lbl in label_order
        },
        "per_deployment_accuracy": dict(zip(per_ind[DEPLOYMENT_COL], per_ind["accuracy"].astype(float))),
        "folds": folds,
    }
    return LodoResult(preds, per_ind, lolo_rep, rand_rep, confusion, comparison, folds, summary)


def write_outputs(result: LodoResult, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    result.predictions.to_parquet(os.path.join(out_dir, "lodo_predictions.parquet"), index=False)
    result.per_deployment.to_csv(os.path.join(out_dir, "lodo_per_deployment.csv"), index=False)
    pd.concat([result.random_report, result.pooled_report], ignore_index=True).to_csv(
        os.path.join(out_dir, "lodo_classification_report.csv"), index=False)
    result.confusion.to_csv(os.path.join(out_dir, "lodo_confusion_matrix.csv"))
    result.comparison.to_csv(os.path.join(out_dir, "lodo_vs_random_split.csv"))
    plot_per_deployment_accuracy(
        result.per_deployment,
        result.summary["pooled"]["lodo"]["accuracy"],
        result.summary["pooled"]["random_split"]["accuracy"],
        os.path.join(out_dir, "lodo_per_deployment_accuracy.png"),
    )


# --------------------------------------------------------------------------- plotting helpers


def deployment_groups(deployments_in_scope: Sequence[str], groups: Dict[str, Sequence[str]]) -> Dict[str, str]:
    """Map each deployment to its run-config group; deployments in no group get 'all'."""
    out = {str(dep): "all" for dep in deployments_in_scope}
    out.update({str(dep): str(grp) for grp, deps in groups.items() for dep in deps})
    return out


def short_name(deployment: str) -> str:
    return str(deployment).split("_")[-1]


def label_style(
    labels: Sequence[str],
    label_display: Dict[str, Dict[str, str]],
    repo_colors: Dict[str, str],
) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """Order, display name and colour for each class.

    ``label_display`` is the run config's ``supervised.label_display``
    ({canonical: {name, color}}, in legend order; optional per class). Colour
    falls back to color_mappings.json by display name, then by canonical name,
    then to unused slots of the validated palette. Classes not listed in
    ``label_display`` follow the listed ones, alphabetically.
    """
    present = set(labels)
    order = [lbl for lbl in label_display if lbl in present] + sorted(present - set(label_display))
    names = {lbl: str(label_display.get(lbl, {}).get("name") or lbl) for lbl in order}
    colors: Dict[str, str] = {}
    for lbl in order:
        for cand in (label_display.get(lbl, {}).get("color"), repo_colors.get(names[lbl]), repo_colors.get(lbl)):
            if isinstance(cand, str):
                colors[lbl] = cand
                break
    used = {c.lower() for c in colors.values()}
    free = [c for c in CATEGORICAL if c.lower() not in used]
    for lbl in order:
        if lbl not in colors:
            colors[lbl] = free.pop(0) if free else OTHER_COLOR
    return order, names, colors


def text_color_on(color: str) -> str:
    """INK or white, whichever reads better on ``color`` (relative luminance)."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(color))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.3 else INK


def edge_color(color: str) -> Tuple[float, float, float]:
    """A darker shade of ``color`` so pale class colours keep a visible outline."""
    return tuple(0.62 * np.array(matplotlib.colors.to_rgb(color)))


def group_colors(groups: Sequence[str]) -> Dict[str, str]:
    uniq = list(dict.fromkeys(groups))
    return {g: (CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER_COLOR) for i, g in enumerate(uniq)}


def _clean(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=3)


def _panel_label(ax, letter: str, title: str) -> None:
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                fontsize=12, fontweight="bold", color=INK, va="bottom")
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(18, 8), textcoords="offset points",
                fontsize=10.5, color=INK, va="bottom")


def plot_per_deployment_accuracy(per_ind: pd.DataFrame, pooled_acc: float, random_acc: float, out_path: str) -> None:
    df = per_ind.sort_values(["group", DEPLOYMENT_COL]).reset_index(drop=True)
    gcol = group_colors(df["group"])
    fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * len(df) + 2.5), 4.2))
    bars = ax.bar(range(len(df)), df["accuracy"], color=[gcol[g] for g in df["group"]], edgecolor="white", lw=2)
    for bar, n in zip(bars, df["n_labeled"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"n={n}", ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.axhline(pooled_acc, color=INK, lw=1.2, label=f"held-out deployment, pooled = {pooled_acc:.3f}")
    ax.axhline(random_acc, color=INK2, lw=1.0, ls="--", label=f"random window split = {random_acc:.3f}")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([short_name(d) for d in df[DEPLOYMENT_COL]], rotation=0 if len(df) <= 10 else 60)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy on held-out deployment", color=INK)
    ax.set_title("Leave-one-deployment-out random forest", color=INK)
    _clean(ax)
    ax.spines["left"].set_visible(True)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in gcol.values()]
    lh, ll = ax.get_legend_handles_labels()
    ax.legend(handles + lh, list(gcol) + ll, frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- training diagram


def flow_boxes_from_run_cfg(
    run_cfg: Dict,
    feature_filter_report: Dict,
    n_windows: int,
    n_features: int,
    labeled_df: pd.DataFrame,
    deployments_in_scope: Sequence[str],
    label_order: List[str],
) -> List[Tuple[str, str]]:
    """(title, body) boxes describing raw data -> labeled set, built from the run config.

    Channel names use ``supervised.signal_display`` (project-specific names, e.g.
    stroke_rate -> Stride rate) when the run config gives one.
    """
    groups = run_cfg.get("groups") or {}
    group_txt = "\n".join(f"{g}: {len(v)}" for g, v in list(groups.items())[:4]) if groups else ""
    signal_names = run_cfg["supervised"].get("signal_display") or {}
    channels = [str(signal_names.get(c, c)) for c in (run_cfg.get("channel_feature_spec") or {})]
    chan_txt = "\n".join(channels[:6]) + (f"\n+{len(channels) - 6} more" if len(channels) > 6 else "")
    supervised_cfg = run_cfg["supervised"]
    sources = supervised_cfg.get("label_event_keys") or supervised_cfg.get("label_prefixes") or []
    src_txt = "\n".join(str(s) for s in sources[:3]) + (f"\n+{len(sources) - 3} more" if len(sources) > 3 else "")
    n_lab = int(len(labeled_df))
    n_lab_ind = int(labeled_df[DEPLOYMENT_COL].nunique())
    hours = labeled_df["window_seconds"].sum() / 3600.0
    corr = feature_filter_report["corr_threshold"]
    return [
        ("Scope",
         f"{len(run_cfg['dataset_ids'])} dataset(s)\n{len(deployments_in_scope)} deployments\n{group_txt}"),
        ("Processed channels", chan_txt),
        ("Windows",
         f"{run_cfg['duration_s']:g}-s windows\n{n_windows:,} in total\n≤{run_cfg['max_chunks_per_deployment']:,} per deployment"),
        ("Features",
         f"{feature_filter_report['input_feature_count']} candidates\ndrop |r| > {corr:g} → {n_features}\n"
         f"normalised per\n{run_cfg['normalization_level']}"),
        ("Label join",
         f"state events matching\n{src_txt}\n→ {len(label_order)} classes"),
        ("Labeled set",
         f"{n_lab:,} windows\n= {100 * n_lab / n_windows:.2f}% of all windows\n= {hours:.1f} h\n"
         f"from {n_lab_ind} of {len(deployments_in_scope)} deployments"),
    ]


def _draw_flow(ax, boxes: List[Tuple[str, str]]) -> None:
    ax.axis("off")
    _panel_label(ax, "A", "From processed data to the labeled training set")
    n = len(boxes)
    gap = 0.12 / max(1, n - 1)
    w = (0.988 - gap * (n - 1)) / n
    y, h = 0.04, 0.86
    for i, (title, body) in enumerate(boxes):
        x = 0.006 + i * (w + gap)
        last = i == n - 1
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc="#f2f2f2" if last else "white", ec=INK if last else INK2, lw=1.0,
                                    transform=ax.transAxes))
        ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=9, fontweight="bold", color=INK,
                transform=ax.transAxes)
        ax.text(x + w / 2, y + h - 0.2, body, ha="center", va="top", fontsize=7.6, color=INK,
                transform=ax.transAxes, linespacing=1.35)
        if not last:
            ax.add_patch(FancyArrowPatch((x + w + 0.002, y + h / 2), (x + w + gap - 0.002, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.1,
                                         transform=ax.transAxes))


def _draw_timelines(ax, all_windows: pd.DataFrame, labeled: pd.DataFrame, rows: List[str], colors: Dict[str, str]) -> None:
    _panel_label(ax, "B", "Where the labels are: labeled windows on each deployment's record (days since its first window)")
    spans = all_windows[all_windows[DEPLOYMENT_COL].isin(rows)].groupby(DEPLOYMENT_COL)["window_start"].agg(["min", "max"])
    max_days = float(((spans["max"] - spans["min"]).dt.total_seconds() / 86400).max())
    min_w = max_days / 450.0  # labeled windows are drawn at least this wide so they show
    for r, ind in enumerate(rows):
        yb = len(rows) - 1 - r
        t0 = spans.loc[ind, "min"]
        dur = (spans.loc[ind, "max"] - t0).total_seconds() / 86400
        ax.add_patch(Rectangle((0, yb - 0.32), dur, 0.64, fc=UNLABELED, ec="none"))
        g = labeled[labeled[DEPLOYMENT_COL] == ind]
        x = ((g["window_start"] - t0).dt.total_seconds() / 86400).to_numpy()
        w = np.maximum(g["window_seconds"].to_numpy() / 86400, min_w)
        for xi, wi, lbl in zip(x, w, g["observed_label"]):
            ax.add_patch(Rectangle((xi, yb - 0.32), wi, 0.64, fc=colors[lbl], ec=edge_color(colors[lbl]), lw=0.4))
        ax.text(-max_days * 0.01, yb, short_name(ind), ha="right", va="center", fontsize=9, color=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, max_days)
    ax.set_yticks([])
    ax.set_xlabel("days since first window", fontsize=8, color=INK2)
    _clean(ax)
    ax.annotate(f"grey = unlabeled windows; coloured marks are labeled windows, drawn ≥{min_w * 24 * 60:.0f} min wide so they show",
                (1, 0), xycoords="axes fraction", xytext=(0, -30), textcoords="offset points",
                ha="right", va="top", fontsize=7.3, color=INK2)


def _draw_class_counts(ax, all_windows: pd.DataFrame, labeled: pd.DataFrame, rows: List[str],
                       label_order: List[str], colors: Dict[str, str]) -> None:
    ax.set_title("labeled windows per deployment", fontsize=9, color=INK, loc="left")
    n_all = all_windows[DEPLOYMENT_COL].value_counts()
    xmax = 0
    for r, ind in enumerate(rows):
        yb = len(rows) - 1 - r
        counts = labeled.loc[labeled[DEPLOYMENT_COL] == ind, "observed_label"].value_counts()
        left = 0
        for lbl in label_order:
            n = int(counts.get(lbl, 0))
            if n:
                ax.barh(yb, n, left=left, height=0.64, color=colors[lbl], edgecolor="white", linewidth=1.0)
                ax.barh(yb, n, left=left, height=0.64, fill=False, edgecolor=edge_color(colors[lbl]), linewidth=0.4)
                left += n
        ax.text(left, yb, f"  {left}  ({100 * left / n_all[ind]:.1f}%)", va="center", fontsize=8, color=INK)
        xmax = max(xmax, left)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, xmax * 1.45)
    ax.set_yticks([])
    ax.set_xlabel("windows (% of that deployment's windows)", fontsize=8, color=INK2)
    _clean(ax)


def _densest_stretch(labeled: pd.DataFrame, ind: str, span: pd.Timedelta) -> pd.Timestamp:
    ws = labeled.loc[labeled[DEPLOYMENT_COL] == ind, "window_start"].sort_values().reset_index(drop=True)
    counts = np.searchsorted(ws.values, (ws + span).values) - np.arange(len(ws))
    return ws.iloc[int(np.argmax(counts))]


def _draw_zoom(ax, all_windows: pd.DataFrame, labeled: pd.DataFrame, ind: str, colors: Dict[str, str],
               test_keys: set) -> None:
    window_s = float(labeled["window_seconds"].median())
    span = pd.Timedelta(seconds=window_s * 240)
    t0 = _densest_stretch(labeled, ind, span) - pd.Timedelta(seconds=window_s * 20)
    t1 = t0 + span
    _panel_label(ax, "C", f"Zoom: {short_name(ind)}, {t0:%d %b %Y %H:%M}–{t1:%H:%M} — every window as a rectangle")
    starts = all_windows.loc[(all_windows[DEPLOYMENT_COL] == ind) & (all_windows["window_start"] >= t0)
                             & (all_windows["window_start"] < t1), "window_start"]
    lab = labeled[labeled[DEPLOYMENT_COL] == ind].set_index("window_start")
    for t in starts:
        x0 = (t - t0).total_seconds() / 60
        x1 = x0 + window_s / 60
        if t in lab.index:
            row = lab.loc[t]
            ax.add_patch(Rectangle((x0, 0.1), x1 - x0, 0.8, fc=colors[row["observed_label"]], ec=edge_color(colors[row["observed_label"]]), lw=0.5))
            if row["window_key"] in test_keys:
                ax.plot((x0 + x1) / 2, 1.08, marker="v", ms=4, color=INK, clip_on=False)
        else:
            ax.add_patch(Rectangle((x0, 0.1), x1 - x0, 0.8, fc=UNLABELED, ec="white", lw=0.6))
    ax.set_xlim(0, span.total_seconds() / 60)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([])
    ax.set_xlabel(f"minutes after {t0:%H:%M} (timestamps as stored, {t0.tzinfo})", fontsize=8, color=INK2)
    _clean(ax)
    ax.annotate("▼ = window in the random-split TEST set; unmarked neighbours from the same bout are in TRAIN",
                (1, 0), xycoords="axes fraction", xytext=(0, -30), textcoords="offset points",
                ha="right", va="top", fontsize=7.3, color=INK2)


def _draw_random_split(ax, labeled: pd.DataFrame, rows: List[str], test_keys: set, random_acc: float) -> None:
    _panel_label(ax, "D", f"Random split by window (accuracy {random_acc:.3f})")
    xmax = 0
    for r, ind in enumerate(rows):
        yb = len(rows) - 1 - r
        is_test = labeled.loc[labeled[DEPLOYMENT_COL] == ind, "window_key"].isin(test_keys)
        nte, ntr = int(is_test.sum()), int((~is_test).sum())
        ax.barh(yb, ntr, height=0.6, color=TRAIN, edgecolor="white", lw=1.0)
        ax.barh(yb, nte, left=ntr, height=0.6, color="white", edgecolor=INK, lw=1.0)
        ax.text(ntr + nte, yb, f"  {ntr} / {nte}", va="center", fontsize=7.8, color=INK)
        ax.text(0, yb, f"{short_name(ind)}  ", ha="right", va="center", fontsize=9, color=INK)
        xmax = max(xmax, ntr + nte)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, xmax * 1.3)
    ax.set_yticks([])
    ax.set_xlabel("labeled windows (train / test)", fontsize=8, color=INK2)
    _clean(ax)
    ax.annotate("every deployment sits in both train and test → per-deployment leakage",
                (1, 0), xycoords="axes fraction", xytext=(0, -30), textcoords="offset points",
                ha="right", va="top", fontsize=7.6, color=INK)


def _draw_folds(ax, labeled: pd.DataFrame, rows: List[str], result: LodoResult) -> None:
    pooled = result.summary["pooled"]["lodo"]
    _panel_label(ax, "E", f"Leave-one-deployment-out (pooled accuracy {pooled['accuracy']:.3f}, "
                 f"balanced {pooled['balanced_accuracy']:.3f})")
    ax.axis("off")
    n_by = labeled[DEPLOYMENT_COL].value_counts()
    acc_by = result.per_deployment.set_index(DEPLOYMENT_COL)["accuracy"]
    n_unlab = len(result.summary["deployments_without_labels"])
    cols = rows + (["__unlabeled__"] if n_unlab else [])
    k = len(rows)
    show_text = k <= 8
    x0, y0 = 0.1, 0.1
    acc_w = 0.1
    cw = (0.98 - acc_w - x0) / len(cols)
    acc_x = x0 + len(cols) * cw + acc_w / 2
    ch = 0.68 / k
    for j, c in enumerate(cols):
        if c == "__unlabeled__":
            lbl = f"{n_unlab} unlabeled"
        else:
            lbl = f"{short_name(c)}\nn={n_by[c]}" if show_text else short_name(c)
        ax.text(x0 + j * cw + cw / 2, y0 + k * ch + 0.02, lbl, ha="center", va="bottom", color=INK,
                fontsize=8.5 if show_text else 6.5, rotation=0 if show_text else 60, transform=ax.transAxes)
    ax.text(acc_x, y0 + k * ch + 0.02, "held-out\naccuracy", ha="center", va="bottom", color=INK,
            fontsize=8.5 if show_text else 6.5, transform=ax.transAxes)
    for i, held in enumerate(rows):
        yb = y0 + (k - 1 - i) * ch
        ax.text(x0 - 0.01, yb + ch / 2, f"run {i + 1}", ha="right", va="center",
                fontsize=7.8 if show_text else 6.5, color=INK, transform=ax.transAxes)
        ax.text(acc_x, yb + ch / 2, f"{acc_by[held]:.2f}", ha="center", va="center",
                fontsize=7.8 if show_text else 6.5, color=INK, transform=ax.transAxes)
        for j, c in enumerate(cols):
            xb = x0 + j * cw
            if c == "__unlabeled__":
                face, edge, lw, txt, tc = "white", GRID, 0.8, "not used", INK2
            elif c == held:
                face, edge, lw, tc, txt = "white", INK, 1.6, INK, "test"
            else:
                face, edge, lw, tc, txt = TRAIN, "white", 1.0, INK, "train"
            ax.add_patch(Rectangle((xb + 0.003, yb + 0.006), cw - 0.006, ch - 0.012, fc=face, ec=edge, lw=lw,
                                   transform=ax.transAxes))
            if show_text:
                ax.text(xb + cw / 2, yb + ch / 2, txt, ha="center", va="center", fontsize=7.6, color=tc,
                        fontweight="bold" if c == held else "normal", transform=ax.transAxes)
    ax.text(x0, y0 - 0.05, "Fresh, uncalibrated RF per run (same features and settings). The held-out test sets are\n"
            "pooled: each window is predicted once, by a model that never saw that deployment.",
            ha="left", va="top", fontsize=7.3, color=INK2, transform=ax.transAxes)


def _draw_confusion(ax, y_true: pd.Series, y_pred: pd.Series, label_order: List[str], names: Dict[str, str],
                    letter: str, title: str) -> None:
    """Counts in each cell; shading = share of the true class (row), so the diagonal reads as recall."""
    cm = confusion_matrix(y_true, y_pred, labels=label_order)
    row_tot = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, row_tot, out=np.zeros_like(cm, dtype=float), where=row_tot > 0)
    acc = accuracy_score(y_true, y_pred)
    _panel_label(ax, letter, f"{title} (accuracy {acc:.3f}, n={len(y_true)})")
    k = len(label_order)
    base = np.array([1.0, 1.0, 1.0])
    shade = np.array(matplotlib.colors.to_rgb(CONFUSION_INK))
    for i in range(k):
        for j in range(k):
            f = frac[i, j]
            ax.add_patch(Rectangle((j, k - 1 - i), 1, 1, fc=base + (shade - base) * f, ec="white", lw=2))
            if cm[i, j]:
                ax.text(j + 0.5, k - 1 - i + 0.5, f"{cm[i, j]}\n{100 * f:.0f}%", ha="center", va="center",
                        fontsize=7.6, color="white" if f > 0.55 else INK,
                        fontweight="bold" if i == j else "normal")
    ax.set_xlim(0, k)
    ax.set_ylim(0, k)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(k) + 0.5)
    ax.set_xticklabels([names[lbl] for lbl in label_order], rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(np.arange(k) + 0.5)
    ax.set_yticklabels([f"{names[lbl]} ({row_tot[i, 0]})" for i, lbl in enumerate(label_order)][::-1], fontsize=8, color=INK)
    ax.set_xlabel("predicted", fontsize=8, color=INK2)
    ax.set_ylabel("observed (n)", fontsize=8, color=INK2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)


def _draw_per_class(fig, spec, label_order: List[str], random_report: pd.DataFrame, lolo_report: pd.DataFrame,
                    names: Dict[str, str], colors: Dict[str, str]) -> None:
    """Dumbbells per class: random split (hollow) vs held-out deployment (filled), for precision, recall, F1."""
    rand = random_report.set_index("label")
    lolo = lolo_report.set_index("label")
    sub = spec.subgridspec(1, 3, wspace=0.18)
    k = len(label_order)
    for m, (col, name) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        ax = fig.add_subplot(sub[0, m])
        if m == 0:
            _panel_label(ax, "H", "Performance per behaviour class")
        for i, lbl in enumerate(label_order):
            yb = k - 1 - i
            a, b = float(rand.loc[lbl, col]), float(lolo.loc[lbl, col])
            ax.plot([a, b], [yb, yb], color=GRID, lw=2, zorder=1)
            ax.scatter([a], [yb], s=46, facecolor="white", edgecolor=INK2, lw=1.4, zorder=2, clip_on=False)
            ax.scatter([b], [yb], s=46, facecolor=INK, edgecolor="white", lw=1.4, zorder=3, clip_on=False)
            if m == 2:
                ax.text(1.1, yb, f"{b:.2f}", va="center", fontsize=7.6, color=INK)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.6, k - 0.4)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel(name, fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _clean(ax)
        if m == 0:
            ax.set_yticks(range(k))
            ax.set_yticklabels([names[lbl] for lbl in label_order[::-1]], fontsize=8, color=INK)
            for tick, lbl in zip(ax.get_yticklabels(), label_order[::-1]):
                tick.set_bbox(dict(fc=colors[lbl], ec=edge_color(colors[lbl]), lw=0.8, boxstyle="round,pad=0.25"))
                tick.set_color(text_color_on(colors[lbl]))
        else:
            ax.set_yticks([])
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, mew=1.4, ms=7),
                       plt.Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=7)],
              labels=["random split", "held-out deployment"], frameon=False, fontsize=7.6,
              loc="upper center", bbox_to_anchor=(-0.7, -0.2), ncol=2)


def write_training_diagram(
    out_base: str,
    title: str,
    flow_boxes: List[Tuple[str, str]],
    all_windows: pd.DataFrame,
    labeled_df: pd.DataFrame,
    label_order: List[str],
    random_split: RandomSplit,
    result: LodoResult,
    label_display: Dict[str, Dict[str, str]],
    repo_colors: Dict[str, str],
) -> List[str]:
    """Write ``<out_base>.png`` and ``.pdf``.

    ``all_windows`` needs deployment_id and tz-aware window_start for every window;
    ``labeled_df`` also needs window_key, window_seconds and observed_label.
    ``label_display`` is the run's supervised.label_display (display names, colours,
    legend order); ``repo_colors`` is color_mappings.json. See ``label_style``.
    """
    label_order, names, colors = label_style(label_order, label_display, repo_colors)
    per_ind = result.per_deployment.sort_values(["group", DEPLOYMENT_COL])
    rows = per_ind[DEPLOYMENT_COL].tolist()
    zoom_ind = per_ind.sort_values("n_labeled", ascending=False)[DEPLOYMENT_COL].iloc[0]
    k = len(rows)
    row_h = 0.32
    n_cls = len(label_order)
    cm_h = max(3.2, 0.48 * n_cls + 1.0)
    fig_h = 2.2 + 0.6 + max(1.6, row_h * k + 0.6) + 1.3 + max(2.2, 0.32 * k + 1.0) + cm_h + 1.4
    fig = plt.figure(figsize=(15, fig_h))
    gs = fig.add_gridspec(5, 2, height_ratios=[2.0, max(1.6, row_h * k + 0.6), 0.75, max(2.0, 0.3 * k + 0.9), cm_h],
                          width_ratios=[3.3, 1.0], hspace=0.75, wspace=0.08,
                          left=0.07, right=0.98, top=1 - 0.75 / fig_h, bottom=1.0 / fig_h)
    _draw_flow(fig.add_subplot(gs[0, :]), flow_boxes)
    _draw_timelines(fig.add_subplot(gs[1, 0]), all_windows, labeled_df, rows, colors)
    _draw_class_counts(fig.add_subplot(gs[1, 1]), all_windows, labeled_df, rows, label_order, colors)
    _draw_zoom(fig.add_subplot(gs[2, :]), all_windows, labeled_df, zoom_ind, colors, random_split.test_keys)
    bottom = gs[3, :].subgridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.14)
    _draw_random_split(fig.add_subplot(bottom[0, 0]), labeled_df, rows, random_split.test_keys,
                       result.summary["pooled"]["random_split"]["accuracy"])
    _draw_folds(fig.add_subplot(bottom[0, 1]), labeled_df, rows, result)
    cms = gs[4, :].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.42)
    _draw_confusion(fig.add_subplot(cms[0, 0]), random_split.y_true, random_split.y_pred, label_order, names, "F",
                    "Random window split")
    _draw_confusion(fig.add_subplot(cms[0, 1]), result.predictions["y_true"], result.predictions["y_pred"],
                    label_order, names, "G", "Held-out deployment, pooled")
    _draw_per_class(fig, cms[0, 2], label_order, result.random_report, result.pooled_report, names, colors)

    named = [c for c in label_order if colors[c] != OTHER_COLOR]
    handles = [Rectangle((0, 0), 1, 1, fc=colors[c], ec=edge_color(colors[c]), lw=0.5) for c in named]
    labels = [names[c] for c in named]
    if len(named) < len(label_order):
        handles.append(Rectangle((0, 0), 1, 1, fc=OTHER_COLOR))
        labels.append("other classes")
    handles += [Rectangle((0, 0), 1, 1, fc=UNLABELED), Rectangle((0, 0), 1, 1, fc=TRAIN),
                Rectangle((0, 0), 1, 1, fc="white", ec=INK)]
    labels += ["unlabeled", "train", "test"]
    flow_bottom = gs[0, :].get_position(fig).y0
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, flow_bottom - 0.35 / fig_h), ncol=len(labels),
               frameon=False, fontsize=8.5, handlelength=1.3, columnspacing=1.4)
    fig.suptitle(title, fontsize=13, color=INK, x=0.07, ha="left")
    paths = []
    for ext in ("png", "pdf"):
        path = f"{out_base}.{ext}"
        fig.savefig(path, dpi=200)
        paths.append(path)
    plt.close(fig)
    return paths
