"""Leave-one-deployment-out (LODO) check against a frozen reference segmentation run.

Adds held-out-deployment validation to a run that is already published (or
otherwise frozen) without re-running or changing it: reads the reference run
folder (features/ and supervised/) and writes only to ``output_dir``. New runs
get the same check from the supervised stage (``supervised.lodo``).

Steps
  0. Rebuild the labeled set exactly as ``cmd_supervised`` does, from the
     reference run's features_filtered.parquet and the deployments' data.pkl.
  1. Sanity check: class counts and the random holdout must reproduce the
     reference run's supervised_report.json and holdout_predictions.parquet
     (same window_keys and predictions); otherwise SanityCheckFailed.
  2. Leave-one-deployment-out via ``lodo.evaluate``, a fresh uncalibrated RF per
     held-out deployment.
  3. Tables, JSON summary, per-deployment accuracy plot, training diagram and a
     5-line plain summary.

Command line: ``scripts/leave_one_deployment_out.py``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from pyologger.analyze_data import lodo
from pyologger.analyze_data import segmentation_pipeline as sp

NON_FEATURE_COLS = {"dataset_id", "deployment_id", "window_start", "window_end", "window_seconds", "window_key"}



def load_reference_expectations(ref_dir: str) -> Dict:
    """Class counts and random-holdout metrics the reference run reported."""
    with open(os.path.join(ref_dir, "supervised", "supervised_report.json")) as f:
        report = json.load(f)
    rep = report["holdout_classification_report"]
    return {
        "class_counts": {str(k): int(v) for k, v in report["class_counts"].items()},
        "accuracy": float(rep["accuracy"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "n_test": int(rep["macro avg"]["support"]),
    }


def build_labeled_set(
    ctx: sp.RunContext, features_path: str
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame, Dict, pd.DataFrame]:
    """Mirror cmd_supervised: features -> window_key -> labels from data.pkl -> keep mask."""
    cdf = pd.read_parquet(features_path).reset_index(drop=True)
    cdf["window_key"] = sp._build_window_key_series(cdf)
    feat_cols = [
        c for c in cdf.columns
        if c not in NON_FEATURE_COLS
        and pd.api.types.is_numeric_dtype(cdf[c])
        and not str(c).startswith("__")
    ]
    supervised_cfg = ctx.run_cfg["supervised"]
    model_df, label_scan_report = sp._collect_supervised_labels(
        ctx,
        cdf,
        list(supervised_cfg.get("label_event_keys") or []),
        sp._normalized_label_prefixes(ctx.run_cfg),
        label_group_map=sp._build_supervised_label_group_map(supervised_cfg),
        drop_label_set=sp._build_supervised_drop_label_set(supervised_cfg),
    )
    keep = sp._observed_label_keep_mask(model_df["observed_label"])
    labeled_df = model_df.loc[keep].copy()
    labeled_df["observed_label"] = labeled_df["observed_label"].astype(str)
    all_windows = cdf[["deployment_id", "window_start"]].copy()
    return labeled_df, feat_cols, label_scan_report, supervised_cfg, all_windows


def sanity_check(
    labeled_df: pd.DataFrame,
    feat_cols: List[str],
    supervised_cfg: Dict,
    label_scan_report: pd.DataFrame,
    ref_dir: str,
) -> Dict:
    """Return a report dict; ``passed`` is False if anything differs from the reference run."""
    expected = load_reference_expectations(ref_dir)
    X = lodo.feature_matrix(labeled_df, feat_cols)
    y = labeled_df["observed_label"]
    counts = y.value_counts().to_dict()
    counts_ok = {str(k): int(v) for k, v in counts.items()} == expected["class_counts"]

    ms_scan = pd.read_parquet(os.path.join(ref_dir, "supervised", "label_scan_report.parquet"))
    per_dep = (
        ms_scan[["deployment_id", "windows_labeled"]].rename(columns={"windows_labeled": "reference_windows_labeled"})
        .merge(
            label_scan_report[["deployment_id", "windows_labeled"]].rename(columns={"windows_labeled": "now_windows_labeled"}),
            on="deployment_id",
            how="outer",
        )
    )
    per_dep["differs"] = per_dep["reference_windows_labeled"] != per_dep["now_windows_labeled"]

    X_train, X_test, y_train, y_test, _, key_test, split_summary = sp._split_supervised_train_test(
        X=X, y=y, labeled_df=labeled_df, supervised_cfg=supervised_cfg
    )
    rf = sp._build_supervised_estimator(supervised_cfg, "random_forest")
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    ms_holdout = pd.read_parquet(os.path.join(ref_dir, "supervised", "holdout_predictions.parquet"))
    keys_match = set(ms_holdout["window_key"]) == set(key_test)
    merged = ms_holdout.merge(
        pd.DataFrame({"window_key": key_test.values, "y_true_now": y_test.values, "y_pred_now": y_pred}),
        on="window_key",
        how="inner",
    )
    n_pred_agree = int((merged["y_pred"] == merged["y_pred_now"]).sum())
    n_true_agree = int((merged["y_true"] == merged["y_true_now"]).sum())

    passed = (
        counts_ok
        and len(y_test) == expected["n_test"]
        and keys_match
        and np.isclose(acc, expected["accuracy"])
        and np.isclose(macro_f1, expected["macro_f1"])
    )
    return {
        "passed": bool(passed),
        "n_labeled": int(len(labeled_df)),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "expected_class_counts": expected["class_counts"],
        "class_counts_match": bool(counts_ok),
        "per_deployment_windows_labeled": per_dep.to_dict("records"),
        "random_split": {
            **split_summary,
            "n_test": int(len(y_test)),
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "expected_n_test": expected["n_test"],
            "expected_accuracy": expected["accuracy"],
            "expected_macro_f1": expected["macro_f1"],
            "window_keys_match_reference": bool(keys_match),
            "y_true_agree_with_reference": f"{n_true_agree}/{len(merged)}",
            "y_pred_agree_with_reference": f"{n_pred_agree}/{len(merged)}",
        },
        "_random_split_y_test": y_test,
        "_random_split_y_pred": pd.Series(y_pred, index=y_test.index),
        "_random_split_key_test": key_test,
    }


class SanityCheckFailed(RuntimeError):
    """The labeled set or random split no longer reproduces the reference run."""


@dataclass
class LodoRun:
    labeled_df: pd.DataFrame
    feat_cols: List[str]
    supervised_cfg: Dict
    summary_lines: List[str]


def run(config: str, run_name: str, reference_run_dir: str, output_dir: str,
        provenance: Dict[str, str]) -> LodoRun:
    """Steps 0-4 (see the module docstring); writes only to ``output_dir``.

    ``provenance`` (e.g. the code version) is recorded in lodo_summary.json.
    Raises SanityCheckFailed (after writing sanity_check_failed.json) if step 1 fails.
    """
    os.makedirs(output_dir, exist_ok=True)
    ref = reference_run_dir
    features_path = os.path.join(ref, "features", "features_filtered.parquet")
    ctx = sp._resolve_run_context(config, run_name)
    in_scope = sorted({str(s["deployment_id"]) for s in ctx.scope})
    dep_to_group = lodo.deployment_groups(in_scope, ctx.run_cfg.get("groups") or {})

    # Step 0
    labeled_df, feat_cols, label_scan_report, supervised_cfg, all_windows = build_labeled_set(ctx, features_path)
    label_order = sorted(labeled_df["observed_label"].unique())

    # Step 1
    sanity = sanity_check(labeled_df, feat_cols, supervised_cfg, label_scan_report, ref)
    sanity_public = {k: v for k, v in sanity.items() if not k.startswith("_")}
    if not sanity["passed"]:
        with open(os.path.join(output_dir, "sanity_check_failed.json"), "w") as f:
            json.dump(sanity_public, f, indent=2, default=str)
        raise SanityCheckFailed(
            "labeled set or random split does not reproduce the reference run:\n"
            + json.dumps(sanity_public, indent=2, default=str))
    random_split = lodo.RandomSplit(
        y_true=sanity["_random_split_y_test"],
        y_pred=sanity["_random_split_y_pred"],
        test_keys=set(sanity["_random_split_key_test"]),
    )

    # Step 2
    result = lodo.evaluate(
        labeled_df, feat_cols, label_order,
        make_estimator=lambda: sp._build_supervised_estimator(supervised_cfg, "random_forest"),
        random_split=random_split,
        deployments_in_scope=in_scope,
        deployment_group=dep_to_group,
    )

    # Step 3
    out = output_dir
    windows_out = labeled_df[["window_key", "deployment_id", "window_start", "window_end", "observed_label"]].copy()
    windows_out["group"] = windows_out["deployment_id"].map(dep_to_group)
    windows_out["random_split_role"] = np.where(windows_out["window_key"].isin(random_split.test_keys), "test", "train")
    windows_out.to_csv(os.path.join(out, "lodo_labeled_windows.csv"), index=False)
    result.predictions[["window_key", "deployment_id", "group", "y_true", "y_pred", "pred_confidence", "correct"]].to_csv(
        os.path.join(out, "lodo_predictions.csv"), index=False)
    result.per_deployment.to_csv(os.path.join(out, "lodo_per_deployment_metrics.csv"), index=False)
    pd.concat([result.random_report, result.pooled_report], ignore_index=True).to_csv(
        os.path.join(out, "lodo_pooled_classification_report.csv"), index=False)
    result.confusion.to_csv(os.path.join(out, "lodo_pooled_confusion_matrix.csv"))
    result.comparison.to_csv(os.path.join(out, "lodo_vs_random_split.csv"))
    pooled = result.summary["pooled"]
    lodo.plot_per_deployment_accuracy(result.per_deployment, pooled["lodo"]["accuracy"],
                                      pooled["random_split"]["accuracy"], os.path.join(out, "lodo_per_deployment_accuracy.png"))
    with open(os.path.join(ref, "features", "feature_filter_report.json")) as f:
        filter_report = json.load(f)
    flow = lodo.flow_boxes_from_run_cfg(ctx.run_cfg, filter_report, len(all_windows), len(feat_cols), labeled_df,
                                      in_scope, label_order)
    diagram_paths = lodo.write_training_diagram(
        os.path.join(out, "lodo_training_diagram"),
        f"{run_name}: data flow, labels, validation and per-class performance",
        flow, all_windows, labeled_df, label_order, random_split, result,
        label_display=supervised_cfg.get("label_display") or {},
        repo_colors=sp._load_repo_color_mapping(),
    )

    summary = {
        "run_name": run_name,
        **{k: v for k, v in result.summary.items() if k != "folds"},
        "n_features": len(feat_cols),
        "class_order": label_order,
        "folds": result.folds,
        "sanity_check": sanity_public,
        "model": {
            "estimator": "RandomForestClassifier (uncalibrated, as in the supervised-stage random holdout)",
            "n_estimators": int(supervised_cfg["rf_n_estimators"]),
            "min_samples_leaf": int(supervised_cfg["rf_min_samples_leaf"]),
            "class_weight": supervised_cfg["rf_class_weight"],
            "random_state": 42,
        },
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "python_executable": sys.executable,
        **provenance,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "features": features_path,
            "reference_holdout": os.path.join(ref, "supervised", "holdout_predictions.parquet"),
            "reference_report": os.path.join(ref, "supervised", "supervised_report.json"),
            "labels_from": [sp._data_pkl_path(ctx, ds, dep) for ds, dep in
                            sorted(set(zip(labeled_df["dataset_id"], labeled_df["deployment_id"])))],
            "config": os.path.abspath(config),
        },
        "outputs": {"diagram": diagram_paths},
    }
    with open(os.path.join(out, "lodo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Step 4 (display names from supervised.label_display)
    _, names, _ = lodo.label_style(label_order, supervised_cfg.get("label_display") or {}, {})
    cmp_ = result.comparison
    class_rows = cmp_.loc[label_order].sort_values("delta")
    drops = ", ".join(f"{names[lbl]} {r['random_split']:.2f}→{r['lodo']:.2f}" for lbl, r in class_rows.head(3).iterrows())
    per = result.per_deployment
    noisy = per[per["n_labeled"] < lodo.NOISY_DEPLOYMENT_THRESHOLD]
    noisy_txt = ", ".join(f"{d} (n={n})" for d, n in zip(noisy["deployment_id"], noisy["n_labeled"])) or "none"
    lodo_p, rand = pooled["lodo"], pooled["random_split"]
    lines = [
        f"- Leave-one-deployment-out pooled accuracy {lodo_p['accuracy']:.3f} (balanced {lodo_p['balanced_accuracy']:.3f}, "
        f"macro F1 {lodo_p['macro_f1']:.3f}) vs {rand['accuracy']:.3f} for the random window split "
        f"(test fraction {float(supervised_cfg['test_size']):g}).",
        f"- {result.summary['n_deployments_with_labels']} of {len(in_scope)} deployments have labeled windows "
        f"({len(labeled_df)} windows); the {len(result.summary['deployments_without_labels'])} unlabeled deployments can't be held out.",
        f"- Classes that drop most (F1, random→LODO): {drops}.",
        f"- Per-deployment accuracy ranges {per['accuracy'].min():.2f}–{per['accuracy'].max():.2f}.",
        f"- Deployments with fewer than {lodo.NOISY_DEPLOYMENT_THRESHOLD} labeled windows (noisy estimates): {noisy_txt}.",
    ]
    with open(os.path.join(out, "lodo_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return LodoRun(labeled_df=labeled_df, feat_cols=feat_cols, supervised_cfg=supervised_cfg, summary_lines=lines)
