import os

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from pyologger.analyze_data import lodo


def _labeled_frame(n_deployments: int = 3, n_per: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_deployments):
        dep = f"2024-01-0{i + 1}_test-00{i + 1}"
        t0 = pd.Timestamp("2024-01-01 06:00", tz="UTC") + pd.Timedelta(days=i)
        for k in range(n_per):
            label = ["Active", "Resting", "Feeding"][k % 3]
            shift = {"Active": 2.0, "Resting": -2.0, "Feeding": 0.0}[label]
            start = t0 + pd.Timedelta(seconds=30 * k)
            rows.append(
                {
                    "dataset_id": "ds",
                    "deployment_id": dep,
                    "window_start": start,
                    "window_seconds": 30.0,
                    "window_key": f"ds|{dep}|{start.isoformat()}",
                    "observed_label": label,
                    "f1": shift + rng.normal(0, 0.3),
                    "f2": rng.normal(0, 1.0),
                }
            )
    return pd.DataFrame(rows)


def _rf() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=20, random_state=0)


def _random_split(df: pd.DataFrame) -> lodo.RandomSplit:
    test = df.iloc[::3]
    return lodo.RandomSplit(y_true=test["observed_label"], y_pred=test["observed_label"], test_keys=set(test["window_key"]))


def test_each_deployment_held_out_once_and_never_in_its_own_training_fold():
    df = _labeled_frame()
    preds, folds = lodo.leave_one_deployment_out(df, ["f1", "f2"], _rf)
    assert len(preds) == len(df)
    assert preds["window_key"].is_unique
    assert sorted(f["held_out"] for f in folds) == sorted(df["deployment_id"].unique())
    for f in folds:
        assert f["n_train"] == int((df["deployment_id"] != f["held_out"]).sum())
    assert preds["correct"].mean() > 0.9  # separable synthetic classes


def test_evaluate_reports_both_schemes_and_unlabeled_deployments():
    df = _labeled_frame()
    in_scope = sorted(df["deployment_id"].unique()) + ["2024-02-01_test-099"]
    group = {d: "g" for d in in_scope}
    res = lodo.evaluate(df, ["f1", "f2"], ["Active", "Feeding", "Resting"], _rf, _random_split(df), in_scope, group)
    assert res.summary["deployments_without_labels"] == ["2024-02-01_test-099"]
    assert res.summary["pooled"]["random_split"]["accuracy"] == 1.0
    assert list(res.confusion.index) == ["Active", "Feeding", "Resting"]
    assert int(res.confusion.values.sum()) == len(df)
    assert set(res.comparison.columns) == {"random_split", "lodo", "delta"}


def test_evaluate_needs_two_labeled_deployments():
    df = _labeled_frame(n_deployments=1)
    with pytest.raises(ValueError, match="at least 2 deployments"):
        lodo.evaluate(df, ["f1", "f2"], ["Active", "Feeding", "Resting"], _rf, _random_split(df),
                    list(df["deployment_id"].unique()), {d: "g" for d in df["deployment_id"].unique()})


def test_outputs_and_training_diagram_are_written(tmp_path):
    df = _labeled_frame()
    labels = ["Active", "Feeding", "Resting"]
    inds = sorted(df["deployment_id"].unique())
    res = lodo.evaluate(df, ["f1", "f2"], labels, _rf, _random_split(df), inds, {d: "g" for d in inds})
    lodo.write_outputs(res, str(tmp_path))
    all_windows = pd.concat(
        [df[["deployment_id", "window_start"]],
         df[["deployment_id", "window_start"]].assign(window_start=lambda x: x["window_start"] + pd.Timedelta(hours=3))]
    )
    run_cfg = {
        "dataset_ids": ["ds"], "groups": {"g": inds}, "channel_feature_spec": {"odba.odba": {}},
        "duration_s": 30, "max_chunks_per_deployment": 1000, "normalization_level": "deployment",
        "supervised": {"label_prefixes": ["behavior_"]},
    }
    flow = lodo.flow_boxes_from_run_cfg(run_cfg, {"corr_threshold": 0.8, "input_feature_count": 4}, len(all_windows), 2,
                                      df, inds, labels)
    paths = lodo.write_training_diagram(str(tmp_path / "training_diagram"), "test", flow, all_windows, df, labels,
                                      _random_split(df), res,
                                        label_display={"Active": {"name": "Travel", "color": "#AD6969"}},
                                        repo_colors={})
    for name in ["lodo_predictions.parquet", "lodo_per_deployment.csv",
                 "lodo_confusion_matrix.csv", "lodo_vs_random_split.csv",
                 "lodo_per_deployment_accuracy.png"]:
        assert (tmp_path / name).exists()
    assert all(os.path.getsize(p) > 0 for p in paths)


def test_label_style_uses_display_config_then_repo_colours_then_palette():
    order, names, colors = lodo.label_style(
        ["Resting", "Active", "Feeding", "Novel"],
        {"Active": {"name": "Travel", "color": "#AD6969"}, "Resting": {"name": "Resting"}},
        {"Resting": "#5D5D5E", "Feeding": "#53D05A"},
    )
    assert order == ["Active", "Resting", "Feeding", "Novel"]  # config order first, then alphabetical
    assert names["Active"] == "Travel" and names["Feeding"] == "Feeding"
    assert colors["Active"] == "#AD6969"
    assert colors["Resting"] == "#5D5D5E"
    assert colors["Feeding"] == "#53D05A"
    assert colors["Novel"] not in {"#AD6969", "#5D5D5E", "#53D05A"}
