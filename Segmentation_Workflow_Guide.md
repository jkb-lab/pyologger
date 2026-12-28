# Segmentation Workflow

Current segmentation pipeline using `Snakefile` and `segmentation_runs.yaml`.

## Marker Path

Stage markers are written outside the repo to avoid inflating the Docker build context.
The root is derived from `paths.local_private_meta_analysis_data` in `config.yaml`:

```text
<local_private_meta_analysis_data>/segmentation/<run_name>/
```

Set a shell variable for convenience:

```bash
MARKERS_BASE=$(python3 -c "import yaml; c=yaml.safe_load(open('config.yaml')); print(c['paths']['local_private_meta_analysis_data'])")/segmentation
```

## Stages

- `09_qc.done`
- `10_algorithmic.done`
- `11_features.done`
- `12_unsupervised.done`
- `13_supervised.done`
- `14_summary.done`

## Run Commands

All commands from `pyologger/`. Set `RUN_NAME` and `MARKERS_BASE` first (see above).

**Full run:**

```bash
RUN_NAME=mian_mile_sleep_transfer_rf
snakemake -s Snakefile --configfile config.yaml --cores 4 \
  ${MARKERS_BASE}/${RUN_NAME}/14_summary.done
```

**Up to a specific stage:**

```bash
# QC + algorithmic only
snakemake -s Snakefile --configfile config.yaml --cores 4 \
  ${MARKERS_BASE}/${RUN_NAME}/10_algorithmic.done

# Features only
snakemake -s Snakefile --configfile config.yaml --cores 4 \
  ${MARKERS_BASE}/${RUN_NAME}/11_features.done
```

## Reset

Reset a run's markers to re-trigger stages from Snakemake:

```bash
# Reset all stages for a run
scripts/reset_segmentation_run.sh <run_name>

# Reset from a specific stage onward
scripts/reset_segmentation_run.sh <run_name> --scope algorithmic
scripts/reset_segmentation_run.sh <run_name> --scope features
scripts/reset_segmentation_run.sh <run_name> --scope unsupervised
scripts/reset_segmentation_run.sh <run_name> --scope supervised
scripts/reset_segmentation_run.sh <run_name> --scope summary

# Reset all runs
scripts/reset_segmentation_run.sh --all

# Preview without deleting
scripts/reset_segmentation_run.sh <run_name> --scope summary --dry-run
```

## Output Structure

Run data is written to `paths.local_private_meta_analysis_data` (or `paths.local_private_data/<dataset_id>/00_Meta-Analysis/` for single-dataset runs):

```text
segmentation/<analysis_id>/
  qc/
    qc_channels.csv
  segments/
    algorithmic_segments.parquet
  features/
    features_filtered.parquet
  clustering/
    clustered_windows.parquet
  supervised/
    supervised_predictions.parquet
    supervised_variant_predictions.parquet   # if ablation enabled
    lodo/                      # leave-one-deployment-out check (see below)
      training_diagram.png / .pdf
      lodo_*.csv / .parquet / _per_deployment_accuracy.png
  summary/
    method_budget_daily.parquet
    method_budget_hourly.parquet
```

## Leave-one-deployment-out (LODO) validation

The supervised stage's random holdout splits labeled *windows*, so windows from one
deployment (often one bout) land in both train and test. After that holdout, stage 13
also runs a leave-one-deployment-out check: for each `deployment_id` with labels, a
fresh uncalibrated RF (same features and settings) trains on every other deployment and
predicts the held-out one. The pooled predictions give the accuracy for unseen
deployments. The unit is the deployment, not the organism, because logger settings
(sampling rate, attachment, firmware) can differ between deployments of one animal;
two deployments of the same animal can therefore sit in train and test together.

- On by default; turn off per run with `supervised.config.lodo: false`.
- Skipped, with the reason recorded, when fewer than 2 deployments have labels.
- Results go to `supervised/lodo/` and to the `lodo` block of
  `supervised_report.json`.
- `training_diagram.png` shows: data flow from the run config, labeled vs unlabeled
  windows per deployment, a zoom on every window, train/test of the random split, the
  held-out folds, confusion matrices for both schemes, and precision/recall/F1 per class.
- Not run for transfer runs (`supervised.source_dataset_ids`), which already hold out
  configured deployments.
- Class names, colours and legend order come from the label group's optional
  `label_display` in `segmentation_runs.yaml`, e.g.
  `Active: {name: Travel, color: "#AD6969"}`, `Calm: {name: Grooming, ...}`. Use it to give
  canonical classes species-specific names in figures without changing the labels.
  Classes without an entry fall back to `color_mappings.json`, then the default palette.
  An optional `description` per class (e.g. `Grooming or repositioning`) is used as a subtitle.
  `signal_display` in the same label group renames channels for figures and write-ups
  (e.g. `stroke_rate.stroke_rate: Stride rate` for a terrestrial animal); the code keeps `stroke_rate`.
- For a run that is already frozen or published, run the same check without touching it:
  `scripts/leave_one_deployment_out.py --run-name <run> --reference-run-dir <frozen run folder>`.
  It first reproduces the reference run's random holdout exactly and stops if it can't
  (use the scikit-learn version the run was trained with). The same steps are importable as
  `pyologger.analyze_data.frozen_run_lodo.run`, e.g. from a paper's analysis repository.

## Cross-Dataset QC

Stage `09_qc` runs cross-dataset channel congruency checks automatically. To run standalone:

```bash
python3 scripts/run_cross_dataset_qc.py --config config.yaml --help
```

Or via the shared utility in Python:

```python
from pyologger.utils.cross_dataset_qc import run_cross_dataset_qc
```

## QA Checklist

After a run completes, verify:

- **Scope** — expected datasets/deployments present in `clustered_windows.parquet` or `supervised_predictions.parquet`
- **Features** — `features_filtered.parquet` non-empty with full deployment coverage
- **Clustering** — cluster distribution not collapsed to a single cluster
- **Supervised** — holdout diagnostics present; confidence distribution is reasonable; compare leave-one-deployment-out accuracy with the random split
- **Summary** — daily/hourly budget tables exist and contain expected method rows
- **Cross-dataset QC** — channel presence and units are congruent across run scope

## Review Notebook

`notebooks/SEGMENTATION_REVIEW.ipynb` is the canonical entrypoint for reviewing segmentation, clustering, and supervised outputs.
