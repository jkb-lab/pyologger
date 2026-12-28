# Video-analysis workflow (optional; separate from the tag-processing Snakefile).
#
# Run from pyologger/:
#   snakemake -s video_analysis.smk -j1                       # every configured video run (V1, V2, V3)
#   snakemake -s video_analysis.smk -j1 video_detect_all      # V3 only
#   snakemake -s video_analysis.smk -j1 video_pose_all        # V1 (+ V2 where a run has a `tag` block)
#   snakemake -s video_analysis.smk -j1 --configfile demo_config.yaml ...
#
# Steps (per-clip outputs land in <media_dir>/03_annotated-video/; see pyologger/utils/media_paths.py):
#   V1  pose estimation (MediaPipe for humans, DeepLabCut SuperAnimal for animals) -> body axes + overlay
#   V2  merge V1 orientation with the tag recorded at the same time (runs with a `tag` block)
#   V3  multi-animal detection boxes (text-prompted, e.g. "penguin") + within-clip track IDs
#   V4  individual identity from coloured marks (runs for V3 runs with an `identity_constraints` file)
# Config blocks: video_pose_runs (V1/V2), video_detect_runs (V3).

configfile: "config.yaml"

import pathlib
import sys

# Same interpreter choice as the main Snakefile: the root EcoViz_DiveDB venv.
_venv_python = pathlib.Path(workflow.basedir).parent / "venv" / "bin" / "python3"
PYTHON = str(_venv_python) if _venv_python.exists() else sys.executable
ACTIVE_CONFIG = (getattr(workflow, "overwrite_configfiles", None) or getattr(workflow, "configfiles", None)
                 or ["config.yaml"])[0]

video_pose_runs = config.get("video_pose_runs") or {}
video_detect_runs = config.get("video_detect_runs") or {}

video_pose_markers = [f".snakemake_video/{r}/V1_pose_vector.done" for r in video_pose_runs]
video_pose_markers += [f".snakemake_video/{r}/V2_video_tag_compare.done"
                       for r, cfg in video_pose_runs.items() if (cfg or {}).get("tag")]
video_detect_markers = [f".snakemake_video/{r}/V3_detect_track.done" for r in video_detect_runs]
video_detect_markers += [f".snakemake_video/{r}/V4_identity.done"
                         for r, cfg in video_detect_runs.items() if (cfg or {}).get("identity_constraints")]


rule all:
    input:
        video_pose_markers + video_detect_markers


rule video_pose_all:
    input:
        video_pose_markers


rule video_detect_all:
    input:
        video_detect_markers


# Step V1: pose estimation -> core vector CSVs + overlay into 03_annotated-video/
rule video_pose_vector:
    output:
        ".snakemake_video/{run_name}/V1_pose_vector.done"
    params:
        python=PYTHON
    shell:
        "{params.python} workflows/V1_pose_vector.py --config {ACTIVE_CONFIG} --run-name {wildcards.run_name} && mkdir -p $(dirname {output}) && touch {output}"


# Step V2: merge V1 orientation with the tag recorded at the same time (runs with a `tag` block)
rule video_tag_compare:
    input:
        ".snakemake_video/{run_name}/V1_pose_vector.done"
    output:
        ".snakemake_video/{run_name}/V2_video_tag_compare.done"
    params:
        python=PYTHON
    shell:
        "{params.python} workflows/V2_video_tag_compare.py --config {ACTIVE_CONFIG} --run-name {wildcards.run_name} && mkdir -p $(dirname {output}) && touch {output}"


# Step V3: multi-animal detection + within-clip tracking -> boxes/tracks CSVs + overlay into 03_annotated-video/
rule video_detect_track:
    output:
        ".snakemake_video/{run_name}/V3_detect_track.done"
    params:
        python=PYTHON
    shell:
        "{params.python} workflows/V3_detect_track.py --config {ACTIVE_CONFIG} --run-name {wildcards.run_name} && mkdir -p $(dirname {output}) && touch {output}"


# Step V4: name tracked animals from coloured marks (dataset-specific constraints file) -> identity CSVs + overlay
rule video_identity:
    input:
        ".snakemake_video/{run_name}/V3_detect_track.done"
    output:
        ".snakemake_video/{run_name}/V4_identity.done"
    params:
        python=PYTHON
    shell:
        "{params.python} workflows/V4_identity.py --config {ACTIVE_CONFIG} --run-name {wildcards.run_name} && mkdir -p $(dirname {output}) && touch {output}"
