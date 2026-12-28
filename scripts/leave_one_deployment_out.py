"""Command line for pyologger.analyze_data.frozen_run_lodo (see its docstring).

Example (run from pyologger/ with the root venv):
    SEGMENTATION_RUNS_PATH=segmentation_runs.yaml ../venv/bin/python scripts/leave_one_deployment_out.py \
        --run-name <run> \
        --reference-run-dir <data>/<dataset>/00_Meta-Analysis/<frozen segmentation folder>/<run>

The output defaults to <reference-run-dir>/../../lodo_check/<run-name>.
Use the scikit-learn version the reference run was trained with: the random holdout must
reproduce exactly, or the script stops.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The venv's installed pyologger is stale; import the repo copy.
sys.path.insert(0, REPO_ROOT)

from pyologger.analyze_data.frozen_run_lodo import SanityCheckFailed, run  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "config.yaml"))
    parser.add_argument("--run-name", required=True, help="Run name in segmentation_runs.yaml")
    parser.add_argument("--reference-run-dir", required=True,
                        help="Frozen run folder holding features/ and supervised/ (read only)")
    parser.add_argument("--output-dir", help="Default: <reference-run-dir>/../../lodo_check/<run-name>")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.reference_run_dir))),
                                       "lodo_check", args.run_name)
    return args


def git_commit_hash() -> str:
    out = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def main() -> int:
    args = parse_args()
    try:
        result = run(args.config, args.run_name, args.reference_run_dir, args.output_dir,
                     provenance={"git_commit": git_commit_hash()})
    except SanityCheckFailed as err:
        print(f"Sanity check FAILED: {err}", file=sys.stderr)
        return 2
    print("\n".join(result.summary_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
