"""Offline ingest harness: exercises DataReader.read_files against a simulated
deployment folder with no Notion access, by constructing loggers_used/deployment_info
directly instead of pulling them from Metadata.

Usage:
    python3 tools/test_pyologger_ingest.py --dataset-folder <dir> --deployment <id>
"""
import argparse
import json
import os
import sys

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pyologger.load_data.datareader import DataReader

# MN-05 is a Manitty EDF logger (ECG/accel/gyro/mag/pressure/temp); its channel
# set matches the existing Manitty montage 'hr-montage_V3' exactly.
LOGGERS_USED = [
    {"Logger ID": "MN-05", "Manufacturer": "Manitty", "Montage ID": "hr-montage_V3", "Time Zone": "Pacific/Auckland"},
    {"Logger ID": "LL-04", "Manufacturer": "Little Leonardo", "Montage ID": "ll-velocity-tag_V1", "Time Zone": "Pacific/Auckland"},
    {"Logger ID": "LL-05", "Manufacturer": "Little Leonardo", "Montage ID": "ll-velocity-tag_V1", "Time Zone": "Pacific/Auckland"},
    {"Logger ID": "IS-01", "Manufacturer": "Abbott", "Montage ID": "istat-cg4-cg8_V1", "Time Zone": "Pacific/Auckland"},
]

DEPLOYMENT_INFO = {
    "Deployment Date": "2026-11-14",
    "Deployment Latitude": None,
    "Deployment Longitude": None,
    "Time Zone": "Pacific/Auckland",
}


def main():
    parser = argparse.ArgumentParser(description="Offline pyologger ingest test")
    parser.add_argument("--dataset-folder", required=True, help="Parent folder containing the deployment folder")
    parser.add_argument(
        "--deployment", required=True,
        help="Deployment ID (e.g. 2026-11-14_apfo-001; DataReader resolves a suffixed "
             "folder like '..._SIM' automatically, the same way it does for real deployments)",
    )
    parser.add_argument("--montage-path", default=os.path.join(PROJECT_ROOT, "montage_log.json"))
    args = parser.parse_args()

    data_pkl = DataReader(
        dataset_folder=args.dataset_folder,
        deployment_id=args.deployment,
        data_subfolder="01_raw-data",
        montage_path=args.montage_path,
        config={},
    )

    errors = []
    try:
        data_pkl.read_files(
            deployment_info=DEPLOYMENT_INFO,
            loggers_used=LOGGERS_USED,
            save_parq=False,
            save_netcdf=False,
        )
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        raise

    report = {
        "signals": {
            name: {
                "shape": list(df.shape),
                "logger_id": data_pkl.signal_info.get(name, {}).get("logger_id"),
                "channels": data_pkl.signal_info.get(name, {}).get("channels"),
            }
            for name, df in sorted(data_pkl.signal_data.items())
        },
        "event_count": len(data_pkl.event_data) if data_pkl.event_data is not None else 0,
        "event_keys": sorted(data_pkl.event_data["key"].unique().tolist()) if data_pkl.event_data is not None and not data_pkl.event_data.empty else [],
        "errors": errors,
    }

    print(json.dumps(report, indent=2, default=str))

    report_path = os.path.join(PROJECT_ROOT, "tools", "ingest_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n📄 Report written to {report_path}")


if __name__ == "__main__":
    main()
