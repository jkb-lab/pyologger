"""Recompute step-03 ``prh`` with the tagtools frame (pyologger/calibrate_data/tag2animal.py) for an already processed
deployment, without rerunning steps 03-05.

corrected_acc / corrected_mag are already levelled by step 03 (calm-horizontal abar0 and any upright yaw), so levelling
them again with abar0 = [0, 0, 1] is the identity; only pitch / roll / heading change. corrected_* and every later
signal are untouched.

Writes:
  * data.pkl: signal_data['prh'] + signal_info['prh'] (written to a temporary file in outputs/, then swapped in)
  * every outputs/<deployment>_stepNN.nc / _output.nc holding signal_data_prh: values + transformation log, in place
  * parameter_log.json: 03_tagtoanimal_settings.animal_frame

    ../venv/bin/python scripts/recompute_prh.py --dataset <dataset_id> --deployment <deployment_id>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from pyologger.calibrate_data.tag2animal import dive_depth_rate, levelling_rotation, orientation_and_heading_correction  # noqa: E402
from pyologger.utils.folder_manager import load_combined_config  # noqa: E402
from pyologger.utils.param_manager import ParamManager  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--deployment", required=True)
    p.add_argument("--config", default="config.yaml")
    a = p.parse_args()
    cfg, _, _ = load_combined_config(config_path=a.config)
    data_root = Path(cfg["paths"]["local_private_data"])
    entries = json.loads((data_root / a.dataset / "parameter_log.json").read_text())
    entry = [e for e in entries if e["deployment_id"] == a.deployment]
    if len(entry) != 1:
        raise ValueError(f"parameter_log has {len(entry)} entries for {a.deployment}")
    folder = Path(entry[0]["deployment_folder_path"])
    pkl_path = folder / "outputs" / "data.pkl"
    loaded_stat = pkl_path.stat()
    free = shutil.disk_usage(pkl_path.parent).free
    if free < loaded_stat.st_size * 1.1:
        raise OSError(f"{free / 1e9:.1f} GB free, need ~{loaded_stat.st_size * 1.1 / 1e9:.1f} GB to write data.pkl "
                      "beside the current one")
    with open(pkl_path, "rb") as fh:
        data_pkl = pickle.load(fh)

    acc = data_pkl.signal_data["corrected_acc"]
    mag = data_pkl.signal_data["corrected_mag"]
    if not acc["datetime"].equals(mag["datetime"]):
        raise ValueError("corrected_acc and corrected_mag must share timestamps")
    old_prh = data_pkl.signal_data["prh"]
    if not old_prh["datetime"].equals(acc["datetime"]):
        raise ValueError("existing prh is not on the corrected_acc timestamps; rerun step 03 instead")

    # An upright reference posture already yawed corrected_* so that nose-up acceleration lies on -x; passing
    # exactly (-1, 0, 0) keeps that yaw (identity) and tells the frame resolver which end is forward.
    settings03 = entry[0]["03_tagtoanimal_settings"]
    upright = settings03.get("upright_reference_posture")
    upright_levelled = None
    if upright is not None:
        W = levelling_rotation(np.array([float(v) for v in settings03["abar0"].split(",")]),
                               np.asarray(upright["measured_tag_acc_mean"], dtype=float))
        v = np.asarray(upright["measured_tag_acc_mean"], dtype=float) @ W
        if not (v[0] < 0 and abs(v[1]) < 0.05 * abs(v[0])):
            raise ValueError(f"corrected_* do not carry the logged upright yaw (levelled upright acc {v}); rerun step 03")
        upright_levelled = np.array([-1.0, 0.0, 0.0])

    info = data_pkl.deployment_info
    pitch, roll, heading, acc_out, mag_out, frame = orientation_and_heading_correction(
        np.array([0.0, 0.0, 1.0]), acc[["ax", "ay", "az"]].to_numpy(dtype=float),
        mag[["mx", "my", "mz"]].to_numpy(dtype=float), info["Deployment Latitude"], info["Deployment Longitude"],
        dive_depth_rate(data_pkl, acc["datetime"]), upright_reference_acc=upright_levelled)
    if not np.array_equal(acc_out, acc[["ax", "ay", "az"]].to_numpy(dtype=float), equal_nan=True):
        raise AssertionError("levelling with [0, 0, 1] changed corrected_acc; it must be the identity")
    print(f"[recompute_prh] frame: {frame}")

    log_line = (f"recompute_prh: tagtools FRU frame (a2pr pitch/roll, body_axes heading + declination) from step-03 "
                f"corrected_acc/mag: acc_to_fru {frame['acc_to_fru']}, mag_to_fru {frame['mag_to_fru']}, "
                f"{frame['acc_convention']}, forward from {frame['forward_source']}.")
    data_pkl.signal_data["prh"] = pd.DataFrame({"datetime": acc["datetime"], "pitch": pitch, "roll": roll,
                                                "heading": heading})
    prh_info = data_pkl.signal_info["prh"]
    prh_info["transformation_log"] = list(prh_info["transformation_log"]) + [log_line]
    prh_info["convention"] = frame["convention"]

    # check every NetCDF copy of prh BEFORE writing anything, so a mismatch cannot leave files inconsistent
    values = np.column_stack([pitch, roll, heading])
    acc_ns = pd.to_datetime(acc["datetime"]).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    nc_targets = []
    nc_paths = glob.glob(str(folder / "outputs" / "*_step*.nc")) + glob.glob(str(folder / "outputs" / "*_output.nc"))
    for nc_path in sorted(nc_paths):
        with netCDF4.Dataset(nc_path, "r") as ds:
            if "signal_data_prh" not in ds.variables:
                continue
            channels = [str(c) for c in ds["prh_variables"][:]]
            if channels != ["pitch", "roll", "heading"] or ds["signal_data_prh"].shape != values.shape:
                raise ValueError(f"{nc_path}: prh layout {channels} {ds['signal_data_prh'].shape} differs from "
                                 f"data.pkl {values.shape}; nothing was written")
        with xr.open_dataset(nc_path) as xds:
            t = xds["prh_samples"].values
            if not (t[0] == acc_ns[0] and t[-1] == acc_ns[-1]):
                raise ValueError(f"{nc_path}: prh times {t[0]}..{t[-1]} differ from data.pkl {acc_ns[0]}..{acc_ns[-1]}; "
                                 "nothing was written")
        nc_targets.append(nc_path)

    tmp = pkl_path.with_name("data.pkl.recompute_prh.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(data_pkl, fh)
    now = pkl_path.stat()
    if (now.st_mtime_ns, now.st_size) != (loaded_stat.st_mtime_ns, loaded_stat.st_size):
        tmp.unlink()
        raise RuntimeError(f"{pkl_path} changed while prh was recomputed (another process wrote it); nothing "
                           "was replaced. Rerun once that process has finished.")
    os.replace(tmp, pkl_path)
    print(f"[recompute_prh] wrote {pkl_path}")

    for nc_path in nc_targets:
        with netCDF4.Dataset(nc_path, "r+") as ds:
            ds["signal_data_prh"][:] = values
            n = len([k for k in ds.ncattrs() if k.startswith("signal_info_prh_transformation_log_")])
            ds.setncattr(f"signal_info_prh_transformation_log_{n}", log_line)
            ds.setncattr("signal_info_prh_convention", frame["convention"])
        print(f"[recompute_prh] updated {nc_path}")

    ParamManager(str(folder), a.deployment).add_to_config(entries={"animal_frame": frame},
                                                          section="03_tagtoanimal_settings")
    print("[recompute_prh] parameter_log 03_tagtoanimal_settings.animal_frame updated")


if __name__ == "__main__":
    main()
