"""Magnetometer axis remap (parameter_log settings.mag_axis_map) and its validation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pyologger.io_operations.base_importer import BaseImporter

MPU9250_MAP = {"x": "+y", "y": "+x", "z": "-z"}


class _Importer(BaseImporter):
    """Bare subclass with a stub param_manager returning the given settings."""

    def __init__(self, settings: dict | None = None):
        settings = settings or {}
        pm = SimpleNamespace(get_from_config=lambda keys, section: {k: settings.get(k) for k in keys})
        self.data_reader = SimpleNamespace(param_manager=pm)


def _frame() -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame({"datetime": [0, 1], "mx": [1.0, 4.0], "my": [2.0, 5.0], "mz": [3.0, 6.0],
                       "ax": [9.0, 9.0]})
    meta = {c: {"parent_signal": "magnetometer"} for c in ("mx", "my", "mz")}
    meta["ax"] = {"parent_signal": "accelerometer"}
    return df, meta


def test_unset_means_no_remap() -> None:
    assert _Importer().mag_axis_map_setting() is None


def test_remap_rewrites_only_magnetometer_columns() -> None:
    imp = _Importer({"mag_axis_map": MPU9250_MAP})
    df, meta = _frame()
    out = imp.remap_magnetometer_axes(df, meta, imp.mag_axis_map_setting())
    np.testing.assert_allclose(out[["mx", "my", "mz"]], [[2, 1, -3], [5, 4, -6]])
    np.testing.assert_allclose(out.ax, df.ax)
    assert meta["mx"]["axis_remap"] == MPU9250_MAP and "axis_remap" not in meta["ax"]


@pytest.mark.parametrize("bad, match", [
    ({"x": "+y", "y": "+y", "z": "-z"}, "each axis once"),
    ({"x": "+y", "y": "-x", "z": "-z"}, "mirror"),
    ({"x": "y", "y": "+x", "z": "-z"}, "each axis once"),
    ({"x": "+y", "y": "+x"}, "map x, y, z"),
])
def test_invalid_maps_are_rejected(bad: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _Importer({"mag_axis_map": bad}).mag_axis_map_setting()
