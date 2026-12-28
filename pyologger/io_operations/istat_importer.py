import os

import numpy as np
import pandas as pd

from pyologger.io_operations.base_importer import BaseImporter
from pyologger.utils.time_manager import process_datetime


class ISTATImporter(BaseImporter):
    """Abbott i-STAT blood-analyzer importer.

    The raw export is long-format: one row per (DateTime, Analyte) with a
    'Result' value, from runs on two cartridge types (CG4+, CG8+) seconds
    apart. pH/pCO2/pO2 are measured on both cartridges, so the same analyte
    appears twice per draw a few seconds apart; these are merged onto one
    timestamp per draw rather than kept as separate samples (documented in
    _merge_duplicate_analytes_by_draw below).

    Timestamps are sparse (2-4 draws per deployment, minutes apart) with no
    fixed sample rate, unlike every other importer in this codebase. fs
    estimation (calculate_sampling_frequency) already returns NaN for this
    case rather than crashing, so no special-casing is needed downstream.

    CartridgeType/CartridgeLot/OperatorID/Status are per-draw text metadata,
    not numeric channels, so group_data_by_signals (which requires every
    column in a signal to be numeric) can't store them; they go to
    data_reader.event_data instead, following GPXImporter's convention.
    """

    CSV_RE_SUFFIX = "_istat_export.csv"

    def process_files(self, files, enforce_frequency=True):
        csv_files = [f for f in files if f.lower().endswith(self.CSV_RE_SUFFIX.lower())]
        if not csv_files:
            print(f"⚠ No i-STAT export CSV found for {self.logger_id}.")
            return None, None, None, None, None

        frames = []
        for fname in sorted(csv_files):
            path = os.path.join(self.data_reader.data_folder, fname)
            frames.append(pd.read_csv(path))
        raw_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        raw_df["DateTime"] = pd.to_datetime(raw_df["DateTime"], errors="raise")

        self._append_run_metadata_events(raw_df)

        merged = self._merge_duplicate_analytes_by_draw(raw_df)

        wide = merged.pivot_table(
            index="DateTime", columns="Analyte", values="Result", aggfunc="first"
        ).reset_index().rename(columns={"DateTime": "datetime"})
        wide.columns.name = None

        original_cols = [c for c in wide.columns if c != "datetime"]
        new_cols, channel_metadata = self.rename_channels(original_cols)
        wide.rename(columns=new_cols, inplace=True)
        print(f"✅ Renamed columns for {self.logger_id}: {new_cols}")

        final_df, datetime_metadata = process_datetime(
            wide,
            time_zone=self.data_reader.deployment_info.get("Time Zone"),
            channel_metadata=channel_metadata,
        )
        self.data_reader.logger_info[self.logger_id]["datetime_created_from"] = datetime_metadata.get(
            "datetime_created_from"
        )
        self.data_reader.logger_info[self.logger_id]["fs"] = [datetime_metadata.get("fs")]

        signal_groups, signal_info = self.group_data_by_signals(final_df, self.logger_id, channel_metadata)
        return final_df, channel_metadata, datetime_metadata, signal_groups, signal_info

    @staticmethod
    def _merge_duplicate_analytes_by_draw(raw_df: pd.DataFrame) -> pd.DataFrame:
        """Collapse CG4+/CG8+ duplicate pH/pCO2/pO2 readings onto one timestamp per draw.

        The two cartridges in one draw are run seconds apart, so pH/pCO2/pO2
        appear at two distinct DateTime values a few seconds apart instead of
        one. Round DateTime to the nearest minute to group same-draw rows,
        then take the first reading per (draw, Analyte) -- arbitrary but
        documented, since the two cartridge readings for the same analyte are
        expected to be clinically equivalent, not independent samples.
        """
        draw_key = raw_df["DateTime"].dt.round("min")
        deduped = (
            raw_df.assign(_draw=draw_key)
            .sort_values("DateTime")
            .drop_duplicates(subset=["_draw", "Analyte"], keep="first")
            .drop(columns="_draw")
        )
        n_dropped = len(raw_df) - len(deduped)
        if n_dropped:
            print(f"🔀 Merged {n_dropped} duplicate-cartridge analyte reading(s) onto their draw timestamp.")
        # Re-key the kept rows onto the rounded per-draw timestamp so pivoting
        # produces one row per draw rather than one row per original DateTime.
        deduped = deduped.assign(DateTime=deduped["DateTime"].dt.round("min"))
        return deduped

    def _append_run_metadata_events(self, raw_df: pd.DataFrame) -> None:
        """Append per-run CartridgeType/CartridgeLot/OperatorID/Status as point events."""
        tz_name = self.data_reader.deployment_info.get("Time Zone") or "UTC"
        import pytz
        try:
            tz = pytz.timezone(tz_name)
        except Exception:
            tz = pytz.UTC

        run_cols = ["DateTime", "CartridgeType", "CartridgeLot", "OperatorID", "Status"]
        runs = raw_df[run_cols].drop_duplicates(subset=["DateTime", "CartridgeType", "CartridgeLot"])
        times = runs["DateTime"].dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC") \
            if runs["DateTime"].dt.tz is None else runs["DateTime"].dt.tz_convert("UTC")

        rows = []
        for ts, cartridge_type, lot, operator, status in zip(
            times, runs["CartridgeType"], runs["CartridgeLot"], runs["OperatorID"], runs["Status"]
        ):
            if pd.isna(ts):
                continue
            rows.append({
                "datetime": ts,
                "key": "istat_run",
                "value": str(cartridge_type),
                "note": f"lot={lot}, operator={operator}, status={status}",
                "type": "point",
                "duration": 0.0,
            })
        if not rows:
            return

        new_events = pd.DataFrame(rows)
        existing = self.data_reader.event_data
        self.data_reader.event_data = (
            pd.concat([existing, new_events], ignore_index=True)
            if isinstance(existing, pd.DataFrame) and not existing.empty
            else new_events
        )
        print(f"📍 Added {len(new_events)} i-STAT run metadata event(s) from {self.logger_id} to event_data.")
