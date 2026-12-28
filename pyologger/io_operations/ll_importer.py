import os
import re

import numpy as np
import pandas as pd

from pyologger.io_operations.base_importer import BaseImporter
from pyologger.utils.time_manager import process_datetime


class LLImporter(BaseImporter):
    """Little Leonardo velocity-meter importer for per-channel '.TXT' exports.

    Each recording ships one '.TXT' file per channel (e.g. '*-Propeller.TXT',
    '*-Depth.TXT'), with a 10-line header ("Channel:", "Units:", "Start date:",
    "Start time:", "Interval(Sec):", ...) followed by one raw value per line.
    Channels are at different native sample rates (e.g. ~32 Hz acceleration vs
    1 Hz depth/propeller/temperature), so files are merged onto a shared
    datetime axis rather than concatenated row-wise.
    """

    TXT_CHANNEL_RE = re.compile(
        r"-(Acceleration-X|Acceleration-Y|Depth|Propeller|Temperature)\.TXT$",
        re.IGNORECASE,
    )

    def process_files(self, files, enforce_frequency=True):
        txt_files = [f for f in files if self.TXT_CHANNEL_RE.search(f)]
        if not txt_files:
            print(f"⚠ No Little Leonardo channel TXT files found for {self.logger_id}.")
            return None, None, None, None, None

        channel_frames = {}
        header_info = {}
        for fname in sorted(txt_files):
            path = os.path.join(self.data_reader.data_folder, fname)
            channel_label, header, values = self._parse_ll_txt(path)
            start_dt = header["start_dt"]
            interval_s = header["interval_s"]
            channel_frames[channel_label] = pd.DataFrame({
                "datetime": start_dt + pd.to_timedelta(np.arange(len(values)) * interval_s, unit="s"),
                channel_label: values,
            })
            header_info[channel_label] = header
            print(
                f"{self.logger_manufacturer} file for {self.logger_id}: {fname} - "
                f"parsed {len(values)} samples of '{channel_label}' "
                f"({1.0 / interval_s:.3f} Hz, start {start_dt})."
            )

        # Merge all channels onto a shared datetime axis. 1 Hz and ~32 Hz
        # timestamps essentially never match exactly, so a plain outer join on
        # 'datetime' would be almost entirely NaN; use the highest-rate channel
        # as the base axis and merge_asof the rest onto it.
        base_label = min(header_info, key=lambda label: header_info[label]["interval_s"])
        merged = channel_frames[base_label].sort_values("datetime").reset_index(drop=True)
        for label, frame in channel_frames.items():
            if label == base_label:
                continue
            interval_s = header_info[label]["interval_s"]
            merged = pd.merge_asof(
                merged,
                frame.sort_values("datetime").reset_index(drop=True),
                on="datetime",
                direction="nearest",
                tolerance=pd.Timedelta(seconds=interval_s / 2),
            )

        original_cols = [c for c in merged.columns if c != "datetime"]
        new_cols, channel_metadata = self.rename_channels(original_cols)
        if new_cols:
            merged.rename(columns=new_cols, inplace=True)
            print(f"✅ Renamed columns for {self.logger_id}: {new_cols}")
        else:
            print(f"ℹ️ No column renames applied for {self.logger_id}.")

        merged = self._convert_stroke_rate_count_per_5s_to_spm(merged, channel_metadata)

        # LL-04/05/06 share the same montage and therefore the same parent_signal
        # values (depth, propeller, accelerometer, ...). group_data_by_signals
        # resolves same-signal collisions across loggers with an incrementing
        # "<signal>2", "3", ... suffix, so every tag's data is preserved;
        # signal_info[<name>]['logger_id'] records which logger produced it.

        final_df, datetime_metadata = process_datetime(
            merged,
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
    def _parse_ll_txt(path):
        """Parse one Little Leonardo channel TXT file: 10-line header + 1 value/line."""
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            header_lines = [next(f) for _ in range(10)]
            values = pd.read_csv(f, header=None).iloc[:, 0].to_numpy(dtype=float)

        def _field(line):
            parts = [p.strip().strip('"') for p in line.split(",", 1)]
            return parts[1].strip().strip('"') if len(parts) > 1 else None

        fields = {}
        for line in header_lines:
            key = line.split(",", 1)[0].strip().strip('"')
            fields[key] = _field(line)

        channel_label = fields["Channel:"]
        unit = fields["Units:"]
        start_date = fields["Start date:"]
        start_time = fields["Start time:"]
        interval_s = float(fields["Interval(Sec):"])
        start_dt = pd.to_datetime(f"{start_date} {start_time}", format="%m/%d/%Y %I:%M:%S %p")

        header = {"start_dt": start_dt, "interval_s": interval_s, "unit": unit, "n": len(values)}
        return channel_label, header, values

    def _convert_stroke_rate_count_per_5s_to_spm(self, df: pd.DataFrame, channel_metadata: dict) -> pd.DataFrame:
        updated_df = df
        converted_cols = []
        for column_name, metadata in channel_metadata.items():
            if column_name not in updated_df.columns:
                continue
            if metadata.get("parent_signal") != "stroke_rate":
                continue
            raw_unit = str(metadata.get("unit", "")).strip().lower()
            standardized_unit = str(metadata.get("standardized_unit", "")).strip().lower()
            if self._is_count_per_5s_unit(raw_unit) or self._is_count_per_5s_unit(standardized_unit):
                if updated_df is df:
                    updated_df = updated_df.copy()
                updated_df[column_name] = pd.to_numeric(updated_df[column_name], errors="coerce") * 12.0
                metadata["unit"] = "spm"
                metadata["standardized_unit"] = "spm"
                channel_metadata[column_name] = metadata
                converted_cols.append(column_name)
        if converted_cols:
            print(
                "🔁 Converted LL stroke_rate from count/5s to spm for column(s): "
                f"{converted_cols}"
            )
        return updated_df

    @staticmethod
    def _is_count_per_5s_unit(unit: str) -> bool:
        normalized = str(unit or "").strip().lower().replace(" ", "")
        return normalized in {
            "count/5s",
            "counts/5s",
            "countper5s",
            "countsper5s",
            "1/5s",
            "per5s",
            "count5s",
            "counts5s",
        }
