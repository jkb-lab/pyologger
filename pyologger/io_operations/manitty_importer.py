from pyologger.io_operations.base_importer import BaseImporter
from edfio import read_edf
import pandas as pd
import numpy as np
from math import floor
import os
import re
from pyologger.utils.time_manager import process_datetime
from pyologger.utils.event_manager import create_state_event
from pyologger.io_operations.manitty_page_qc import (
    interpolate_short_gaps, run_page_qc, stream_of, validate_config,
)

class ManittyImporter(BaseImporter):
    """Manitty processing for EDF files, tabular exports, or both."""

    TABULAR_EXTS = (".csv", ".parquet", ".parq", ".pq")

    def process_files(self, files, enforce_frequency=True):
        edf_file = next((f for f in files if f.endswith('.edf')), None)
        tabular_files = [f for f in files if f.lower().endswith(self.TABULAR_EXTS)]

        if not edf_file and not tabular_files:
            print("❌ No EDF or CSV/Parquet file found for Manitty logger.")
            return {}, {}, {}, {}, {}

        if not edf_file:
            print(f"ℹ️ No EDF for {self.logger_id}; importing {len(tabular_files)} tabular file(s).")
            return self._process_tabular_files(tabular_files, enforce_frequency)

        edf_result = self._process_edf_file(edf_file, enforce_frequency)

        if tabular_files:
            print(
                f"ℹ️ {self.logger_id} also has {len(tabular_files)} tabular file(s); "
                f"importing alongside the EDF."
            )
            self._process_tabular_files(tabular_files, enforce_frequency)

        return edf_result

    def _process_tabular_files(self, tabular_files, enforce_frequency=True):
        """Delegate CSV/Parquet handling to the generic tabular importer."""
        from pyologger.io_operations.csv_importer import CSVImporter

        importer = CSVImporter(self.data_reader, self.logger_id)
        try:
            return importer.process_files(tabular_files, enforce_frequency)
        except Exception as exc:
            print(f"⚠️ Failed to import tabular files for {self.logger_id}: {type(exc).__name__}: {exc}")
            return {}, {}, {}, {}, {}

    def _process_edf_file(self, edf_file, enforce_frequency=True):
        edf_path = os.path.join(self.data_reader.data_folder, edf_file)
        print(f"📥 Reading EDF: {edf_path}")
        edf = read_edf(edf_path)

        # Bit-flip page QC on the raw digital values (opt-in per deployment, see manitty_page_qc).
        qc_cfg = self.page_qc_setting()
        qc_report = None
        if qc_cfg is not None:
            self._prefetch_edf_signals(edf.signals)
            corrected, qc_report = run_page_qc({s.label: s.digital for s in edf.signals}, qc_cfg)
            for s in edf.signals:
                s._digital = corrected[s.label]

        if not isinstance(getattr(self, "montage", None), dict) or not self.montage:
            raise ValueError(
                f"No valid montage mapping loaded for logger '{self.logger_id}' "
                f"({self.logger_manufacturer}, requested montage '{self.montage_id}')."
            )

        normalized_montage = {
            self.normalize_channel_key(key): value
            for key, value in self.montage.items()
        }

        # Filter, map and retain
        retained_signals = []
        channel_metadata_all = {}

        for signal in edf.signals:
            cleaned = self.normalize_channel_key(signal.label)
            if cleaned in normalized_montage:
                mapping = normalized_montage[cleaned]
                parent_signal = mapping['parent_signal'].lower()
                if parent_signal in ['exg', 'logger_status']:
                    continue
                standardized_id = mapping['standardized_channel_id']
                original_label = signal.label
                signal.label = standardized_id
                retained_signals.append(signal)
                channel_metadata_all[standardized_id] = {
                    'original_name': original_label,
                    'unit': mapping.get('original_unit', 'unknown'),
                    'signal': parent_signal,
                    'parent_signal': parent_signal,
                }
            else:
                print(f"ℹ️ Skipping unmapped Manitty EDF channel '{signal.label}' (normalized '{cleaned}').")

        if not retained_signals:
            print("❌ No valid signals retained after montage mapping.")
            return {}, {}, {}, {}, {}

        # Reorder signals by label group
        order_prefixes = ['ecg', 'eog', 'emg', 'eeg', 'a', 'm', 'g']
        def sort_key(label):
            for i, p in enumerate(order_prefixes):
                if label.startswith(p):
                    return i
            return len(order_prefixes)

        retained_signals = sorted(retained_signals, key=lambda s: sort_key(s.label))

        # === Build and return outputs ===
        time_zone = self.data_reader.deployment_info.get("Time Zone")

        # Grouping by frequency is shared with the other EDF importers; see
        # BaseImporter.group_edf_signals_by_frequency for the memory-conscious build.
        grouped_dfs = self.group_edf_signals_by_frequency(
            retained_signals,
            startdate=edf.startdate,
            starttime=edf.starttime,
            time_zone=time_zone,
            skip_full=False,
            channel_metadata=channel_metadata_all
        )

        final_dfs = {}
        channel_metadata = {}
        datetime_metadata = {}
        signal_groups = {}
        signal_info = {}
        normalize_acc = self.acc_rest_normalization_enabled()
        mag_axis_map = self.mag_axis_map_setting()

        for freq, df in grouped_dfs.items():
            print(f"\n📦 Processing frequency group: {freq} Hz")

            df, dt_meta = process_datetime(df, time_zone)
            if qc_report is not None:
                df = self._apply_page_qc(df, float(freq), qc_report, qc_cfg, channel_metadata_all)

            # Per-frequency metadata
            cols_in_df = set(df.columns) - {'datetime'}
            metadata_for_df = {col: channel_metadata_all[col] for col in cols_in_df if col in channel_metadata_all}
            channel_metadata[freq] = metadata_for_df

            if normalize_acc and any(m['parent_signal'] == 'accelerometer' for m in metadata_for_df.values()):
                df, rest_result = self.normalize_acceleration_at_rest(df, metadata_for_df, float(freq))
                self.data_reader.param_manager.add_to_config(
                    entries=rest_result, section="acc_rest_normalization_result"
                )

            if mag_axis_map is not None and any(
                m['parent_signal'] == 'magnetometer' for m in metadata_for_df.values()
            ):
                df = self.remap_magnetometer_axes(df, metadata_for_df, mag_axis_map)

            final_dfs[freq] = df
            datetime_metadata[freq] = dt_meta

            g, i = self.group_data_by_signals(df, self.logger_id, metadata_for_df)

            # Only store signals not already processed
            signal_groups[freq] = {k: v for k, v in g.items() if k not in self.data_reader.signal_data}
            signal_info[freq] = {k: v for k, v in i.items() if k not in self.data_reader.signal_info}

            self.data_reader.logger_info[self.logger_id]['datetime_created_from'] = dt_meta.get('datetime_created_from', None)
            self.data_reader.logger_info[self.logger_id]['fs'] = list(final_dfs.keys())

        if qc_report is not None:
            self._record_page_qc(final_dfs, qc_report, channel_metadata_all)

        return final_dfs, channel_metadata, datetime_metadata, signal_groups, signal_info

    # ── bit-flip page QC ──────────────────────────────────────────────────────

    def page_qc_setting(self) -> dict | None:
        """parameter_log settings.manitty_raw_page_qc (thresholds for manitty_page_qc), or None when not set.
        Disabled explicitly with {"enabled": false}."""
        param_manager = getattr(self.data_reader, "param_manager", None)
        if param_manager is None:
            return None
        cfg = param_manager.get_from_config(["manitty_raw_page_qc"], section="settings").get("manitty_raw_page_qc")
        if cfg is None or not cfg["enabled"]:
            return None
        validate_config(cfg)
        return cfg

    def _apply_page_qc(self, df, freq, qc_report, qc_cfg, channel_metadata_all):
        """NaN every row on a corrupted page of its stream; interpolate short gaps where configured."""
        interp = qc_cfg["interpolate_max_s"]
        for col in [c for c in df.columns if c in channel_metadata_all]:   # signal columns, not time helpers
            stream = stream_of(channel_metadata_all[col]["original_name"])
            qc = qc_report[stream]
            if len(df) != qc.n_rows:
                raise ValueError(
                    f"{self.logger_id}: {col} has {len(df)} rows at {freq:g} Hz but its {stream} stream has "
                    f"{qc.n_rows}; page QC needs undecimated EDF rows (unset edf_target_frequencies)."
                )
            values = df[col].to_numpy(dtype=np.float64, copy=True)
            values[qc.bad_rows] = np.nan
            original = channel_metadata_all[col]["original_name"]
            if original in qc.unresolved:
                values[qc.unresolved[original]] = np.nan
            parent = channel_metadata_all[col]["parent_signal"]
            if parent in interp:
                values = interpolate_short_gaps(values, int(round(float(interp[parent]) * freq)))
            df[col] = values.astype(df[col].dtype if df[col].dtype.kind == "f" else np.float32)
        return df

    def _record_page_qc(self, final_dfs, qc_report, channel_metadata_all):
        """QC_raw_corrupt_<stream> state events and a summary in parameter_log."""
        summary = {}
        for stream, qc in qc_report.items():
            summary[stream] = dict(pages=qc.pages, bad_pages=qc.bad_pages, rows=qc.n_rows,
                                   rows_masked=int(qc.bad_rows.sum()), bitfixed=qc.bitfixed,
                                   samples_blanked={k: int(len(v)) for k, v in qc.unresolved.items()})
            hit = next(((f, d) for f, d in final_dfs.items()
                        if any(stream_of(channel_metadata_all[c]["original_name"]) == stream
                               for c in d.columns if c in channel_metadata_all)), None)
            runs = qc.runs()
            print(f"🧹 {self.logger_id} {stream}: {qc.bad_pages}/{qc.pages} pages corrupted, "
                  f"{summary[stream]['rows_masked']} rows blanked in {len(runs)} spans; bit-fixed {qc.bitfixed}")
            if hit is None or not runs:
                continue
            fs, df = float(hit[0]), hit[1]
            state = pd.DataFrame({
                "datetime": df["datetime"].iloc[[a for a, _ in runs]].reset_index(drop=True),
                "duration": [(b - a) / fs for a, b in runs],
            })
            self.data_reader.event_data = create_state_event(
                state, key=f"QC_raw_corrupt_{stream}", start_time_column="datetime", duration_column="duration",
                description=f"{self.logger_id} {stream} raw page corrupted (bit flips); data blanked",
                existing_events=self.data_reader.event_data,
            )
        self.data_reader.param_manager.add_to_config(
            entries={"logger_id": self.logger_id, "streams": summary}, section="manitty_raw_page_qc_result"
        )
