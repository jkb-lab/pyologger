import os
import xml.etree.ElementTree as ET

import pandas as pd
import pytz

from pyologger.io_operations.base_importer import BaseImporter
from pyologger.utils.time_manager import process_datetime

_GPX_NS = "{http://www.topografix.com/GPX/1/1}"
_GPXTPX_NS = "{http://www.garmin.com/xmlschemas/TrackPointExtension/v1}"


class GPXImporter(BaseImporter):
    """GPX importer for continuous tracks (trkpt) and/or named waypoints (wpt).

    Handles both element types in the same file so one importer covers a
    Garmin watch track (GD-01: trkpt, with optional heart rate/cadence
    extensions) and a handheld GPS's named waypoints (GP-01: wpt, with a
    name per point, no track). Goes through the standard rename_channels /
    process_datetime / group_data_by_signals pipeline (not KMLImporter's
    bespoke direct-store path), so multiple GPX-sourced loggers in one
    deployment land in separate "location", "location2", ... signals via
    the normal same-signal collision handling, rather than being merged.

    Waypoint names (e.g. buoy IDs) are one-off text labels, not a recurring
    numeric channel, so group_data_by_signals (which requires every column
    in a signal to be numeric) can't store them. They're appended to
    data_reader.event_data as point events instead, the same place Notes.xlsx
    imports and logger start/stop events live (see event_manager.py).
    """

    def process_files(self, files, enforce_frequency=True):
        gpx_files = [f for f in files if f.lower().endswith(".gpx")]
        if not gpx_files:
            print(f"⚠ No GPX files found for {self.logger_id}.")
            return None, None, None, None, None

        frames = []
        for fname in sorted(gpx_files):
            path = os.path.join(self.data_reader.data_folder, fname)
            frames.append(self._parse_gpx(path))
        raw_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        raw_df = raw_df.sort_values("time").reset_index(drop=True)

        if "wpt_name" in raw_df.columns:
            self._append_waypoint_name_events(raw_df)
            raw_df = raw_df.drop(columns=["wpt_name"])

        original_cols = raw_df.columns.tolist()
        new_cols, channel_metadata = self.rename_channels(original_cols)
        raw_df.rename(columns=new_cols, inplace=True)
        print(f"✅ Renamed columns for {self.logger_id}: {new_cols}")

        final_df, datetime_metadata = process_datetime(
            raw_df,
            time_zone=self.data_reader.deployment_info.get("Time Zone"),
            channel_metadata=channel_metadata,
        )
        self.data_reader.logger_info[self.logger_id]["datetime_created_from"] = datetime_metadata.get(
            "datetime_created_from"
        )
        self.data_reader.logger_info[self.logger_id]["fs"] = [datetime_metadata.get("fs")]

        signal_groups, signal_info = self.group_data_by_signals(final_df, self.logger_id, channel_metadata)
        return final_df, channel_metadata, datetime_metadata, signal_groups, signal_info

    def _append_waypoint_name_events(self, raw_df: pd.DataFrame) -> None:
        """Append each named waypoint as a point event in data_reader.event_data."""
        tz_name = self.data_reader.deployment_info.get("Time Zone") or "UTC"
        try:
            tz = pytz.timezone(tz_name)
        except Exception:
            tz = pytz.UTC

        times = pd.to_datetime(raw_df["time"], utc=True, errors="coerce").dt.tz_convert(tz)
        rows = []
        for ts, name, lat, lon in zip(times, raw_df["wpt_name"], raw_df["lat"], raw_df["lon"]):
            if pd.isna(ts) or name is None or str(name).strip() == "":
                continue
            rows.append({
                "datetime": ts,
                "key": "waypoint",
                "value": str(name).strip(),
                "note": f"lat={lat:.6f}, lon={lon:.6f}",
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
        print(f"📍 Added {len(new_events)} waypoint point event(s) from {self.logger_id} to event_data.")

    @staticmethod
    def _parse_gpx(path: str) -> pd.DataFrame:
        root = ET.parse(path).getroot()

        trkpts = root.findall(f".//{_GPX_NS}trkpt")
        if trkpts:
            rows = []
            for pt in trkpts:
                row = {
                    "time": pt.findtext(f"{_GPX_NS}time"),
                    "lat": float(pt.get("lat")),
                    "lon": float(pt.get("lon")),
                    "ele": pt.findtext(f"{_GPX_NS}ele"),
                }
                hr = pt.find(f".//{_GPXTPX_NS}hr")
                if hr is not None and hr.text is not None:
                    row["hr"] = float(hr.text)
                rows.append(row)
            df = pd.DataFrame(rows)
            if "ele" in df.columns:
                df["ele"] = pd.to_numeric(df["ele"], errors="coerce")
            return df

        wpts = root.findall(f".//{_GPX_NS}wpt")
        if wpts:
            rows = []
            for pt in wpts:
                rows.append({
                    "time": pt.findtext(f"{_GPX_NS}time"),
                    "lat": float(pt.get("lat")),
                    "lon": float(pt.get("lon")),
                    "ele": pt.findtext(f"{_GPX_NS}ele"),
                    "wpt_name": pt.findtext(f"{_GPX_NS}name"),
                })
            df = pd.DataFrame(rows)
            if "ele" in df.columns:
                df["ele"] = pd.to_numeric(df["ele"], errors="coerce")
            return df

        raise ValueError(f"No <trkpt> or <wpt> elements found in {path}")
