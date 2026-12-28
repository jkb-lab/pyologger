import pandas as pd

from pyologger.io_operations.csv_importer import CSVImporter
from pyologger.utils.excel_time import excel_serial_to_datetime_utc


class WCDailyDiaryImporter(CSVImporter):
    """Wildlife Computers Daily Diary 2 / Mk10 raw '.csv' importer.

    Raw exports have `;`-prefixed metadata lines before the real header, an
    Excel-serial UTC 'Date' column, and a trailing Dry/Wet status column with
    no header name of its own (so the header row has one fewer field than the
    data rows). Some rows are also truncated/malformed and must be skipped
    rather than failing the whole read.
    """

    def _read_file(self, path: str) -> pd.DataFrame:
        if not path.lower().endswith(".csv"):
            return super()._read_file(path)

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        header_idx = next(
            i for i, line in enumerate(lines)
            if line.strip() and not line.lstrip().startswith(";")
        )
        header_fields = [c.strip() for c in lines[header_idx].strip().split(",")]
        col_names = header_fields + ["DryWetStatus"]
        n_expected = len(col_names)

        data_lines = lines[header_idx + 1:]
        rows = []
        n_skipped = 0
        for line in data_lines:
            if not line.strip():
                continue
            fields = line.rstrip("\n").split(",")
            if len(fields) != n_expected:
                n_skipped += 1
                continue
            rows.append(fields)

        if n_skipped:
            print(
                f"⚠️ {self.logger_id}: skipped {n_skipped} malformed row(s) in "
                f"{path} (expected {n_expected} fields)."
            )

        df = pd.DataFrame(rows, columns=col_names)
        df["Date"] = excel_serial_to_datetime_utc(df["Date"])
        for col in col_names:
            if col not in ("Date", "DryWetStatus"):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def apply_post_rename_transforms(self, df: pd.DataFrame, channel_metadata: dict) -> pd.DataFrame:
        dry_wet_cols = self._get_signal_columns(channel_metadata, "wet_dry", df.columns)
        for col in dry_wet_cols:
            df[col] = df[col].astype(str).str.strip().str.lower().map({"dry": 1, "wet": 0})
        return super().apply_post_rename_transforms(df, channel_metadata)
