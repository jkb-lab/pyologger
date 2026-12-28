import pandas as pd

EXCEL_EPOCH = pd.Timestamp("1899-12-30", tz="UTC")


def excel_serial_to_datetime_utc(series: pd.Series) -> pd.Series:
    """Convert an Excel-serial-date Series (days since 1899-12-30) to tz-aware UTC datetimes."""
    numeric = pd.to_numeric(series, errors="coerce")
    return EXCEL_EPOCH + pd.to_timedelta(numeric, unit="D")
