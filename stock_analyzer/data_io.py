"""data_io.py — load price data from CSV, TXT, or XLSX files.

Expected input columns (flexible detection):
    Date   : any column whose name contains "date" or "time" (case-insensitive)
    Price  : any of Close, Price, Adj Close, Value, Last  (case-insensitive)
    Volume : optional

Returns a clean pd.DataFrame with columns:
    Date  (DatetimeIndex)
    Close (float64)
    Volume (float64, NaN if absent)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_file(path: str | Path) -> pd.DataFrame:
    """Load a price-series file and return a normalised DataFrame.

    Parameters
    ----------
    path:
        Absolute or relative path to a .csv, .txt, or .xlsx file.

    Returns
    -------
    pd.DataFrame
        Columns: ``Close`` (float64), optional ``Volume`` (float64).
        Index  : ``DatetimeIndex`` named ``Date``, sorted ascending.

    Raises
    ------
    ValueError
        If the file format is unsupported or required columns cannot be found.
    FileNotFoundError
        If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df = _read_delimited(path)
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel(path)
    else:
        raise ValueError(f"Unsupported file extension: '{suffix}'. Use .csv, .txt, or .xlsx")

    df = _normalise(df)
    return df


def get_supported_extensions() -> list[str]:
    return ["*.csv", "*.txt", "*.xlsx", "*.xls"]


# ---------------------------------------------------------------------------
# Internal readers
# ---------------------------------------------------------------------------

def _read_delimited(path: Path) -> pd.DataFrame:
    """Try common delimiters (comma, semicolon, tab, space)."""
    for sep in (",", ";", "\t", r"\s+"):
        try:
            df = pd.read_csv(path, sep=sep, engine="python", thousands=",")
            if len(df.columns) >= 2:
                return df
        except Exception:
            continue
    raise ValueError(f"Could not parse '{path}' as a delimited text file.")


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, thousands=",")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_DATE_ALIASES   = {"date", "time", "timestamp", "day", "period"}
_PRICE_ALIASES  = {"close", "price", "adj close", "adjusted close",
                   "value", "last", "closing price", "nav"}
_VOLUME_ALIASES = {"volume", "vol", "shares"}


def _find_column(columns: list[str], aliases: set[str]) -> str | None:
    """Return the first column name whose lower-cased value is in *aliases*."""
    lower_map = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    # Partial-match fallback
    for alias in aliases:
        for lc, orig in lower_map.items():
            if alias in lc:
                return orig
    return None


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)

    # --- Date column ---
    date_col = _find_column(cols, _DATE_ALIASES)
    if date_col is None:
        # Try using the index if it looks like dates
        try:
            df.index = pd.to_datetime(df.index)
            date_col = "__index__"
        except Exception:
            raise ValueError(
                "Cannot find a date/time column. "
                f"Columns found: {cols}"
            )

    if date_col != "__index__":
        df[date_col] = pd.to_datetime(df[date_col], utc=True)
        df = df.set_index(date_col)

    # Normalise to timezone-naive UTC (handles both tz-aware and tz-naive inputs)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx
    df.index.name = "Date"

    # --- Price column ---
    price_col = _find_column(list(df.columns), _PRICE_ALIASES)
    if price_col is None:
        # Last-resort: pick the first numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError(
                "Cannot find a price column. "
                f"Columns found: {list(df.columns)}"
            )
        price_col = numeric_cols[0]

    # --- Volume column (optional) ---
    vol_col = _find_column(list(df.columns), _VOLUME_ALIASES)

    out = pd.DataFrame(index=df.index)
    out["Close"] = pd.to_numeric(
        df[price_col].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    out["Volume"] = (
        pd.to_numeric(
            df[vol_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )
        if vol_col
        else np.nan
    )

    out.sort_index(inplace=True)
    out.dropna(subset=["Close"], inplace=True)
    return out
