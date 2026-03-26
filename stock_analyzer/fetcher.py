"""Fetch historical stock data using yfinance."""

from __future__ import annotations

import yfinance as yf
import pandas as pd


class StockFetcher:
    """Download and cache OHLCV data for one or more ticker symbols."""

    VALID_INTERVALS = {"1d", "1wk", "1mo"}
    VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}

    def __init__(self, ticker: str):
        if not ticker or not isinstance(ticker, str):
            raise ValueError("ticker must be a non-empty string")
        self.ticker = ticker.upper().strip()
        self._raw: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(
        self,
        period: str = "1y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Download data and return a clean OHLCV DataFrame.

        Parameters
        ----------
        period:
            Look-back window (e.g. ``"1y"``, ``"6mo"``).
        interval:
            Bar size — ``"1d"``, ``"1wk"``, or ``"1mo"``.

        Returns
        -------
        pd.DataFrame
            Columns: Open, High, Low, Close, Volume.
            Index: DatetimeIndex (UTC-normalized).
        """
        if period not in self.VALID_PERIODS:
            raise ValueError(f"period must be one of {self.VALID_PERIODS}")
        if interval not in self.VALID_INTERVALS:
            raise ValueError(f"interval must be one of {self.VALID_INTERVALS}")

        raw = yf.download(
            self.ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )

        if raw.empty:
            raise ValueError(
                f"No data returned for '{self.ticker}'. "
                "Check the ticker symbol and your internet connection."
            )

        self._raw = self._clean(raw)
        return self._raw.copy()

    @property
    def data(self) -> pd.DataFrame:
        """Return the most recently fetched DataFrame (read-only copy)."""
        if self._raw is None:
            raise RuntimeError("Call fetch() before accessing .data")
        return self._raw.copy()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names, drop NaNs, sort by date."""
        # yfinance may return MultiIndex columns when auto_adjust=True
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Keep only OHLCV
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[cols].copy()

        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df.sort_index(inplace=True)
        df.dropna(inplace=True)
        return df
