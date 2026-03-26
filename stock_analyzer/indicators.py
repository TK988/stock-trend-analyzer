"""Compute common technical indicators on an OHLCV DataFrame."""

from __future__ import annotations

import pandas as pd
import numpy as np


class TechnicalIndicators:
    """Add technical analysis columns to an OHLCV DataFrame.

    All methods return ``self`` so they can be chained:

        ti = TechnicalIndicators(df).sma().ema().rsi().macd().bollinger()
        result = ti.df
    """

    def __init__(self, df: pd.DataFrame):
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")
        self.df = df.copy()

    # ------------------------------------------------------------------
    # Moving averages
    # ------------------------------------------------------------------

    def sma(self, windows: list[int] | None = None) -> "TechnicalIndicators":
        """Simple Moving Averages.  Default windows: [20, 50, 200]."""
        if windows is None:
            windows = [20, 50, 200]
        for w in windows:
            self.df[f"SMA_{w}"] = self.df["Close"].rolling(window=w).mean()
        return self

    def ema(self, windows: list[int] | None = None) -> "TechnicalIndicators":
        """Exponential Moving Averages.  Default windows: [12, 26]."""
        if windows is None:
            windows = [12, 26]
        for w in windows:
            self.df[f"EMA_{w}"] = self.df["Close"].ewm(span=w, adjust=False).mean()
        return self

    # ------------------------------------------------------------------
    # Momentum
    # ------------------------------------------------------------------

    def rsi(self, period: int = 14) -> "TechnicalIndicators":
        """Relative Strength Index (Wilder smoothing)."""
        delta = self.df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        self.df[f"RSI_{period}"] = 100 - (100 / (1 + rs))
        return self

    def macd(
        self,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> "TechnicalIndicators":
        """MACD line, signal line, and histogram."""
        ema_fast = self.df["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = self.df["Close"].ewm(span=slow, adjust=False).mean()
        self.df["MACD"] = ema_fast - ema_slow
        self.df["MACD_Signal"] = self.df["MACD"].ewm(span=signal, adjust=False).mean()
        self.df["MACD_Hist"] = self.df["MACD"] - self.df["MACD_Signal"]
        return self

    # ------------------------------------------------------------------
    # Volatility
    # ------------------------------------------------------------------

    def bollinger(self, window: int = 20, num_std: float = 2.0) -> "TechnicalIndicators":
        """Bollinger Bands (upper, middle/SMA, lower)."""
        mid = self.df["Close"].rolling(window=window).mean()
        std = self.df["Close"].rolling(window=window).std()
        self.df[f"BB_Upper_{window}"] = mid + num_std * std
        self.df[f"BB_Mid_{window}"] = mid
        self.df[f"BB_Lower_{window}"] = mid - num_std * std
        return self

    def atr(self, period: int = 14) -> "TechnicalIndicators":
        """Average True Range."""
        high_low = self.df["High"] - self.df["Low"]
        high_close = (self.df["High"] - self.df["Close"].shift()).abs()
        low_close = (self.df["Low"] - self.df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        self.df[f"ATR_{period}"] = true_range.ewm(alpha=1 / period, adjust=False).mean()
        return self

    # ------------------------------------------------------------------
    # Volume
    # ------------------------------------------------------------------

    def obv(self) -> "TechnicalIndicators":
        """On-Balance Volume."""
        direction = np.sign(self.df["Close"].diff()).fillna(0)
        self.df["OBV"] = (direction * self.df["Volume"]).cumsum()
        return self
