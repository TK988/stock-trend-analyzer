"""Analyze trend signals from a technically-enriched OHLCV DataFrame."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
import numpy as np


TrendSignal = Literal["BULLISH", "BEARISH", "NEUTRAL"]


@dataclass
class TrendReport:
    ticker: str
    as_of: str                            # latest date in the dataset
    price: float
    trend: TrendSignal
    strength: float                       # 0–1 composite score
    signals: dict[str, TrendSignal] = field(default_factory=dict)
    summary: str = ""

    def __str__(self) -> str:
        lines = [
            f"Ticker  : {self.ticker}",
            f"As of   : {self.as_of}",
            f"Price   : ${self.price:.2f}",
            f"Trend   : {self.trend}  (strength {self.strength:.0%})",
            "",
            "Signal breakdown:",
        ]
        for name, sig in self.signals.items():
            lines.append(f"  {name:<20} {sig}")
        if self.summary:
            lines += ["", self.summary]
        return "\n".join(lines)


class TrendAnalyzer:
    """Derive a composite trend signal from technical indicator columns.

    The analyzer expects a DataFrame that has already been enriched by
    :class:`~stock_analyzer.indicators.TechnicalIndicators`.
    """

    def __init__(self, df: pd.DataFrame, ticker: str = "UNKNOWN"):
        if df.empty:
            raise ValueError("DataFrame is empty")
        self.df = df.copy()
        self.ticker = ticker.upper()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def analyze(self) -> TrendReport:
        """Return a :class:`TrendReport` for the most recent bar."""
        row = self.df.iloc[-1]
        signals: dict[str, TrendSignal] = {}

        # ---- Moving-average trend --------------------------------------
        if "SMA_50" in self.df.columns and "SMA_200" in self.df.columns:
            signals["MA_CrossOver (50/200)"] = (
                "BULLISH" if row["SMA_50"] > row["SMA_200"] else "BEARISH"
            )

        if "EMA_12" in self.df.columns and "EMA_26" in self.df.columns:
            signals["EMA_CrossOver (12/26)"] = (
                "BULLISH" if row["EMA_12"] > row["EMA_26"] else "BEARISH"
            )

        # ---- Price vs SMA 200 ------------------------------------------
        if "SMA_200" in self.df.columns:
            signals["Price_vs_SMA200"] = (
                "BULLISH" if row["Close"] > row["SMA_200"] else "BEARISH"
            )

        # ---- RSI -------------------------------------------------------
        rsi_col = next((c for c in self.df.columns if c.startswith("RSI_")), None)
        if rsi_col:
            rsi_val = row[rsi_col]
            if rsi_val >= 70:
                signals["RSI"] = "BEARISH"   # overbought
            elif rsi_val <= 30:
                signals["RSI"] = "BULLISH"   # oversold
            else:
                signals["RSI"] = "NEUTRAL"

        # ---- MACD ------------------------------------------------------
        if "MACD" in self.df.columns and "MACD_Signal" in self.df.columns:
            signals["MACD"] = (
                "BULLISH" if row["MACD"] > row["MACD_Signal"] else "BEARISH"
            )

        # ---- Bollinger Band position ------------------------------------
        bb_mid = next((c for c in self.df.columns if c.startswith("BB_Mid_")), None)
        bb_upper = next((c for c in self.df.columns if c.startswith("BB_Upper_")), None)
        bb_lower = next((c for c in self.df.columns if c.startswith("BB_Lower_")), None)
        if bb_mid and bb_upper and bb_lower:
            price = row["Close"]
            if price > row[bb_upper]:
                signals["Bollinger"] = "BEARISH"   # above upper band
            elif price < row[bb_lower]:
                signals["Bollinger"] = "BULLISH"   # below lower band
            else:
                signals["Bollinger"] = "NEUTRAL"

        # ---- Composite score -------------------------------------------
        score_map = {"BULLISH": 1, "NEUTRAL": 0, "BEARISH": -1}
        raw_scores = [score_map[v] for v in signals.values()]
        if raw_scores:
            avg = sum(raw_scores) / len(raw_scores)          # -1 … +1
            strength = abs(avg)
            if avg > 0.1:
                trend: TrendSignal = "BULLISH"
            elif avg < -0.1:
                trend = "BEARISH"
            else:
                trend = "NEUTRAL"
        else:
            avg = 0.0
            strength = 0.0
            trend = "NEUTRAL"

        as_of = str(self.df.index[-1].date())
        summary = self._narrative(trend, strength, signals)

        return TrendReport(
            ticker=self.ticker,
            as_of=as_of,
            price=float(row["Close"]),
            trend=trend,
            strength=round(strength, 4),
            signals=signals,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _narrative(
        trend: TrendSignal,
        strength: float,
        signals: dict[str, TrendSignal],
    ) -> str:
        bull = sum(1 for v in signals.values() if v == "BULLISH")
        bear = sum(1 for v in signals.values() if v == "BEARISH")
        total = len(signals)
        adjective = (
            "strongly" if strength > 0.7
            else "moderately" if strength > 0.4
            else "weakly"
        )
        return (
            f"{bull}/{total} indicators are bullish, {bear}/{total} are bearish. "
            f"Overall the stock looks {adjective} {trend.lower()}."
        )
