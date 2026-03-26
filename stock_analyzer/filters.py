"""filters.py — noise-elimination filters for price series.

All public functions accept a 1-D numpy array (or pd.Series) of prices
and return a numpy array of the same length.

Available filters
-----------------
sma(y, window)                     Simple Moving Average
ema(y, span)                       Exponential Moving Average
savitzky_golay(y, window, poly)    Savitzky-Golay polynomial smoother
butterworth(y, cutoff, order)      Zero-phase low-pass Butterworth
lowess(y, frac)                    LOWESS (locally weighted regression)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, filtfilt
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

Array1D = np.ndarray   # shape (n,), dtype float


def _to_array(y) -> Array1D:
    """Convert Series / list to a clean float64 ndarray."""
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Input must be a 1-D array.")
    return arr


# ---------------------------------------------------------------------------
# Simple Moving Average
# ---------------------------------------------------------------------------

def sma(y, window: int = 20) -> Array1D:
    """Simple Moving Average.

    NaN-padded at the start (length preserved).
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    arr = _to_array(y)
    result = pd.Series(arr).rolling(window=window, min_periods=window).mean().to_numpy()
    return result


# ---------------------------------------------------------------------------
# Exponential Moving Average
# ---------------------------------------------------------------------------

def ema(y, span: int = 20) -> Array1D:
    """Exponential Moving Average.

    Uses Pandas ewm with adjust=False so the first point is the raw value.
    """
    if span < 1:
        raise ValueError("span must be >= 1")
    arr = _to_array(y)
    result = pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy()
    return result


# ---------------------------------------------------------------------------
# Savitzky-Golay
# ---------------------------------------------------------------------------

def savitzky_golay(y, window: int = 51, poly: int = 3) -> Array1D:
    """Savitzky-Golay polynomial smoothing filter.

    Parameters
    ----------
    window:
        Number of data points (must be odd and > poly).
    poly:
        Polynomial order (typically 2–4).
    """
    arr = _to_array(y)
    n = len(arr)
    # Ensure window is odd and does not exceed data length
    if window >= n:
        window = n if n % 2 == 1 else n - 1
    if window % 2 == 0:
        window += 1
    if window <= poly:
        window = poly + 2 if (poly + 2) % 2 == 1 else poly + 3
    return savgol_filter(arr, window_length=window, polyorder=poly)


# ---------------------------------------------------------------------------
# Butterworth low-pass (zero-phase via filtfilt)
# ---------------------------------------------------------------------------

def butterworth(y, cutoff: float = 0.05, order: int = 4) -> Array1D:
    """Zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    cutoff:
        Normalised cut-off frequency in (0, 1).
        A value of 0.05 keeps only the lowest 5 % of the frequency spectrum
        — appropriate for long-term trend extraction.
    order:
        Filter order (2–6 are typical).
    """
    arr = _to_array(y)
    if not 0 < cutoff < 1:
        raise ValueError("cutoff must be in (0, 1)")
    b, a = butter(order, cutoff, btype="low", analog=False)
    # filtfilt requires at least padlen = 3*max(len(a), len(b)) samples
    min_len = 3 * max(len(a), len(b)) + 1
    if len(arr) < min_len:
        raise ValueError(
            f"Time-series too short for this Butterworth order "
            f"(need >= {min_len} points, got {len(arr)})."
        )
    return filtfilt(b, a, arr)


# ---------------------------------------------------------------------------
# LOWESS (locally weighted scatterplot smoothing)
# ---------------------------------------------------------------------------

def lowess(y, frac: float = 0.1) -> Array1D:
    """LOWESS smoother.

    Parameters
    ----------
    frac:
        Fraction of data used when estimating each y-value (0.0–1.0).
        Smaller values → less smoothing / more local detail.
    """
    arr = _to_array(y)
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    x = np.arange(len(arr), dtype=float)
    result = sm_lowess(arr, x, frac=frac, return_sorted=False)
    return result


# ---------------------------------------------------------------------------
# Registry — lets the GUI enumerate available filters
# ---------------------------------------------------------------------------

FILTERS: dict[str, dict] = {
    "SMA": {
        "fn": sma,
        "params": {"window": {"type": int, "default": 20, "min": 2, "max": 500,
                               "label": "Window (bars)"}},
    },
    "EMA": {
        "fn": ema,
        "params": {"span": {"type": int, "default": 20, "min": 1, "max": 500,
                             "label": "Span (bars)"}},
    },
    "Savitzky-Golay": {
        "fn": savitzky_golay,
        "params": {
            "window": {"type": int, "default": 51, "min": 5, "max": 501,
                       "label": "Window (bars, odd)"},
            "poly":   {"type": int, "default": 3,  "min": 1, "max": 10,
                       "label": "Polynomial order"},
        },
    },
    "Butterworth": {
        "fn": butterworth,
        "params": {
            "cutoff": {"type": float, "default": 0.05, "min": 0.001, "max": 0.499,
                       "label": "Cut-off freq (0–0.5)"},
            "order":  {"type": int,   "default": 4,    "min": 1,     "max": 8,
                       "label": "Filter order"},
        },
    },
    "LOWESS": {
        "fn": lowess,
        "params": {"frac": {"type": float, "default": 0.1, "min": 0.01, "max": 1.0,
                             "label": "Smoothing fraction"}},
    },
}
