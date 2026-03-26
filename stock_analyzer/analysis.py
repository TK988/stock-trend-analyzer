"""analysis.py — exponential trend fitting and residual decomposition.

Workflow
--------
1. ``fit_exponential(dates, prices)``
   Fits  y = a * exp(b * t)  to the (date, price) series via log-linear
   regression.  Returns an ``ExpFitResult`` with the trend curve, growth
   rate, doubling time and R².

2. ``compute_residuals(prices, trend)``
   Returns the additive and relative (%) residuals between the raw price
   and the estimated trend.

3. ``summary_stats(prices, trend)``
   Convenience function that returns a dict of key metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExpFitResult:
    """Result of an exponential trend fit."""

    dates:        np.ndarray          # original datetime64 array
    prices:       np.ndarray          # original prices
    trend:        np.ndarray          # fitted trend (same length)
    a:            float               # amplitude  y = a * exp(b*t)
    b:            float               # growth rate (per day)
    r_squared:    float               # coefficient of determination
    annual_growth: float              # annualised growth rate  (fraction)
    doubling_days: float | None       # days to double (None if b <= 0)
    t_days:       np.ndarray          # numeric time axis (days from origin)

    def __str__(self) -> str:
        dbl = (
            f"{self.doubling_days:.1f} days"
            if self.doubling_days and self.doubling_days > 0
            else "N/A (non-positive growth)"
        )
        return (
            f"Exponential fit:  y = {self.a:.4f} × exp({self.b:.6f} × t)\n"
            f"  Annualised growth : {self.annual_growth:+.2%}\n"
            f"  Doubling time     : {dbl}\n"
            f"  R²                : {self.r_squared:.6f}"
        )


@dataclass
class ResidualResult:
    """Additive and relative residuals between raw prices and a trend."""

    additive: np.ndarray     # price - trend
    relative: np.ndarray     # (price - trend) / trend  [fraction]
    relative_pct: np.ndarray # relative * 100  [%]


# ---------------------------------------------------------------------------
# Exponential fit
# ---------------------------------------------------------------------------

def fit_exponential(
    dates,
    prices,
) -> ExpFitResult:
    """Fit  y = a * exp(b * t)  to a price series.

    Parameters
    ----------
    dates:
        Array-like of ``datetime64`` or ``pd.Timestamp`` values.
    prices:
        Array-like of float prices (same length as *dates*).

    Returns
    -------
    ExpFitResult
    """
    prices_arr = np.asarray(prices, dtype=float)
    dates_arr  = pd.to_datetime(dates)

    # Convert dates to a numeric axis (days from the first observation)
    origin = dates_arr[0]
    t_days = (dates_arr - origin).days.astype(float)

    # ---- Log-linear regression (robust initial guess) -------------------
    # log(y) = log(a) + b*t
    valid = prices_arr > 0
    if valid.sum() < 2:
        raise ValueError("Need at least 2 positive price values to fit an exponential.")

    log_prices = np.log(prices_arr[valid])
    t_valid    = t_days[valid]
    coeffs     = np.polyfit(t_valid, log_prices, 1)   # [b, log(a)]
    b0 = coeffs[0]
    a0 = np.exp(coeffs[1])

    # ---- Non-linear least-squares refinement ----------------------------
    def _model(t, a, b):
        return a * np.exp(b * t)

    try:
        popt, _ = curve_fit(
            _model, t_valid, prices_arr[valid],
            p0=[a0, b0],
            maxfev=10_000,
        )
        a, b = popt
    except RuntimeError:
        # Fall back to the log-linear estimate
        a, b = a0, b0

    # ---- Trend curve (full length including NaN prices) -----------------
    trend = _model(t_days, a, b)

    # ---- R² on valid points ---------------------------------------------
    y_true = prices_arr[valid]
    y_pred = trend[valid]
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r_sq   = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # ---- Derived metrics ------------------------------------------------
    annual_growth = np.exp(b * 365.25) - 1.0
    doubling_days = np.log(2) / b if b > 0 else None

    return ExpFitResult(
        dates=dates_arr.to_numpy(),
        prices=prices_arr,
        trend=trend,
        a=float(a),
        b=float(b),
        r_squared=float(r_sq),
        annual_growth=float(annual_growth),
        doubling_days=float(doubling_days) if doubling_days else None,
        t_days=t_days,
    )


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------

def compute_residuals(prices, trend) -> ResidualResult:
    """Compute additive and relative residuals.

    Parameters
    ----------
    prices, trend:
        1-D array-like of the same length.
    """
    p = np.asarray(prices, dtype=float)
    t = np.asarray(trend,  dtype=float)
    additive = p - t
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(t != 0, additive / t, np.nan)
    return ResidualResult(
        additive=additive,
        relative=relative,
        relative_pct=relative * 100.0,
    )


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def summary_stats(prices, trend) -> dict:
    """Return a dict with key statistics about the fit and residuals."""
    res = compute_residuals(prices, trend)
    p   = np.asarray(prices, dtype=float)
    return {
        "price_min":          float(np.nanmin(p)),
        "price_max":          float(np.nanmax(p)),
        "price_mean":         float(np.nanmean(p)),
        "residual_mean_pct":  float(np.nanmean(res.relative_pct)),
        "residual_std_pct":   float(np.nanstd(res.relative_pct)),
        "residual_max_pct":   float(np.nanmax(res.relative_pct)),
        "residual_min_pct":   float(np.nanmin(res.relative_pct)),
    }
