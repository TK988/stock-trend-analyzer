"""build_extended_voo.py

Creates VOO_extended.csv by prepending scaled SPX history to the real VOO data.

Method
------
- Both series are resampled to monthly over their shared period.
- The median VOO/SPX price ratio is used as the scale factor.
- SPX bars that pre-date VOO are multiplied by that ratio → synthetic VOO prices.
- The original weekly VOO data is appended unchanged.
- The result is written to  data/VOO_extended.csv

Run
---
    python build_extended_voo.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stock_analyzer.data_io import load_file


# ── Locate files ──────────────────────────────────────────────────────────────
DATA_DIR = Path("data")

def _find(pattern: str) -> Path:
    matches = list(DATA_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' in {DATA_DIR}/")
    return matches[0]

voo_path = _find("VOO*.csv")
spx_path = _find("SPX*.csv")
out_path  = DATA_DIR / "VOO_extended.csv"

print(f"VOO source : {voo_path.name}")
print(f"SPX source : {spx_path.name}")

# ── Load ──────────────────────────────────────────────────────────────────────
voo = load_file(voo_path)   # weekly,  2016-03-28 → 2026-03-23
spx = load_file(spx_path)   # monthly, 1970-01-01 → 2026-03-02

# ── Compute scale factor over the overlap ────────────────────────────────────
# Resample both to month-end so dates can be aligned
voo_monthly = voo["Close"].resample("ME").last().dropna()
spx_monthly = spx["Close"].resample("ME").last().dropna()

overlap_start = max(voo_monthly.index[0], spx_monthly.index[0])
overlap_end   = min(voo_monthly.index[-1], spx_monthly.index[-1])

voo_ov = voo_monthly.loc[overlap_start:overlap_end]
spx_ov = spx_monthly.loc[overlap_start:overlap_end]

# Align on the same dates (inner join)
common = voo_ov.index.intersection(spx_ov.index)
if len(common) < 2:
    raise RuntimeError(
        f"Only {len(common)} common monthly dates in overlap — cannot fit scale."
    )

ratios = voo_ov.loc[common] / spx_ov.loc[common]
scale  = float(ratios.median())

print(f"\nOverlap period : {overlap_start.date()} → {overlap_end.date()}")
print(f"Common monthly bars : {len(common)}")
print(f"VOO/SPX ratio  — median={scale:.6f}  "
      f"mean={ratios.mean():.6f}  std={ratios.std():.6f}")

# ── Build the synthetic pre-VOO history (scaled SPX) ─────────────────────────
cutoff = voo.index[0]   # 2016-03-28 — original VOO data takes over here
spx_pre = spx[spx.index < cutoff].copy()

synthetic = pd.DataFrame(index=spx_pre.index)
synthetic["Close"]  = (spx_pre["Close"]  * scale).round(4)
synthetic["Volume"] = np.nan                        # no reliable volume for index

print(f"\nSynthetic bars : {len(synthetic)}  "
      f"({synthetic.index[0].date()} → {synthetic.index[-1].date()})")
print(f"  Close range  : {synthetic.Close.min():.2f} → {synthetic.Close.max():.2f}")

# ── Concatenate: synthetic history + real VOO ────────────────────────────────
real_voo = voo[["Close", "Volume"]].copy()

extended = pd.concat([synthetic, real_voo])
extended.index.name = "Date"
extended.sort_index(inplace=True)

# Drop any exact duplicate dates (edge case where SPX/VOO share a date)
extended = extended[~extended.index.duplicated(keep="last")]

# ── Save ──────────────────────────────────────────────────────────────────────
extended.index = extended.index.strftime("%Y-%m-%d")   # clean date strings
extended.to_csv(out_path)

print(f"\n✓ Written: {out_path}")
print(f"  Total rows : {len(extended)}")
print(f"  Date range : {extended.index[0]} → {extended.index[-1]}")
print(f"  Close range: {extended.Close.min():.2f} → {extended.Close.max():.2f}")
