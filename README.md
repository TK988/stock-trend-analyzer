# Stock Trend Analyzer

A Python tool that fetches historical stock data and produces a composite trend analysis using classic technical indicators.

## Features

| Indicator | Details |
|-----------|---------|
| SMA | 20 / 50 / 200-day Simple Moving Averages |
| EMA | 12 / 26-day Exponential MAs |
| RSI | 14-period Relative Strength Index |
| MACD | 12/26/9 MACD + signal line + histogram |
| Bollinger Bands | 20-period, ±2σ |
| ATR | 14-period Average True Range |
| OBV | On-Balance Volume |

A weighted composite score across enabled signals produces a final **BULLISH / NEUTRAL / BEARISH** verdict with a 0–100 % strength reading.

## Quick start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the analyzer
python -m stock_analyzer AAPL
python -m stock_analyzer AAPL MSFT TSLA --period 6mo
python -m stock_analyzer NVDA --plot        # show matplotlib chart
```

## Project layout

```
stock-trend-analyzer/
├── data/                    # cached / exported data (git-ignored)
├── stock_analyzer/
│   ├── __init__.py
│   ├── __main__.py          # python -m stock_analyzer entry point
│   ├── cli.py               # argument parsing + rich output
│   ├── fetcher.py           # yfinance wrapper (StockFetcher)
│   ├── indicators.py        # technical indicators (TechnicalIndicators)
│   └── analyzer.py          # composite trend logic (TrendAnalyzer)
├── .gitignore
├── requirements.txt
└── README.md
```

## CLI reference

```
usage: stock-analyzer [-h] [--period {1mo,3mo,6mo,1y,2y,5y,10y,ytd,max}]
                      [--interval {1d,1wk,1mo}] [--plot]
                      TICKER [TICKER ...]

positional arguments:
  TICKER       One or more stock ticker symbols (e.g. AAPL MSFT)

options:
  --period     Historical look-back period (default: 1y)
  --interval   Bar interval (default: 1d)
  --plot       Show a matplotlib chart after the analysis
```

## Example output

```
╭─────────────────────────────────────────────────────────╮
│    AAPL  —  2025-03-24   $172.45                        │
├────────────────────────────┬────────────────────────────┤
│ Indicator                  │ Signal                     │
├────────────────────────────┼────────────────────────────┤
│ MA_CrossOver (50/200)      │ BULLISH                    │
│ EMA_CrossOver (12/26)      │ BULLISH                    │
│ Price_vs_SMA200            │ BULLISH                    │
│ RSI                        │ NEUTRAL                    │
│ MACD                       │ BULLISH                    │
│ Bollinger                  │ NEUTRAL                    │
├────────────────────────────┼────────────────────────────┤
│ Composite Trend            │ BULLISH  (67%)             │
╰─────────────────────────────────────────────────────────╯
4/6 indicators are bullish, 0/6 are bearish.
Overall the stock looks moderately bullish.
```

## License

MIT
