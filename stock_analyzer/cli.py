"""Command-line interface for stock-trend-analyzer.

Usage
-----
    python -m stock_analyzer AAPL
    python -m stock_analyzer AAPL MSFT TSLA --period 6mo --interval 1d
    python -m stock_analyzer AAPL --plot
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table
from rich import box

from .fetcher import StockFetcher
from .indicators import TechnicalIndicators
from .analyzer import TrendAnalyzer, TrendReport

console = Console()

SIGNAL_COLORS = {
    "BULLISH": "green",
    "BEARISH": "red",
    "NEUTRAL": "yellow",
}


def _color(signal: str) -> str:
    return f"[{SIGNAL_COLORS.get(signal, 'white')}]{signal}[/]"


def _print_report(report: TrendReport) -> None:
    table = Table(
        title=f"[bold]{report.ticker}[/bold]  —  {report.as_of}   ${report.price:.2f}",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Indicator", style="dim", min_width=24)
    table.add_column("Signal", justify="center", min_width=10)

    for name, sig in report.signals.items():
        table.add_row(name, _color(sig))

    table.add_section()
    table.add_row(
        "[bold]Composite Trend[/bold]",
        _color(report.trend) + f"  ({report.strength:.0%})",
    )
    console.print(table)
    console.print(f"[dim]{report.summary}[/dim]\n")


def _plot(ticker: str, df, report: TrendReport) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        console.print("[yellow]matplotlib not available — skipping plot.[/yellow]")
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"{ticker} — Trend Analysis  ({report.as_of})", fontsize=14)

    # ---- Price + MAs + Bollinger ---
    ax = axes[0]
    ax.plot(df.index, df["Close"], label="Close", linewidth=1.2)
    for col in ["SMA_20", "SMA_50", "SMA_200"]:
        if col in df.columns:
            ax.plot(df.index, df[col], label=col, linewidth=0.9, linestyle="--")
    if "BB_Upper_20" in df.columns:
        ax.fill_between(
            df.index,
            df["BB_Lower_20"],
            df["BB_Upper_20"],
            alpha=0.08,
            color="blue",
            label="Bollinger Bands",
        )
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)

    # ---- MACD ---
    ax = axes[1]
    if "MACD" in df.columns:
        ax.plot(df.index, df["MACD"], label="MACD", color="blue", linewidth=0.9)
        ax.plot(df.index, df["MACD_Signal"], label="Signal", color="orange", linewidth=0.9)
        ax.bar(
            df.index,
            df["MACD_Hist"],
            label="Histogram",
            color=[
                "green" if v >= 0 else "red"
                for v in df["MACD_Hist"].fillna(0)
            ],
            width=1.5,
            alpha=0.6,
        )
        ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_ylabel("MACD")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)

    # ---- RSI ---
    ax = axes[2]
    rsi_col = next((c for c in df.columns if c.startswith("RSI_")), None)
    if rsi_col:
        ax.plot(df.index, df[rsi_col], color="purple", linewidth=0.9, label=rsi_col)
        ax.axhline(70, color="red", linewidth=0.6, linestyle="--", label="Overbought 70")
        ax.axhline(30, color="green", linewidth=0.6, linestyle="--", label="Oversold 30")
        ax.set_ylim(0, 100)
    ax.set_ylabel("RSI")
    ax.set_xlabel("Date")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stock-analyzer",
        description="Analyze stock trends using technical indicators.",
    )
    parser.add_argument(
        "tickers",
        nargs="+",
        metavar="TICKER",
        help="One or more stock ticker symbols (e.g. AAPL MSFT).",
    )
    parser.add_argument(
        "--period",
        default="1y",
        choices=StockFetcher.VALID_PERIODS,
        help="Historical look-back period (default: 1y).",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        choices=StockFetcher.VALID_INTERVALS,
        help="Bar interval (default: 1d).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show a matplotlib chart after the analysis.",
    )

    args = parser.parse_args(argv)

    for ticker in args.tickers:
        try:
            console.print(f"[cyan]Fetching data for {ticker.upper()}…[/cyan]")
            fetcher = StockFetcher(ticker)
            df = fetcher.fetch(period=args.period, interval=args.interval)

            ti = (
                TechnicalIndicators(df)
                .sma()
                .ema()
                .rsi()
                .macd()
                .bollinger()
                .atr()
                .obv()
            )
            enriched = ti.df

            report = TrendAnalyzer(enriched, ticker=ticker).analyze()
            _print_report(report)

            if args.plot:
                _plot(ticker.upper(), enriched, report)

        except ValueError as exc:
            console.print(f"[red]Error for {ticker}: {exc}[/red]")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Unexpected error for {ticker}: {exc}[/red]")


if __name__ == "__main__":
    run(sys.argv[1:])
