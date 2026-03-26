"""stock_analyzer — fetch, analyze, and visualize stock trends."""

from .fetcher import StockFetcher
from .indicators import TechnicalIndicators
from .analyzer import TrendAnalyzer

__all__ = ["StockFetcher", "TechnicalIndicators", "TrendAnalyzer"]
__version__ = "0.1.0"
