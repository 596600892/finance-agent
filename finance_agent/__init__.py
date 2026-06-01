"""FinanceAgent - AI-powered multi-dimensional stock prediction engine."""

from .config import Config
from .prediction_engine import PredictionEngine
from .review_engine import ReviewEngine
from .error_learning import ErrorLearner
from .weight_optimizer import WeightOptimizer
from .market_scanner import MarketScanner

__version__ = "0.1.0"
__all__ = [
    "Config",
    "PredictionEngine",
    "ReviewEngine",
    "ErrorLearner",
    "WeightOptimizer",
    "MarketScanner",
]
