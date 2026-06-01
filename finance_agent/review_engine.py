"""
Review engine for validating predictions against actual market data.

Compares predicted scores and rankings with realized market performance,
computing accuracy metrics to drive the error-learning feedback loop.

预测验证引擎：将预测结果与实际市场数据进行对比验证。
比较预测分数和排名与真实市场表现，计算准确率指标以驱动误差学习反馈循环。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ReviewMetrics:
    """Metrics from comparing predictions against actuals.

    预测值与实际值对比的评估指标。

    Attributes:
        accuracy: Overall directional accuracy (0-1) / 整体方向准确率
        mae: Mean absolute error of scores / 分数平均绝对误差
        rmse: Root mean squared error / 均方根误差
        rank_correlation: Spearman-like rank correlation / 排名相关性
        top_n_hit_rate: How many top N correctly predicted / 前N名命中率
        dimension_errors: Per-dimension error breakdown / 各维度误差分解
        n_predictions: Number of predictions evaluated / 评估的预测数量
    """
    accuracy: float = 0.0
    mae: float = 0.0
    rmse: float = 0.0
    rank_correlation: float = 0.0
    top_n_hit_rate: float = 0.0
    dimension_errors: Dict[str, float] = field(default_factory=dict)
    n_predictions: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a flat dictionary.

        将指标转换为扁平字典。
        """
        result = {
            "accuracy": round(self.accuracy, 4),
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "rank_correlation": round(self.rank_correlation, 4),
            "top_n_hit_rate": round(self.top_n_hit_rate, 4),
            "n_predictions": self.n_predictions,
            "timestamp": self.timestamp,
        }
        for dim, err in self.dimension_errors.items():
            result[f"error_{dim}"] = round(err, 6)
        return result


class ReviewEngine:
    """Validates predictions against actual market data.

    验证预测结果与实际市场数据的匹配度。

    The review engine compares predicted scores and rankings with
    realized market performance, producing metrics that feed back
    into the adaptive weight optimization loop.
    """

    def __init__(self) -> None:
        """Initialize the review engine."""
        self.history: List[ReviewMetrics] = []

    def review(
        self,
        predictions: pd.DataFrame,
        actuals: pd.DataFrame,
    ) -> ReviewMetrics:
        """Compare predictions against actual market data.

        将预测结果与实际市场数据对比。

        Args:
            predictions: DataFrame with prediction scores (must have
                        'ticker' and 'total_score' columns)
                        包含预测评分的DataFrame（必须有ticker和total_score列）
            actuals: DataFrame with actual returns (must have 'ticker'
                    and 'actual_return' columns)
                    包含实际收益的DataFrame（必须有ticker和actual_return列）

        Returns:
            ReviewMetrics with accuracy and error analysis
        """
        # Merge predictions with actuals on ticker
        # 按股票代码合并预测值与实际值
        merged = pd.merge(
            predictions, actuals, on="ticker", how="inner", suffixes=("_pred", "_act")
        )

        if merged.empty:
            print("[Review] No matching tickers found for review (未找到匹配的股票)")
            return ReviewMetrics()

        n = len(merged)
        actual_returns = merged["actual_return"].values
        predicted_scores = merged["total_score"].values

        # Directional accuracy: did higher score = higher return?
        # 方向准确率：高分是否对应高回报？
        pred_ranks = np.argsort(predicted_scores)
        actual_ranks = np.argsort(actual_returns)
        rank_corr = np.corrcoef(pred_ranks, actual_ranks)[0, 1]
        rank_corr = 0.0 if np.isnan(rank_corr) else rank_corr

        # Mean Absolute Error / 平均绝对误差
        # Normalize scores and returns to comparable scales
        # 将分数和收益归一化到可比尺度
        pred_norm = (predicted_scores - predicted_scores.mean()) / (
            predicted_scores.std() + 1e-8
        )
        actual_norm = (actual_returns - actual_returns.mean()) / (
            actual_returns.std() + 1e-8
        )
        mae = float(np.mean(np.abs(pred_norm - actual_norm)))
        rmse = float(np.sqrt(np.mean((pred_norm - actual_norm) ** 2)))

        # Top N hit rate: how many of top predicted were in top actual?
        # 前N名命中率：预测前N名中有多少实际也在前N名？
        n_top = max(1, n // 2)
        top_pred = set(merged.nlargest(n_top, "total_score")["ticker"])
        top_actual = set(merged.nlargest(n_top, "actual_return")["ticker"])
        if n_top > 0:
            hit_rate = len(top_pred & top_actual) / n_top
        else:
            hit_rate = 0.0

        # Per-dimension error analysis / 各维度误差分析
        dim_errors: Dict[str, float] = {}
        score_cols = [c for c in predictions.columns if c.startswith("score_")]
        for col in score_cols:
            dim_name = col.split("_", 1)[1]
            if dim_name in predictions.columns:
                pred_dim = predictions[col].values
                # Compare against normalized actual returns
                # 与归一化实际收益比较
                dim_mae = float(np.mean(np.abs(pred_dim - (actual_norm + 1) / 3)))
                dim_errors[dim_name] = dim_mae

        metrics = ReviewMetrics(
            accuracy=rank_corr,
            mae=mae,
            rmse=rmse,
            rank_correlation=rank_corr,
            top_n_hit_rate=hit_rate,
            dimension_errors=dim_errors,
            n_predictions=n,
        )

        self.history.append(metrics)
        self._print_summary(metrics)
        return metrics

    def _print_summary(self, metrics: ReviewMetrics) -> None:
        """Print a human-readable review summary.

        打印人类可读的审查摘要。

        Args:
            metrics: ReviewMetrics to display
        """
        print("\n" + "=" * 50)
        print("  Review Summary / 审查摘要")
        print("=" * 50)
        print(f"  Predictions evaluated: {metrics.n_predictions}")
        print(f"  评估的预测数量:        {metrics.n_predictions}")
        print(f"  Directional accuracy:  {metrics.accuracy:.4f}")
        print(f"  方向准确率:            {metrics.accuracy:.4f}")
        print(f"  MAE:                   {metrics.mae:.4f}")
        print(f"  RMSE:                  {metrics.rmse:.4f}")
        print(f"  Rank correlation:      {metrics.rank_correlation:.4f}")
        print(f"  排名相关性:            {metrics.rank_correlation:.4f}")
        print(f"  Top-N hit rate:        {metrics.top_n_hit_rate:.4f}")
        print(f"  前N名命中率:           {metrics.top_n_hit_rate:.4f}")
        if metrics.dimension_errors:
            print(f"  Per-dimension errors / 各维度误差:")
            for dim, err in sorted(
                metrics.dimension_errors.items(), key=lambda x: x[1], reverse=True
            ):
                print(f"    {dim:20s}: {err:.4f}")
        print("=" * 50 + "\n")

    def fetch_actuals(self, tickers: List[str]) -> pd.DataFrame:
        """Fetch actual market returns for a list of tickers.

        获取一组股票代码的实际市场收益。

        This is a stub/simulated implementation. In production, this
        would connect to a market data API (e.g., Yahoo Finance, Alpha Vantage).

        此为模拟实现。生产环境中应连接到市场数据API。

        Args:
            tickers: List of stock ticker symbols

        Returns:
            DataFrame with 'ticker' and 'actual_return' columns
        """
        # Simulated actual returns for demonstration
        # 模拟的实际收益用于演示
        np.random.seed(42)
        actuals = pd.DataFrame({
            "ticker": tickers,
            "actual_return": np.random.randn(len(tickers)) * 0.02,
        })
        print(
            f"[Review] Fetched simulated actuals for {len(tickers)} tickers "
            f"(获取了 {len(tickers)} 只股票的模拟实际数据)"
        )
        return actuals
