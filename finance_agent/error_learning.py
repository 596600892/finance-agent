"""
Adaptive error learning module.

Analyzes prediction errors across all 8 dimensions and computes
adjustment signals that drive the weight optimization loop. This
is the core feedback mechanism that enables self-adaptation.

自适应误差学习模块
分析所有8个维度的预测误差，计算驱动权重优化循环的调整信号。
这是实现自适应的核心反馈机制。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ErrorReport:
    """Error analysis report from comparing predictions to actuals.

    比较预测值与实际值后的误差分析报告。

    Attributes:
        dimension_errors: Per-dimension MAE / 各维度平均绝对误差
        dimension_bias: Per-dimension bias (signed) / 各维度偏差（有符号）
        total_error: Aggregate error across all dimensions / 所有维度总误差
        weight_adjustments: Suggested weight delta per dimension / 各维度建议权重调整量
        n_samples: Number of samples in analysis / 分析样本数
    """
    dimension_errors: Dict[str, float] = field(default_factory=dict)
    dimension_bias: Dict[str, float] = field(default_factory=dict)
    total_error: float = 0.0
    weight_adjustments: Dict[str, float] = field(default_factory=dict)
    n_samples: int = 0


class ErrorLearner:
    """Learns from prediction errors to guide weight adaptation.

    从预测误差中学习，指导权重自适应调整。

    The error learner analyzes discrepancies between predicted scores
    and actual outcomes, producing adjustment signals per dimension.
    Dimensions with consistently high errors get their weights reduced,
    while accurate dimensions are amplified.

    误差学习器分析预测分数与实际结果之间的差异，
    为每个维度产生调整信号。持续高误差的维度权重将被降低，
    而准确的维度权重将被放大。
    """

    # The 8 prediction dimensions / 8个预测维度
    DIMENSIONS: List[str] = [
        "market_env",
        "news_sentiment",
        "price_momentum",
        "volume",
        "risk_inverse",
        "sector_tailwind",
        "market_catalyst",
        "vault_knowledge",
    ]

    def __init__(self, learning_rate: float = 0.05) -> None:
        """Initialize the error learner.

        初始化误差学习器。

        Args:
            learning_rate: Speed of weight adaptation (0-1)
                          权重自适应速度（0-1）
        """
        self.learning_rate = max(0.0, min(1.0, learning_rate))
        self.error_history: List[ErrorReport] = []

    def compute_errors(
        self,
        predictions: pd.DataFrame,
        actuals: pd.DataFrame,
    ) -> ErrorReport:
        """Compute per-dimension prediction errors.

        计算各维度的预测误差。

        Args:
            predictions: DataFrame with prediction results (must have
                        'ticker' column and score_* columns)
                        包含预测结果的DataFrame（必须有ticker列和score_*列）
            actuals: DataFrame with actual returns (must have 'ticker'
                    and 'actual_return' columns)
                    包含实际收益的DataFrame（必须有ticker列和actual_return列）

        Returns:
            ErrorReport with per-dimension error and bias analysis
        """
        # Merge predictions with actuals / 合并预测值与实际值
        merged = pd.merge(
            predictions, actuals, on="ticker", how="inner"
        )

        if merged.empty:
            print("[ErrorLearner] No matching data for error computation (无匹配数据)")
            return ErrorReport()

        n = len(merged)
        actual_returns = merged["actual_return"].values

        # Normalize actual returns to [0, 1] for comparison with scores
        # 将实际收益归一化到[0,1]以与分数比较
        ret_min, ret_max = actual_returns.min(), actual_returns.max()
        if ret_max > ret_min:
            actual_normalized = (actual_returns - ret_min) / (ret_max - ret_min)
        else:
            actual_normalized = np.full_like(actual_returns, 0.5)

        # Compute per-dimension errors / 计算各维度误差
        dim_errors: Dict[str, float] = {}
        dim_biases: Dict[str, float] = {}
        weight_adjustments: Dict[str, float] = {}

        score_cols = [c for c in predictions.columns if c.startswith("score_")]

        for col in score_cols:
            dim_name = col.split("_", 1)[1]
            if dim_name not in self.DIMENSIONS:
                continue

            pred_scores = merged[col].values

            # Mean Absolute Error / 平均绝对误差
            errors = np.abs(pred_scores - actual_normalized)
            dim_errors[dim_name] = float(np.mean(errors))

            # Bias: positive = over-prediction, negative = under-prediction
            # 偏差：正表示高估，负表示低估
            bias = np.mean(pred_scores - actual_normalized)
            dim_biases[dim_name] = float(bias)

            # Weight adjustment: inversely proportional to error
            # 权重调整：与误差成反比
            # Higher error → negative adjustment / 高误差→负调整
            # Lower error → positive adjustment / 低误差→正调整
            adjustment = self.learning_rate * (0.5 - dim_errors[dim_name])
            weight_adjustments[dim_name] = adjustment

        total_error = float(np.mean(list(dim_errors.values())))

        report = ErrorReport(
            dimension_errors=dim_errors,
            dimension_bias=dim_biases,
            total_error=total_error,
            weight_adjustments=weight_adjustments,
            n_samples=n,
        )

        self.error_history.append(report)
        self._print_report(report)
        return report

    def get_weight_deltas(self, latest: bool = True) -> Dict[str, float]:
        """Get suggested weight adjustments from error analysis.

        从误差分析获取建议的权重调整量。

        Args:
            latest: If True, return only the latest adjustments.
                    If False, return averaged adjustments from history.
                    若为True则返回最新调整，若为False则返回历史平均调整。

        Returns:
            Dict mapping dimension name → weight delta
        """
        if not self.error_history:
            return {dim: 0.0 for dim in self.DIMENSIONS}

        if latest:
            return self.error_history[-1].weight_adjustments

        # Average adjustments across all history / 所有历史调整的平均值
        adjustments: Dict[str, List[float]] = {dim: [] for dim in self.DIMENSIONS}
        for report in self.error_history:
            for dim, adj in report.weight_adjustments.items():
                adjustments[dim].append(adj)

        return {
            dim: float(np.mean(adj_list)) if adj_list else 0.0
            for dim, adj_list in adjustments.items()
        }

    def get_error_trend(self, window: int = 5) -> Dict[str, float]:
        """Get error trend per dimension over recent window.

        获取最近窗口期内各维度的误差趋势。

        Args:
            window: Number of recent reports to analyze / 分析的最新报告数量

        Returns:
            Dict mapping dimension → error trend (+1 improving, -1 worsening, 0 stable)
        """
        if len(self.error_history) < 2:
            return {dim: 0.0 for dim in self.DIMENSIONS}

        recent = self.error_history[-window:]
        if len(recent) < 2:
            return {dim: 0.0 for dim in self.DIMENSIONS}

        trends: Dict[str, float] = {}
        for dim in self.DIMENSIONS:
            errors = [r.dimension_errors.get(dim, 0.0) for r in recent]
            if len(errors) >= 2:
                slope = errors[-1] - errors[0]
                # -1 = improving (error decreasing), +1 = worsening
                # -1 = 改善（误差下降），+1 = 恶化
                trends[dim] = float(np.sign(-slope))
            else:
                trends[dim] = 0.0

        return trends

    def _print_report(self, report: ErrorReport) -> None:
        """Print a human-readable error report.

        打印人类可读的误差报告。

        Args:
            report: ErrorReport to display
        """
        print("\n" + "-" * 50)
        print("  Error Analysis Report / 误差分析报告")
        print("-" * 50)
        print(f"  Samples: {report.n_samples}")
        print(f"  样本数:  {report.n_samples}")
        print(f"  Total Error: {report.total_error:.4f}")
        print(f"  总误差:      {report.total_error:.4f}")
        print(f"\n  Per-Dimension Errors / 各维度误差:")
        for dim, err in sorted(
            report.dimension_errors.items(), key=lambda x: x[1], reverse=True
        ):
            bias = report.dimension_bias.get(dim, 0.0)
            adj = report.weight_adjustments.get(dim, 0.0)
            bias_sign = "+" if bias >= 0 else ""
            adj_sign = "+" if adj >= 0 else ""
            print(
                f"    {dim:20s}: err={err:.4f}  "
                f"bias={bias_sign}{bias:.4f}  "
                f"adj={adj_sign}{adj:.4f}"
            )
        print("-" * 50 + "\n")
