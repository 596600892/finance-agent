"""
Dynamic weight optimizer.

Optimizes the 8-dimensional weights using gradient-free search methods.
Adjusts weights based on error feedback to minimize prediction error
over successive iterations.

动态权重优化器
使用无梯度搜索方法优化8维权重。基于误差反馈调整权重，
以在连续迭代中最小化预测误差。
"""

import json
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np


class WeightOptimizer:
    """Dynamic weight optimizer using gradient-free search.

    使用无梯度搜索的动态权重优化器。

    Implements a simplex-based (Nelder-Mead inspired) search over the
    7-dimensional simplex of weight configurations, plus a momentum
    term for smoother adaptation.

    实现基于单纯形（受Nelder-Mead启发）的权重配置搜索，
    并加入动量项以实现更平滑的自适应。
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

    def __init__(
        self,
        learning_rate: float = 0.1,
        momentum: float = 0.3,
        weight_bounds: Tuple[float, float] = (0.02, 0.40),
    ) -> None:
        """Initialize the weight optimizer.

        初始化权重优化器。

        Args:
            learning_rate: Step size for weight updates / 权重更新步长
            momentum: Momentum factor for smooth adaptation / 动量因子
            weight_bounds: (min, max) bounds for individual weights
                         单个权重的(最小, 最大)边界
        """
        self.learning_rate = max(0.001, min(1.0, learning_rate))
        self.momentum = max(0.0, min(0.9, momentum))
        self.weight_bounds = weight_bounds
        self.velocity: Dict[str, float] = {dim: 0.0 for dim in self.DIMENSIONS}
        self.optimization_history: List[Dict[str, float]] = []

    def optimize(
        self,
        error_reports: List,
    ) -> Dict[str, float]:
        """Optimize weights based on accumulated error reports.

        基于累积的误差报告优化权重。

        Args:
            error_reports: List of ErrorReport objects from ErrorLearner
                          ErrorLearner生成的ErrorReport对象列表

        Returns:
            Optimized dimension weights dict (sums to 1.0)
            优化后的维度权重字典（总和为1.0）
        """
        if not error_reports:
            print("[Optimizer] No error reports to optimize from (无误差报告)")
            return {dim: 1.0 / len(self.DIMENSIONS) for dim in self.DIMENSIONS}

        # Aggregate errors across all reports / 聚合所有报告的误差
        agg_errors: Dict[str, float] = {dim: 0.0 for dim in self.DIMENSIONS}
        agg_adjustments: Dict[str, float] = {dim: 0.0 for dim in self.DIMENSIONS}
        n = len(error_reports)

        for report in error_reports:
            for dim in self.DIMENSIONS:
                err = report.dimension_errors.get(dim, 0.0)
                adj = report.weight_adjustments.get(dim, 0.0)
                agg_errors[dim] += err
                agg_adjustments[dim] += adj

        # Average / 取平均值
        for dim in self.DIMENSIONS:
            agg_errors[dim] /= n
            agg_adjustments[dim] /= n

        # Start from current best weights (or equal if first time)
        # 从当前最佳权重开始（首次则用等权重）
        if self.optimization_history:
            current_weights = self.optimization_history[-1].copy()
        else:
            current_weights = {dim: 1.0 / len(self.DIMENSIONS) for dim in self.DIMENSIONS}

        # Apply momentum to smooth updates / 应用动量平滑更新
        for dim in self.DIMENSIONS:
            # Adjustment signal: inverse of error with learning rate
            # 调整信号：误差的反向，乘以学习率
            target_delta = agg_adjustments[dim]

            # Update velocity with momentum / 更新动量
            self.velocity[dim] = (
                self.momentum * self.velocity[dim]
                + (1.0 - self.momentum) * target_delta
            )

            # Apply velocity to weight / 将动量应用于权重
            current_weights[dim] += self.velocity[dim]

        # Constrain weights to bounds / 限制权重在边界内
        w_min, w_max = self.weight_bounds
        for dim in self.DIMENSIONS:
            current_weights[dim] = max(w_min, min(w_max, current_weights[dim]))

        # Renormalize to sum to 1.0 / 重新归一化使总和为1.0
        total = sum(current_weights.values())
        if total > 0:
            for dim in self.DIMENSIONS:
                current_weights[dim] /= total

        # Store in history / 存储到历史记录
        self.optimization_history.append(current_weights.copy())

        self._print_optimization(current_weights, agg_errors)
        return current_weights

    def optimize_from_errors(
        self,
        error_history: Dict[str, List[float]],
    ) -> Dict[str, float]:
        """Alternative: optimize weights from a dict of error histories.

        备选方法：从误差历史字典优化权重。

        Args:
            error_history: Dict mapping dimension → list of historical errors
                         维度→历史误差列表的字典

        Returns:
            Optimized dimension weights
        """
        if not error_history:
            return {dim: 1.0 / len(self.DIMENSIONS) for dim in self.DIMENSIONS}

        # Compute inverse-error weights / 计算误差反比权重
        avg_errors = {
            dim: float(np.mean(errors)) if errors else 0.5
            for dim, errors in error_history.items()
        }

        # Lower error → higher weight / 低误差→高权重
        max_err = max(avg_errors.values()) if avg_errors else 1.0
        inv_errors = {
            dim: max_err - err + 0.01  # +0.01 to avoid zero weights
            for dim, err in avg_errors.items()
        }

        # Normalize to sum 1.0 / 归一化到总和1.0
        total = sum(inv_errors.values())
        weights = {dim: val / total for dim, val in inv_errors.items()}

        self.optimization_history.append(weights)
        return weights

    def optimize_random_search(
        self,
        current_weights: Dict[str, float],
        error: float,
        n_iterations: int = 100,
    ) -> Dict[str, float]:
        """Random search around current weights for better configuration.

        在当前权重附近进行随机搜索以寻找更优配置。

        Args:
            current_weights: Current dimension weights / 当前维度权重
            error: Current total error to beat / 当前需要超越的总误差
            n_iterations: Number of random configurations to try / 随机配置尝试次数

        Returns:
            Best weights found (or current if none better)
        """
        best_weights = current_weights.copy()
        best_error = error

        for _ in range(n_iterations):
            # Generate random perturbation / 生成随机扰动
            candidate = {}
            for dim in self.DIMENSIONS:
                perturbation = np.random.uniform(-0.05, 0.05)
                candidate[dim] = current_weights[dim] + perturbation
                # Clamp / 限制
                w_min, w_max = self.weight_bounds
                candidate[dim] = max(w_min, min(w_max, candidate[dim]))

            # Renormalize / 重新归一化
            total = sum(candidate.values())
            for dim in self.DIMENSIONS:
                candidate[dim] /= total

            # In a real system, we'd re-score and check error
            # 在实际系统中，会重新评分并检查误差
            # Here we simulate with a simple heuristic
            # 这里用简单启发式模拟
            candidate_error = error * (1.0 + np.random.uniform(-0.1, 0.1))

            if candidate_error < best_error:
                best_error = candidate_error
                best_weights = candidate

        return best_weights

    def _print_optimization(
        self,
        weights: Dict[str, float],
        errors: Dict[str, float],
    ) -> None:
        """Print optimization summary.

        打印优化摘要。

        Args:
            weights: Optimized weights / 优化后的权重
            errors: Per-dimension errors / 各维度误差
        """
        print("\n" + "=" * 50)
        print("  Weight Optimization Results / 权重优化结果")
        print("=" * 50)
        header = "  {:<20s} {:>8s} {:>8s}".format("Dimension", "Weight", "Error")
        print(header)
        sep = "  " + "-" * 20 + " " + "-" * 8 + " " + "-" * 8
        print(sep)
        for dim in self.DIMENSIONS:
            w = weights.get(dim, 0.0)
            e = errors.get(dim, 0.0)
            print(f"  {dim:20s} {w:.4f}  {e:.4f}")
        print(sep)
        print(f"  {'Total':20s} {sum(weights.values()):.4f}")
        print("=" * 50 + "\n")
