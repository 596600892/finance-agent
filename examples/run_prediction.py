"""
Example script showing how to use FinanceAgent for stock predictions.

演示如何使用 FinanceAgent 进行股票预测的示例脚本。

This example demonstrates:
1. Initializing the prediction engine / 初始化预测引擎
2. Running predictions with default universe / 使用默认股票池运行预测
3. Reviewing predictions against actuals / 对比实际数据审查预测
4. Learning from errors and optimizing weights / 从误差中学习并优化权重
5. Saving/loading model state / 保存/加载模型状态
"""

import os
import sys

# Add parent directory to path so we can import finance_agent
# 将父目录加入路径以便导入 finance_agent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import FinanceAgent modules / 导入 FinanceAgent 模块
from finance_agent import (
    Config,
    PredictionEngine,
    ReviewEngine,
    ErrorLearner,
    WeightOptimizer,
)


def main() -> None:
    """Run a complete prediction pipeline example.

    运行一个完整的预测流程示例。
    """
    print("=" * 60)
    print("  FinanceAgent - Example Pipeline")
    print("  金融智能体 - 示例流程")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Configuration / 第一步：配置
    # ------------------------------------------------------------------
    print("\n[Step 1] Initializing configuration (初始化配置)...")

    # Custom dimension weights — you can adjust these based on market conditions
    # 自定义维度权重——可根据市场状况调整
    custom_weights = {
        "market_env": 0.20,        # Higher emphasis on market environment / 更重视市场环境
        "news_sentiment": 0.15,
        "price_momentum": 0.15,
        "volume": 0.10,
        "risk_inverse": 0.08,      # Lower risk tolerance / 较低风险容忍度
        "sector_tailwind": 0.10,
        "market_catalyst": 0.12,
        "vault_knowledge": 0.10,
    }

    config = Config(
        dimension_weights=custom_weights,
        top_n=3,                   # Select top 3 predictions / 选择前3名预测
        output_dir="./output",
    )

    print(f"  Config: top_n={config.top_n}, weights={config.dimension_weights}")

    # ------------------------------------------------------------------
    # Step 2: Run Predictions / 第二步：运行预测
    # ------------------------------------------------------------------
    print("\n[Step 2] Running predictions (运行预测)...")

    engine = PredictionEngine(config=config)
    predictions = engine.run(top_n=config.top_n)

    if predictions.empty:
        print("[!] No predictions generated (未生成预测)")
        return

    print(f"\n  Predictions DataFrame:")
    print(predictions.to_string(index=False))

    # ------------------------------------------------------------------
    # Step 3: Review Against Actuals / 第三步：对比实际数据审查
    # ------------------------------------------------------------------
    print("\n[Step 3] Reviewing predictions (审查预测)...")

    reviewer = ReviewEngine()

    # Fetch simulated actual market data / 获取模拟的实际市场数据
    actuals = reviewer.fetch_actuals(predictions["ticker"].tolist())

    # Review predictions vs actuals / 对比预测值与实际值
    metrics = reviewer.review(predictions, actuals)

    print(f"  Review accuracy: {metrics.accuracy:.4f}")
    print(f"  Review MAE:      {metrics.mae:.4f}")

    # ------------------------------------------------------------------
    # Step 4: Learn from Errors / 第四步：从误差中学习
    # ------------------------------------------------------------------
    print("\n[Step 4] Learning from errors (从误差中学习)...")

    learner = ErrorLearner(learning_rate=0.05)
    error_report = learner.compute_errors(predictions, actuals)

    print(f"  Total error: {error_report.total_error:.4f}")
    print(f"  Worst dimension: {max(error_report.dimension_errors, key=error_report.dimension_errors.get)}")

    # ------------------------------------------------------------------
    # Step 5: Optimize Weights / 第五步：优化权重
    # ------------------------------------------------------------------
    print("\n[Step 5] Optimizing weights (优化权重)...")

    optimizer = WeightOptimizer(learning_rate=0.1, momentum=0.3)
    new_weights = optimizer.optimize([error_report])

    print(f"  Old weights: {config.dimension_weights}")
    print(f"  New weights: {new_weights}")

    # Apply new weights / 应用新权重
    config.dimension_weights = new_weights

    # ------------------------------------------------------------------
    # Step 6: Save State / 第六步：保存状态
    # ------------------------------------------------------------------
    print("\n[Step 6] Saving model state (保存模型状态)...")

    engine.save_state()

    # ------------------------------------------------------------------
    # Step 7: Run with Optimized Weights / 第七步：使用优化权重重新运行
    # ------------------------------------------------------------------
    print("\n[Step 7] Re-running with optimized weights (使用优化权重重新运行)...")

    engine2 = PredictionEngine(config=config)
    improved_predictions = engine2.run(top_n=config.top_n)

    print(f"\n  Improved Predictions:")
    print(improved_predictions.to_string(index=False))

    # ------------------------------------------------------------------
    # Summary / 总结
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Pipeline Complete! / 流程完成！")
    print("=" * 60)
    print(f"  ✓ Generated {len(predictions)} initial predictions")
    print(f"  ✓ Reviewed and computed error metrics")
    print(f"  ✓ Optimized weights: {dict(sorted(new_weights.items()))}")
    print(f"  ✓ Saved model state to model_state.json")
    print(f"  ✓ Output files saved in ./output/")
    print("=" * 60)
    print("\nTry modifying the universe.json file in data/ to add your own stocks!")
    print("尝试修改 data/universe.json 文件来添加您自己的股票！")


if __name__ == "__main__":
    main()
