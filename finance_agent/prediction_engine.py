"""
Core prediction engine for FinanceAgent.

Implements the 8-dimensional weighted scoring system for stock predictions.
Supports self-adaptive weights loaded from model_state.json, universe loading,
scoring, ranking, top-N selection, and output in JSONL/CSV formats.

FinanceAgent 核心预测引擎
实现8维加权评分系统，支持自适应权重、股票池加载、评分排序和多种格式输出。
"""

import csv
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class StockScore:
    """Represents a scored stock prediction result.

    表示一个评分后的股票预测结果。

    Attributes:
        ticker: Stock ticker symbol / 股票代码
        sector: Industry sector / 所属行业
        total_score: Weighted aggregate score / 加权总分
        dimension_scores: Per-dimension scores / 各维度得分
        rank: Ranking position / 排名位置
        timestamp: Prediction timestamp / 预测时间戳
    """
    ticker: str
    sector: str = ""
    total_score: float = 0.0
    dimension_scores: Dict[str, float] = field(default_factory=dict)
    rank: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a flat dictionary for CSV/JSONL output.

        转换为扁平字典以用于CSV/JSONL输出。
        """
        result = {
            "ticker": self.ticker,
            "sector": self.sector,
            "total_score": round(self.total_score, 6),
            "rank": self.rank,
            "timestamp": self.timestamp,
        }
        for dim, score in self.dimension_scores.items():
            result[f"score_{dim}"] = round(score, 6)
        return result


class PredictionEngine:
    """Core prediction engine with 8-dimensional weighted scoring.

    核心预测引擎，使用8维加权评分系统。

    The engine scores stocks across 8 orthogonal dimensions, applies
    configurable weights, ranks results, and supports top-N selection
    with multiple output formats.

    Features:
    - 8-dimensional scoring with self-adaptive weights
    - Universe loading from JSON
    - Score normalization and ranking
    - JSONL and CSV output
    - Model state persistence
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

    def __init__(self, config: Optional["Config"] = None) -> None:  # noqa: F821
        """Initialize the prediction engine.

        初始化预测引擎。

        Args:
            config: Config instance. If None, uses default configuration.
                    配置实例，若为None则使用默认配置。
        """
        # Late import to avoid circular dependency
        # 延迟导入以避免循环依赖
        from .config import Config

        self.config = config if config is not None else Config()
        self.universe: List[Dict[str, Any]] = []
        self.state: Dict[str, Any] = {}
        self._load_state()
        self.load_universe()

    # ------------------------------------------------------------------
    # Universe Management / 股票池管理
    # ------------------------------------------------------------------

    def load_universe(self, path: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load stock universe from a JSON file.

        从JSON文件加载股票池。

        The universe file should be a JSON array of objects, each with at
        least a 'ticker' field. Example:
            [{"ticker": "AAPL", "sector": "Technology", "price": 175.0}]

        Args:
            path: Path to universe JSON file. Defaults to config.universe_path.

        Returns:
            List of stock universe entries
        """
        path = path or self.config.universe_path
        if not os.path.exists(path):
            print(f"[Engine] Universe file not found: {path} (股票池文件未找到)")
            print(f"[Engine] Using empty universe (使用空股票池)")
            self.universe = []
            return self.universe

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            self.universe = data.get("universe", [])
        else:
            self.universe = data

        print(
            f"[Engine] Loaded {len(self.universe)} stocks from universe "
            f"(从股票池加载了 {len(self.universe)} 只股票): "
            f"{[s.get('ticker', '?') for s in self.universe[:10]]}"
        )
        return self.universe

    # ------------------------------------------------------------------
    # Model State Persistence / 模型状态持久化
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """Load adaptive weights from model_state.json.

        从model_state.json加载自适应权重。

        If the state file exists and contains dimension_weights, those
        weights are applied to the config. Otherwise, defaults are kept.
        """
        if not os.path.exists(self.config.state_path):
            print(
                f"[Engine] No model state found at {self.config.state_path}, "
                f"using default weights (未找到模型状态，使用默认权重)"
            )
            self.state = {"dimension_weights": self.config.dimension_weights.copy()}
            return

        try:
            with open(self.config.state_path, "r", encoding="utf-8") as f:
                self.state = json.load(f)

            saved_weights = self.state.get("dimension_weights")
            if saved_weights and self._validate_weights(saved_weights):
                self.config.dimension_weights.update(saved_weights)
                print(
                    f"[Engine] Loaded adaptive weights from state "
                    f"(从状态文件加载了自适应权重)"
                )
            else:
                print(
                    f"[Engine] State file found but weights invalid, "
                    f"using defaults (状态文件存在但权重无效，使用默认值)"
                )
        except (json.JSONDecodeError, IOError) as e:
            print(
                f"[Engine] Failed to load state: {e}, using defaults "
                f"(加载状态失败，使用默认值)"
            )
            self.state = {"dimension_weights": self.config.dimension_weights.copy()}

    def save_state(self, path: Optional[str] = None) -> None:
        """Save current model state (including adaptive weights).

        保存当前模型状态（包括自适应权重）。

        Args:
            path: Output path. Defaults to config.state_path.
        """
        path = path or self.config.state_path
        self.state["dimension_weights"] = self.config.dimension_weights
        self.state["updated_at"] = datetime.now().isoformat()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
        print(f"[Engine] Model state saved to {path} (模型状态已保存)")

    # ------------------------------------------------------------------
    # Scoring Logic / 评分逻辑
    # ------------------------------------------------------------------

    def _validate_weights(self, weights: Dict[str, float]) -> bool:
        """Validate that dimension weights are well-formed.

        验证维度权重格式是否正确。

        Args:
            weights: Dimension weights dict to validate

        Returns:
            True if valid, False otherwise
        """
        if not isinstance(weights, dict):
            return False
        if set(weights.keys()) != set(self.DIMENSIONS):
            return False
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            return False
        return all(isinstance(v, (int, float)) and v >= 0 for v in weights.values())

    def _score_stock(self, entry: Dict[str, Any]) -> StockScore:
        """Score a single stock across all 8 dimensions.

        对单只股票进行8个维度的全面评分。

        Each dimension produces a normalized score in [0, 1]. These are
        combined using the configured weights to produce a total_score.

        每个维度产出 [0, 1] 范围内的归一化分数，使用配置的权重加权求和。

        Args:
            entry: Stock universe entry with ticker, sector, and optional data

        Returns:
            StockScore with per-dimension and total scores
        """
        ticker = entry.get("ticker", "UNKNOWN")
        sector = entry.get("sector", "Unknown")
        price = entry.get("price", 100.0)

        # Dimension 1: Market Environment / 市场环境
        # Scores based on broader market conditions (simulated here)
        # 基于宏观市场环境评分（此处为模拟）
        market_env_score = self._score_market_environment(entry)

        # Dimension 2: News Sentiment / 新闻情绪
        # NLP-driven sentiment from news and social media
        # 基于新闻和社交媒体的自然语言处理情绪分析
        news_sentiment_score = self._score_news_sentiment(entry)

        # Dimension 3: Price Momentum / 价格动量
        # Short/medium-term price trend strength
        # 短中期价格趋势强度
        price_momentum_score = self._score_price_momentum(entry)

        # Dimension 4: Volume / 交易量
        # Trading volume patterns and anomalies
        # 交易量模式和异常检测
        volume_score = self._score_volume(entry)

        # Dimension 5: Risk Inverse / 反向风险
        # Lower volatility yields higher scores
        # 低波动性产生高分数
        risk_inverse_score = self._score_risk_inverse(entry)

        # Dimension 6: Sector Tailwind / 行业表现
        # Industry/sector-level performance boost
        # 行业级表现加成
        sector_tailwind_score = self._score_sector_tailwind(entry)

        # Dimension 7: Market Catalyst / 市场催化剂
        # Upcoming events, earnings, product launches
        # 即将到来的事件、财报、产品发布
        market_catalyst_score = self._score_market_catalyst(entry)

        # Dimension 8: Vault Knowledge / 专有知识
        # Proprietary/research-driven insights
        # 专有研究驱动的见解
        vault_knowledge_score = self._score_vault_knowledge(entry)

        # Aggregate dimension scores
        # 聚合各维度分数
        dimension_scores = {
            "market_env": market_env_score,
            "news_sentiment": news_sentiment_score,
            "price_momentum": price_momentum_score,
            "volume": volume_score,
            "risk_inverse": risk_inverse_score,
            "sector_tailwind": sector_tailwind_score,
            "market_catalyst": market_catalyst_score,
            "vault_knowledge": vault_knowledge_score,
        }

        # Weighted sum to compute total score
        # 加权求和计算总分
        total_score = sum(
            dimension_scores[dim] * self.config.dimension_weights.get(dim, 0.0)
            for dim in self.DIMENSIONS
        )

        return StockScore(
            ticker=ticker,
            sector=sector,
            total_score=total_score,
            dimension_scores=dimension_scores,
        )

    def _score_market_environment(self, entry: Dict[str, Any]) -> float:
        """Score dimension: market environment.

        评分维度：市场环境。
        Evaluates broader market conditions, interest rates, economic indicators.
        评估宏观市场状况、利率、经济指标。

        Simulated: uses price as proxy with sigmoid normalization.
        """
        price = entry.get("price", 100.0)
        # Normalize: sigmoid-like function mapping price range to [0, 1]
        # 归一化：使用类sigmoid函数将价格映射到[0, 1]
        return float(1.0 / (1.0 + np.exp(-price / 100.0 + 1.0)))

    def _score_news_sentiment(self, entry: Dict[str, Any]) -> float:
        """Score dimension: news sentiment.

        评分维度：新闻情绪。
        Analyzes sentiment from news articles and social media.
        分析新闻文章和社交媒体的情绪。

        Simulated: uses a mock sentiment field or defaults to 0.5.
        """
        sentiment = entry.get("sentiment", None)
        if sentiment is not None:
            return max(0.0, min(1.0, float(sentiment)))
        # Default neutral sentiment / 默认中性情绪
        return 0.5

    def _score_price_momentum(self, entry: Dict[str, Any]) -> float:
        """Score dimension: price momentum.

        评分维度：价格动量。
        Measures short and medium-term price trend strength.
        衡量短中期价格趋势强度。

        Simulated: uses mock momentum or computes from price history.
        """
        momentum = entry.get("momentum", None)
        if momentum is not None:
            # Clamp to [0, 1] / 限制在 [0, 1] 范围内
            return max(0.0, min(1.0, float(momentum)))
        # Default moderate momentum / 默认中等动量
        return 0.5

    def _score_volume(self, entry: Dict[str, Any]) -> float:
        """Score dimension: trading volume.

        评分维度：交易量。
        Evaluates volume patterns, unusual activity, and trend confirmation.
        评估交易量模式、异常活动和趋势确认。

        Simulated: uses a mock volume_score or defaults.
        """
        volume_score = entry.get("volume_score", None)
        if volume_score is not None:
            return max(0.0, min(1.0, float(volume_score)))
        return 0.5

    def _score_risk_inverse(self, entry: Dict[str, Any]) -> float:
        """Score dimension: inverse risk.

        评分维度：反向风险。
        Lower volatility / beta means higher score (safer investments).
        低波动性/贝塔值意味着高分（更安全的投资）。

        Simulated: uses mock volatility or beta values.
        """
        volatility = entry.get("volatility", 0.3)
        # Inverse relationship: lower volatility = higher score
        # 反向关系：低波动性 = 高分数
        vol_clamped = max(0.01, min(1.0, float(volatility)))
        return float(1.0 - vol_clamped)

    def _score_sector_tailwind(self, entry: Dict[str, Any]) -> float:
        """Score dimension: sector tailwind.

        评分维度：行业表现。
        Boost from strong sector/industry performance.
        行业/板块强劲表现带来的加成。

        Simulated: uses sector from universe entry.
        """
        sector = entry.get("sector", "Unknown")
        sector_boost = entry.get("sector_boost", None)
        if sector_boost is not None:
            return max(0.0, min(1.0, float(sector_boost)))
        # Technology sector gets slight default boost for demonstration
        # 科技行业在演示中获得轻微默认加成
        if sector.lower() in ("technology", "tech"):
            return 0.6
        return 0.5

    def _score_market_catalyst(self, entry: Dict[str, Any]) -> float:
        """Score dimension: market catalyst.

        评分维度：市场催化剂。
        Upcoming events like earnings, product launches, regulatory decisions.
        即将到来的事件如财报、产品发布、监管决策。

        Simulated: uses a catalyst_score field.
        """
        catalyst = entry.get("catalyst_score", None)
        if catalyst is not None:
            return max(0.0, min(1.0, float(catalyst)))
        return 0.5

    def _score_vault_knowledge(self, entry: Dict[str, Any]) -> float:
        """Score dimension: vault knowledge.

        评分维度：专有知识。
        Proprietary research insights, alternative data, deep analysis.
        专有研究见解、另类数据、深度分析。

        Simulated: uses a vault_score field.
        """
        vault = entry.get("vault_score", None)
        if vault is not None:
            return max(0.0, min(1.0, float(vault)))
        return 0.5

    # ------------------------------------------------------------------
    # Ranking and Selection / 排序与选择
    # ------------------------------------------------------------------

    def _rank_scores(self, scores: List[StockScore]) -> List[StockScore]:
        """Rank scored stocks by total_score descending.

        按总分降序排列评分后的股票。

        Args:
            scores: List of scored stocks

        Returns:
            Ranked list (highest score first)
        """
        sorted_scores = sorted(scores, key=lambda s: s.total_score, reverse=True)
        for i, score in enumerate(sorted_scores):
            score.rank = i + 1
        return sorted_scores

    def select_top_n(self, scores: List[StockScore], n: Optional[int] = None) -> List[StockScore]:
        """Select the top N scored stocks.

        选择得分最高的N只股票。

        Args:
            scores: List of scored stocks
            n: Number to select. Defaults to config.top_n.

        Returns:
            Top N ranked stocks
        """
        n = n or self.config.top_n
        ranked = self._rank_scores(scores)
        return ranked[:n]

    # ------------------------------------------------------------------
    # Output / 输出
    # ------------------------------------------------------------------

    def to_dataframe(self, scores: List[StockScore]) -> pd.DataFrame:
        """Convert scored stocks to a pandas DataFrame.

        将评分结果转换为pandas DataFrame。

        Args:
            scores: List of scored stocks

        Returns:
            DataFrame with all score columns
        """
        records = [s.to_dict() for s in scores]
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values("rank")
        return df

    def to_jsonl(self, scores: List[StockScore], path: str) -> None:
        """Write scored stocks to a JSONL file.

        将评分结果写入JSONL文件。

        Args:
            scores: List of scored stocks
            path: Output file path
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for score in scores:
                f.write(json.dumps(score.to_dict(), ensure_ascii=False) + "\n")
        print(f"[Engine] Results saved to JSONL: {path} (结果已保存到JSONL)")

    def to_csv(self, scores: List[StockScore], path: str) -> None:
        """Write scored stocks to a CSV file.

        将评分结果写入CSV文件。

        Args:
            scores: List of scored stocks
            path: Output file path
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df = self.to_dataframe(scores)
        df.to_csv(path, index=False)
        print(f"[Engine] Results saved to CSV: {path} (结果已保存到CSV)")

    # ------------------------------------------------------------------
    # Main Execution / 主执行流程
    # ------------------------------------------------------------------

    def run(
        self,
        universe_path: Optional[str] = None,
        top_n: Optional[int] = None,
        output_prefix: Optional[str] = None,
    ) -> pd.DataFrame:
        """Run the full prediction pipeline.

        运行完整的预测流程。

        Steps:
        1. Load universe / 加载股票池
        2. Score all stocks / 对所有股票评分
        3. Rank and select top N / 排序并选出前N只
        4. Output results / 输出结果

        Args:
            universe_path: Override universe file path
            top_n: Override top N selection count
            output_prefix: Prefix for output files (without extension)

        Returns:
            DataFrame with complete prediction results
        """
        print("=" * 60)
        print(f"  FinanceAgent Prediction Engine v0.1.0")
        print(f"  金融智能体预测引擎 v0.1.0")
        print(f"  Started at: {datetime.now().isoformat()}")
        print("=" * 60)

        # Step 1: Load universe / 加载股票池
        if universe_path:
            self.load_universe(universe_path)

        if not self.universe:
            print("[Engine] No stocks in universe to score (股票池为空，无法评分)")
            return pd.DataFrame()

        print(
            f"[Engine] Scoring {len(self.universe)} stocks across "
            f"{len(self.DIMENSIONS)} dimensions"
        )
        print(
            f"[Engine] 对 {len(self.universe)} 只股票进行 "
            f"{len(self.DIMENSIONS)} 个维度的评分"
        )

        # Step 2: Score all stocks / 对所有股票评分
        scores: List[StockScore] = []
        for entry in self.universe:
            stock_score = self._score_stock(entry)
            scores.append(stock_score)

        # Step 3: Rank and select top N / 排序并选出前N只
        top_scores = self.select_top_n(scores, n=top_n)
        df = self.to_dataframe(top_scores)

        print(f"\n[Engine] Top {len(top_scores)} Predictions:")
        print(f"[Engine] 前 {len(top_scores)} 名预测:")
        print("-" * 60)
        for _, row in df.iterrows():
            dims = " | ".join(
                f"{c.split('_', 1)[1]}: {row[c]:.3f}"
                for c in df.columns if c.startswith("score_")
            )
            print(
                f"  #{int(row['rank'])} {row['ticker']:6s} "
                f"Score: {row['total_score']:.4f}  [{dims}]"
            )
        print("-" * 60)

        # Step 4: Output results / 输出结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = output_prefix or f"predictions_{timestamp}"
        jsonl_path = os.path.join(self.config.output_dir, f"{prefix}.jsonl")
        csv_path = os.path.join(self.config.output_dir, f"{prefix}.csv")

        self.to_jsonl(top_scores, jsonl_path)
        self.to_csv(top_scores, csv_path)

        return df

    def predict(self, ticker: str) -> Optional[StockScore]:
        """Score a single ticker by looking it up in the universe.

        通过查找股票池对单个股票代码进行评分。

        Args:
            ticker: Stock ticker symbol to score

        Returns:
            StockScore if found, None otherwise
        """
        for entry in self.universe:
            if entry.get("ticker", "").upper() == ticker.upper():
                return self._score_stock(entry)
        print(f"[Engine] Ticker {ticker} not found in universe (股票代码未找到)")
        return None
