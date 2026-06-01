"""
Unit tests for FinanceAgent prediction engine.

FinanceAgent 预测引擎的单元测试。

Tests cover:
- Config validation / 配置验证
- Universe loading / 股票池加载
- Stock scoring across all 8 dimensions / 8维度股票评分
- Ranking and top-N selection / 排序和前N名选择
- Output formatting / 输出格式
"""

import json
import os
import sys
import tempfile
import unittest
from typing import Dict, Any

# Add parent directory to path / 将父目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finance_agent import Config, PredictionEngine


class TestConfig(unittest.TestCase):
    """Tests for Config class / Config 类的测试"""

    def test_default_config(self) -> None:
        """Test that default config initializes correctly.
        测试默认配置是否正确初始化。"""
        config = Config()
        self.assertEqual(len(config.dimension_weights), 8)
        self.assertAlmostEqual(sum(config.dimension_weights.values()), 1.0, places=2)
        self.assertEqual(config.top_n, 5)

    def test_custom_weights(self) -> None:
        """Test custom dimension weights.
        测试自定义维度权重。"""
        weights = {
            "market_env": 0.20,
            "news_sentiment": 0.15,
            "price_momentum": 0.15,
            "volume": 0.10,
            "risk_inverse": 0.10,
            "sector_tailwind": 0.10,
            "market_catalyst": 0.10,
            "vault_knowledge": 0.10,
        }
        config = Config(dimension_weights=weights)
        self.assertEqual(config.dimension_weights, weights)

    def test_invalid_weight_sum(self) -> None:
        """Test that invalid weight sum raises ValueError.
        测试权重和无效时是否抛出ValueError。"""
        bad_weights = {
            "market_env": 0.6,
            "news_sentiment": 0.5,
            "price_momentum": 0.0,
            "volume": 0.0,
            "risk_inverse": 0.0,
            "sector_tailwind": 0.0,
            "market_catalyst": 0.0,
            "vault_knowledge": 0.0,
        }
        with self.assertRaises(ValueError):
            Config(dimension_weights=bad_weights)

    def test_missing_dimensions(self) -> None:
        """Test that missing dimensions raise ValueError.
        测试缺少维度时是否抛出ValueError。"""
        incomplete = {
            "market_env": 1.0,
            "news_sentiment": 0.0,
            "price_momentum": 0.0,
            "volume": 0.0,
            "risk_inverse": 0.0,
            "sector_tailwind": 0.0,
            "market_catalyst": 0.0,
            # Missing vault_knowledge
        }
        with self.assertRaises(ValueError):
            Config(dimension_weights=incomplete)

    def test_save_and_load(self) -> None:
        """Test saving and loading config to/from JSON.
        测试配置的JSON保存和加载。"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            config_path = f.name

        try:
            config = Config(top_n=3)
            config.save(config_path)

            loaded = Config.load(config_path)
            self.assertEqual(loaded.top_n, 3)
            self.assertEqual(
                loaded.dimension_weights.keys(),
                config.dimension_weights.keys(),
            )
        finally:
            if os.path.exists(config_path):
                os.unlink(config_path)


class TestUniverse(unittest.TestCase):
    """Tests for universe loading / 股票池加载测试"""

    def setUp(self) -> None:
        self.temp_universe = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        self.sample_data = {
            "description": "Test universe",
            "universe": [
                {"ticker": "AAPL", "sector": "Technology", "price": 150.0},
                {"ticker": "MSFT", "sector": "Technology", "price": 300.0},
            ],
        }
        json.dump(self.sample_data, self.temp_universe)
        self.temp_universe.close()
        self.universe_path = self.temp_universe.name

    def tearDown(self) -> None:
        if os.path.exists(self.universe_path):
            os.unlink(self.universe_path)

    def test_load_universe(self) -> None:
        """Test loading universe from JSON file.
        测试从JSON文件加载股票池。"""
        config = Config(universe_path=self.universe_path)
        engine = PredictionEngine(config=config)
        self.assertEqual(len(engine.universe), 2)
        self.assertEqual(engine.universe[0]["ticker"], "AAPL")
        self.assertEqual(engine.universe[1]["ticker"], "MSFT")

    def test_load_universe_direct(self) -> None:
        """Test load_universe method directly.
        直接测试load_universe方法。"""
        config = Config(universe_path=self.universe_path)
        engine = PredictionEngine(config=config)
        universe = engine.load_universe()
        self.assertEqual(len(universe), 2)

    def test_missing_universe_file(self) -> None:
        """Test behavior when universe file doesn't exist.
        测试股票池文件不存在时的行为。"""
        config = Config(universe_path="/nonexistent/universe.json")
        engine = PredictionEngine(config=config)
        self.assertEqual(len(engine.universe), 0)


class TestScoring(unittest.TestCase):
    """Tests for the scoring system / 评分系统测试"""

    def setUp(self) -> None:
        # Create a simple in-memory universe for testing
        # 创建用于测试的简单内存股票池
        self.temp_universe = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        self.sample_data = {
            "universe": [
                {
                    "ticker": "AAPL",
                    "sector": "Technology",
                    "price": 175.0,
                    "momentum": 0.7,
                    "sentiment": 0.6,
                    "volume_score": 0.5,
                    "volatility": 0.2,
                    "sector_boost": 0.6,
                    "catalyst_score": 0.5,
                    "vault_score": 0.7,
                },
                {
                    "ticker": "TSLA",
                    "sector": "Automotive",
                    "price": 240.0,
                    "momentum": 0.3,
                    "sentiment": 0.4,
                    "volume_score": 0.8,
                    "volatility": 0.45,
                    "sector_boost": 0.4,
                    "catalyst_score": 0.7,
                    "vault_score": 0.5,
                },
            ]
        }
        json.dump(self.sample_data, self.temp_universe)
        self.temp_universe.close()
        self.universe_path = self.temp_universe.name
        self.config = Config(universe_path=self.universe_path)
        self.engine = PredictionEngine(config=self.config)

    def tearDown(self) -> None:
        if os.path.exists(self.universe_path):
            os.unlink(self.universe_path)

    def test_score_stock_returns_all_dimensions(self) -> None:
        """Test that scoring produces all 8 dimensions.
        测试评分是否生成全部8个维度。"""
        entry = self.engine.universe[0]
        score = self.engine._score_stock(entry)
        self.assertEqual(len(score.dimension_scores), 8)
        for dim in self.engine.DIMENSIONS:
            self.assertIn(dim, score.dimension_scores)

    def test_score_in_range(self) -> None:
        """Test that all dimension scores are in [0, 1].
        测试所有维度分数是否在[0, 1]范围内。"""
        entry = self.engine.universe[0]
        score = self.engine._score_stock(entry)
        for dim, s in score.dimension_scores.items():
            self.assertGreaterEqual(s, 0.0, f"{dim} score {s} < 0")
            self.assertLessEqual(s, 1.0, f"{dim} score {s} > 1")

    def test_total_score_is_weighted_sum(self) -> None:
        """Test that total_score equals weighted sum of dimension scores.
        测试总分是否等于维度分数的加权和。"""
        entry = self.engine.universe[0]
        score = self.engine._score_stock(entry)
        expected_total = sum(
            score.dimension_scores[dim] * self.config.dimension_weights[dim]
            for dim in self.engine.DIMENSIONS
        )
        self.assertAlmostEqual(score.total_score, expected_total, places=6)

    def test_ranking_correct(self) -> None:
        """Test that ranking orders by total_score descending.
        测试排序是否按总分降序排列。"""
        scores = [self.engine._score_stock(e) for e in self.engine.universe]
        ranked = self.engine._rank_scores(scores)
        for i in range(len(ranked) - 1):
            self.assertGreaterEqual(
                ranked[i].total_score, ranked[i + 1].total_score
            )
        # Check ranks are sequential / 检查排名是否连续
        for i, s in enumerate(ranked):
            self.assertEqual(s.rank, i + 1)

    def test_select_top_n(self) -> None:
        """Test top-N selection.
        测试前N名选择。"""
        scores = [self.engine._score_stock(e) for e in self.engine.universe]
        top = self.engine.select_top_n(scores, n=1)
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0].rank, 1)

    def test_predict_single_ticker(self) -> None:
        """Test predicting a single ticker.
        测试单个股票代码的预测。"""
        score = self.engine.predict("AAPL")
        self.assertIsNotNone(score)
        if score:
            self.assertEqual(score.ticker, "AAPL")

    def test_predict_nonexistent_ticker(self) -> None:
        """Test predicting a ticker not in universe.
        测试预测不在股票池中的股票代码。"""
        score = self.engine.predict("NONEXISTENT")
        self.assertIsNone(score)

    def test_run_returns_dataframe(self) -> None:
        """Test that run() returns a DataFrame.
        测试run()是否返回DataFrame。"""
        df = self.engine.run(top_n=2)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 2)
        self.assertIn("ticker", df.columns)
        self.assertIn("total_score", df.columns)
        self.assertIn("rank", df.columns)


class TestOutput(unittest.TestCase):
    """Tests for output formatting / 输出格式测试"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.config = Config(
            universe_path="/nonexistent",
            output_dir=self.temp_dir,
        )
        self.engine = PredictionEngine(config=self.config)
        # Manually set universe for testing / 手动设置测试用股票池
        self.engine.universe = [
            {"ticker": "AAPL", "sector": "Technology", "price": 175.0},
            {"ticker": "MSFT", "sector": "Technology", "price": 330.0},
        ]

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_to_jsonl(self) -> None:
        """Test JSONL output format.
        测试JSONL输出格式。"""
        scores = [self.engine._score_stock(e) for e in self.engine.universe]
        ranked = self.engine._rank_scores(scores)
        output_path = os.path.join(self.temp_dir, "test.jsonl")
        self.engine.to_jsonl(ranked, output_path)

        self.assertTrue(os.path.exists(output_path))
        with open(output_path, "r") as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 2)
        parsed = json.loads(lines[0])
        self.assertIn("ticker", parsed)
        self.assertIn("total_score", parsed)
        self.assertIn("rank", parsed)

    def test_to_csv(self) -> None:
        """Test CSV output format.
        测试CSV输出格式。"""
        scores = [self.engine._score_stock(e) for e in self.engine.universe]
        ranked = self.engine._rank_scores(scores)
        output_path = os.path.join(self.temp_dir, "test.csv")
        self.engine.to_csv(ranked, output_path)

        self.assertTrue(os.path.exists(output_path))
        with open(output_path, "r") as f:
            header = f.readline().strip().split(",")
        self.assertIn("ticker", header)
        self.assertIn("total_score", header)
        self.assertIn("rank", header)


class TestModelState(unittest.TestCase):
    """Tests for model state persistence / 模型状态持久化测试"""

    def setUp(self) -> None:
        self.state_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        self.state_path = self.state_file.name
        self.state_data = {
            "dimension_weights": {
                "market_env": 0.20,
                "news_sentiment": 0.10,
                "price_momentum": 0.15,
                "volume": 0.10,
                "risk_inverse": 0.10,
                "sector_tailwind": 0.10,
                "market_catalyst": 0.10,
                "vault_knowledge": 0.15,
            },
            "version": "0.1.0",
        }
        json.dump(self.state_data, self.state_file)
        self.state_file.close()

    def tearDown(self) -> None:
        if os.path.exists(self.state_path):
            os.unlink(self.state_path)

    def test_load_state_weights(self) -> None:
        """Test that state weights are loaded and applied.
        测试状态权重是否被加载并应用。"""
        config = Config(
            state_path=self.state_path,
            universe_path="/nonexistent",
        )
        engine = PredictionEngine(config=config)
        # The loaded weight for news_sentiment should be 0.10, not 0.15
        # 加载的 news_sentiment 权重应为 0.10 而非 0.15
        self.assertAlmostEqual(
            engine.config.dimension_weights["news_sentiment"], 0.10
        )

    def test_save_state(self) -> None:
        """Test saving model state to JSON.
        测试将模型状态保存为JSON。"""
        output_path = os.path.join(tempfile.gettempdir(), "test_state_output.json")
        try:
            config = Config(
                state_path=output_path,
                universe_path="/nonexistent",
            )
            engine = PredictionEngine(config=config)
            engine.config.dimension_weights["market_env"] = 0.30
            engine.save_state()

            self.assertTrue(os.path.exists(output_path))
            with open(output_path, "r") as f:
                saved = json.load(f)
            self.assertIn("dimension_weights", saved)
            self.assertAlmostEqual(
                saved["dimension_weights"]["market_env"], 0.30
            )
            self.assertIn("updated_at", saved)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
