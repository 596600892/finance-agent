"""
Configuration module for FinanceAgent.

Holds all system-level settings including dimension weights,
file paths, output preferences, and runtime parameters.

finance-agent 配置模块
包含维度权重、文件路径、输出偏好和运行时参数等系统级设置。
"""

import json
import os
from typing import Dict, Optional


class Config:
    """Central configuration for the FinanceAgent prediction system.

    FinanceAgent 预测系统的中心配置类。
    Manages dimension weights, file paths, and runtime parameters.
    管理维度权重、文件路径和运行时参数。
    """

    # Default 8-dimensional weights
    # 默认的8个维度权重配置
    DEFAULT_DIMENSION_WEIGHTS: Dict[str, float] = {
        "market_env": 0.15,        # Market environment / 市场环境
        "news_sentiment": 0.15,    # News sentiment / 新闻情绪
        "price_momentum": 0.15,    # Price momentum / 价格动量
        "volume": 0.10,            # Trading volume / 交易量
        "risk_inverse": 0.10,      # Inverse risk (low vol = good) / 反向风险
        "sector_tailwind": 0.10,   # Sector performance / 行业表现
        "market_catalyst": 0.10,   # Upcoming catalysts / 市场催化剂
        "vault_knowledge": 0.15,   # Proprietary insights / 专有知识
    }

    # Default paths relative to project root
    # 相对于项目根目录的默认路径
    DEFAULT_UNIVERSE_PATH: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "universe.json",
    )
    DEFAULT_STATE_PATH: str = "model_state.json"
    DEFAULT_OUTPUT_DIR: str = "output"

    def __init__(
        self,
        dimension_weights: Optional[Dict[str, float]] = None,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        top_n: int = 5,
        universe_path: Optional[str] = None,
        state_path: str = DEFAULT_STATE_PATH,
        epsilon: float = 1e-8,
    ) -> None:
        """Initialize configuration.

        Args:
            dimension_weights: 8-dimension weights dict (defaults to equal weighting)
            output_dir: Directory for prediction outputs
            top_n: Number of top predictions to select
            universe_path: Path to universe JSON file
            state_path: Path to model state JSON file
            epsilon: Small value for numerical stability
        """
        self.dimension_weights: Dict[str, float] = (
            dimension_weights if dimension_weights
            else self.DEFAULT_DIMENSION_WEIGHTS.copy()
        )
        self.output_dir: str = output_dir
        self.top_n: int = top_n
        self.universe_path: str = universe_path or self.DEFAULT_UNIVERSE_PATH
        self.state_path: str = state_path
        self.epsilon: float = epsilon

        # Validate dimension weights sum to ~1.0
        # 验证维度权重之和约等于1.0
        total = sum(self.dimension_weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Dimension weights must sum to 1.0, got {total:.4f} "
                f"(差值过大: 维度权重之和应为1.0)"
            )

        # Validate all 8 dimensions are present
        # 验证所有8个维度均已包含
        expected = set(self.DEFAULT_DIMENSION_WEIGHTS.keys())
        provided = set(self.dimension_weights.keys())
        if expected != provided:
            missing = expected - provided
            extra = provided - expected
            msg_parts = []
            if missing:
                msg_parts.append(f"missing: {missing} (缺少)")
            if extra:
                msg_parts.append(f"unexpected: {extra} (多余)")
            raise ValueError(
                f"Dimension mismatch: {'; '.join(msg_parts)}. "
                f"Expected 8 dimensions: {sorted(expected)}"
            )

        # Create output directory if it doesn't exist
        # 若输出目录不存在则创建
        os.makedirs(self.output_dir, exist_ok=True)

    def save(self, path: str) -> None:
        """Save configuration to a JSON file.

        将配置保存到JSON文件。

        Args:
            path: Path to save the configuration
        """
        config_dict = {
            "dimension_weights": self.dimension_weights,
            "output_dir": self.output_dir,
            "top_n": self.top_n,
            "universe_path": self.universe_path,
            "state_path": self.state_path,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        print(f"[Config] Configuration saved to {path} (配置已保存)")

    @classmethod
    def load(cls, path: str) -> "Config":
        """Load configuration from a JSON file.

        从JSON文件加载配置。

        Args:
            path: Path to the configuration JSON file

        Returns:
            Config instance with loaded settings
        """
        with open(path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(
            dimension_weights=config_dict.get("dimension_weights"),
            output_dir=config_dict.get("output_dir", cls.DEFAULT_OUTPUT_DIR),
            top_n=config_dict.get("top_n", 5),
            universe_path=config_dict.get("universe_path"),
            state_path=config_dict.get("state_path", cls.DEFAULT_STATE_PATH),
        )

    def __repr__(self) -> str:
        """Human-readable representation."""
        dims = ", ".join(
            f"{k}={v:.3f}" for k, v in self.dimension_weights.items()
        )
        return (
            f"Config(top_n={self.top_n}, output={self.output_dir}, "
            f"weights=[{dims}])"
        )
