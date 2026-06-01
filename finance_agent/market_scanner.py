"""
Market pattern scanner.

Analyzes market data to detect patterns, trends, and anomalies
that can inform the prediction engine's scoring dimensions.

市场模式扫描器
分析市场数据以检测模式、趋势和异常，为预测引擎的评分维度提供信息。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class DetectedPattern:
    """A detected market pattern or signal.

    检测到的市场模式或信号。

    Attributes:
        ticker: Stock ticker / 股票代码
        pattern_type: Type of pattern detected / 检测到的模式类型
        strength: Signal strength (0-1) / 信号强度
        description: Human-readable description / 人类可读描述
        metadata: Additional pattern data / 额外模式数据
    """
    ticker: str
    pattern_type: str
    strength: float
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScanReport:
    """Report from a market scan.

    市场扫描报告。

    Attributes:
        patterns: List of detected patterns / 检测到的模式列表
        ticker_count: Number of tickers scanned / 扫描的股票数量
        dominant_trend: Overall market trend detected / 检测到的整体市场趋势
        anomaly_count: Number of anomalies found / 发现的异常数量
    """
    patterns: List[DetectedPattern] = field(default_factory=list)
    ticker_count: int = 0
    dominant_trend: str = "neutral"
    anomaly_count: int = 0


class MarketScanner:
    """Scans market data for patterns, trends, and signals.

    扫描市场数据以发现模式、趋势和信号。

    Detects technical patterns (breakouts, reversals), volume anomalies,
    momentum shifts, and sector-level trends. Results feed into the
    prediction engine's scoring dimensions.

    检测技术形态（突破、反转）、成交量异常、动量转换和行业级趋势。
    结果输入到预测引擎的评分维度中。
    """

    # Pattern type constants / 模式类型常量
    PATTERN_BREAKOUT = "breakout"
    PATTERN_REVERSAL = "reversal"
    PATTERN_MOMENTUM_SHIFT = "momentum_shift"
    PATTERN_VOLUME_ANOMALY = "volume_anomaly"
    PATTERN_SECTOR_TREND = "sector_trend"
    PATTERN_CONSOLIDATION = "consolidation"

    def __init__(self, sensitivity: float = 0.5) -> None:
        """Initialize the market scanner.

        初始化市场扫描器。

        Args:
            sensitivity: Detection sensitivity (0-1). Higher values detect
                        more patterns but may increase false positives.
                        检测灵敏度（0-1）。值越高检测越多模式，
                        但可能增加误报。
        """
        self.sensitivity = max(0.0, min(1.0, sensitivity))
        self.scan_history: List[ScanReport] = []

    def scan(self, ticker_data: Dict[str, Dict[str, Any]]) -> ScanReport:
        """Scan market data for patterns across multiple tickers.

        扫描多个股票代码的市场数据以发现模式。

        Args:
            ticker_data: Dict mapping ticker → dict with price/volume data
                        e.g., {"AAPL": {"prices": [...], "volumes": [...], ...}}
                        股票代码→价格/成交量数据的字典

        Returns:
            ScanReport with all detected patterns
        """
        patterns: List[DetectedPattern] = []
        dominant_scores: List[str] = []
        anomalies = 0

        for ticker, data in ticker_data.items():
            # Scan for each pattern type / 扫描每种模式类型
            breakout = self._detect_breakout(ticker, data)
            if breakout:
                patterns.append(breakout)
                dominant_scores.append("bullish")

            reversal = self._detect_reversal(ticker, data)
            if reversal:
                patterns.append(reversal)
                dominant_scores.append("reversal")

            momentum = self._detect_momentum_shift(ticker, data)
            if momentum:
                patterns.append(momentum)
                dominant_scores.append("momentum")

            volume_anom = self._detect_volume_anomaly(ticker, data)
            if volume_anom:
                patterns.append(volume_anom)
                anomalies += 1
                dominant_scores.append("volume")

            consolidation = self._detect_consolidation(ticker, data)
            if consolidation:
                patterns.append(consolidation)
                dominant_scores.append("neutral")

        # Determine dominant trend / 确定主导趋势
        dominant_trend = self._determine_trend(dominant_scores)

        report = ScanReport(
            patterns=patterns,
            ticker_count=len(ticker_data),
            dominant_trend=dominant_trend,
            anomaly_count=anomalies,
        )

        self.scan_history.append(report)
        self._print_report(report)
        return report

    def _detect_breakout(
        self, ticker: str, data: Dict[str, Any]
    ) -> Optional[DetectedPattern]:
        """Detect price breakout patterns.

        检测价格突破模式。

        Args:
            ticker: Stock ticker / 股票代码
            data: Price/volume data / 价格成交量数据

        Returns:
            DetectedPattern if breakout found, None otherwise
        """
        prices = data.get("prices", [])
        if len(prices) < 20:
            return None

        # Simple breakout detection: price above recent high
        # 简单突破检测：价格突破近期高点
        recent_high = max(prices[-20:-5])
        current = prices[-1]
        threshold = 1.0 + (self.sensitivity * 0.02)  # e.g., 1.01 - 1.02

        if current >= recent_high * threshold:
            strength = min(1.0, (current / recent_high - 1.0) * 50)
            return DetectedPattern(
                ticker=ticker,
                pattern_type=self.PATTERN_BREAKOUT,
                strength=strength,
                description=f"{ticker} break above resistance at {recent_high:.2f} "
                           f"(突破阻力位)",
                metadata={"resistance": recent_high, "current": current},
            )
        return None

    def _detect_reversal(
        self, ticker: str, data: Dict[str, Any]
    ) -> Optional[DetectedPattern]:
        """Detect price reversal patterns.

        检测价格反转模式。

        Args:
            ticker: Stock ticker / 股票代码
            data: Price/volume data / 价格成交量数据

        Returns:
            DetectedPattern if reversal found, None otherwise
        """
        prices = data.get("prices", [])
        if len(prices) < 10:
            return None

        # Simple reversal: trend change in last few bars
        # 简单反转：最后几个K线的趋势变化
        recent = prices[-5:]
        if len(recent) < 5:
            return None

        first_half = np.mean(recent[:2])
        second_half = np.mean(recent[-2:])

        # Detect a change in direction / 检测方向变化
        mid = np.mean(recent)
        recent_trend = recent[-1] - recent[0]

        if abs(recent_trend) < 0.01 * mid:
            return None

        strength = min(1.0, abs(recent_trend) / (mid * 0.05))
        direction = "bullish" if recent_trend > 0 else "bearish"

        if strength > self.sensitivity:
            return DetectedPattern(
                ticker=ticker,
                pattern_type=self.PATTERN_REVERSAL,
                strength=strength,
                description=f"{ticker} potential {direction} reversal "
                           f"(潜在{'上涨' if direction == 'bullish' else '下跌'}反转)",
                metadata={"trend": recent_trend, "direction": direction},
            )
        return None

    def _detect_momentum_shift(
        self, ticker: str, data: Dict[str, Any]
    ) -> Optional[DetectedPattern]:
        """Detect momentum shifts.

        检测动量转换。

        Args:
            ticker: Stock ticker / 股票代码
            data: Price/volume data / 价格成交量数据

        Returns:
            DetectedPattern if momentum shift found, None otherwise
        """
        prices = data.get("prices", [])
        if len(prices) < 14:
            return None

        # Rate of change momentum / 变化率动量
        roc_short = (prices[-1] - prices[-5]) / (prices[-5] + 1e-8)
        roc_long = (prices[-1] - prices[-14]) / (prices[-14] + 1e-8)

        # Momentum accelerating? / 动量在加速？
        momentum_diff = roc_short - roc_long
        strength = min(1.0, abs(momentum_diff) * 10)

        if strength > self.sensitivity * 0.5:
            direction = "accelerating" if momentum_diff > 0 else "decelerating"
            return DetectedPattern(
                ticker=ticker,
                pattern_type=self.PATTERN_MOMENTUM_SHIFT,
                strength=strength,
                description=f"{ticker} momentum {direction} "
                           f"(动量{'加速' if direction == 'accelerating' else '减速'})",
                metadata={
                    "roc_short": roc_short,
                    "roc_long": roc_long,
                    "direction": direction,
                },
            )
        return None

    def _detect_volume_anomaly(
        self, ticker: str, data: Dict[str, Any]
    ) -> Optional[DetectedPattern]:
        """Detect unusual volume patterns.

        检测异常成交量模式。

        Args:
            ticker: Stock ticker / 股票代码
            data: Price/volume data / 价格成交量数据

        Returns:
            DetectedPattern if volume anomaly found, None otherwise
        """
        volumes = data.get("volumes", [])
        if len(volumes) < 20:
            return None

        avg_volume = float(np.mean(volumes[:-1]))
        if avg_volume < 1e-8:
            return None

        current_volume = volumes[-1]
        volume_ratio = current_volume / avg_volume

        if volume_ratio > 1.5 * (1.0 + self.sensitivity):
            strength = min(1.0, (volume_ratio - 1.0) / 3.0)
            return DetectedPattern(
                ticker=ticker,
                pattern_type=self.PATTERN_VOLUME_ANOMALY,
                strength=strength,
                description=f"{ticker} volume {volume_ratio:.1f}x average "
                           f"(成交量 {volume_ratio:.1f} 倍于均值)",
                metadata={"volume_ratio": volume_ratio, "avg_volume": avg_volume},
            )
        return None

    def _detect_consolidation(
        self, ticker: str, data: Dict[str, Any]
    ) -> Optional[DetectedPattern]:
        """Detect price consolidation / range-bound patterns.

        检测价格盘整/区间震荡模式。

        Args:
            ticker: Stock ticker / 股票代码
            data: Price/volume data / 价格成交量数据

        Returns:
            DetectedPattern if consolidation found, None otherwise
        """
        prices = data.get("prices", [])
        if len(prices) < 20:
            return None

        recent = prices[-10:]
        price_range = max(recent) - min(recent)
        mid = np.mean(recent)

        if mid == 0:
            return None

        range_pct = price_range / mid

        if range_pct < 0.05 * (2.0 - self.sensitivity):
            strength = 1.0 - (range_pct / 0.10)
            return DetectedPattern(
                ticker=ticker,
                pattern_type=self.PATTERN_CONSOLIDATION,
                strength=strength,
                description=f"{ticker} consolidating in tight range "
                           f"(窄幅盘整)",
                metadata={"range_pct": range_pct, "mid": mid},
            )
        return None

    def _determine_trend(self, scores: List[str]) -> str:
        """Determine dominant market trend from pattern scores.

        从模式分数确定主导市场趋势。

        Args:
            scores: List of pattern type indicators

        Returns:
            'bullish', 'bearish', 'neutral', or 'mixed'
        """
        if not scores:
            return "neutral"

        bullish_count = scores.count("bullish")
        bearish_count = scores.count("bearish")
        neutral_count = scores.count("neutral")
        total = len(scores)

        if total == 0:
            return "neutral"

        bullish_pct = bullish_count / total
        bearish_pct = bearish_count / total

        if bullish_pct > 0.6:
            return "bullish"
        elif bearish_pct > 0.6:
            return "bearish"
        elif neutral_count / total > 0.6:
            return "neutral"
        else:
            return "mixed"

    def scan_sector(
        self, sector_data: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Scan a specific sector for trends.

        扫描特定行业的趋势。

        Args:
            sector_data: Dict mapping ticker → data for stocks in a sector

        Returns:
            Sector scan results with aggregate metrics
        """
        report = self.scan(sector_data)
        tickers = list(sector_data.keys())

        avg_strength = (
            float(np.mean([p.strength for p in report.patterns]))
            if report.patterns
            else 0.0
        )

        result = {
            "tickers_scanned": len(tickers),
            "patterns_found": len(report.patterns),
            "dominant_trend": report.dominant_trend,
            "avg_pattern_strength": round(avg_strength, 4),
            "anomalies": report.anomaly_count,
            "top_tickers": tickers[:5],
        }

        print(
            f"[Scanner] Sector scan complete: {result['patterns_found']} patterns "
            f"across {result['tickers_scanned']} tickers, "
            f"trend={result['dominant_trend']}"
        )
        print(
            f"[扫描器] 行业扫描完成: {result['patterns_found']} 个模式 "
            f"覆盖 {result['tickers_scanned']} 只股票, "
            f"趋势={result['dominant_trend']}"
        )
        return result

    def _print_report(self, report: ScanReport) -> None:
        """Print a human-readable scan report.

        打印人类可读的扫描报告。

        Args:
            report: ScanReport to display
        """
        print("\n" + "=" * 50)
        print("  Market Scan Report / 市场扫描报告")
        print("=" * 50)
        print(f"  Tickers scanned:  {report.ticker_count}")
        print(f"  扫描股票数:        {report.ticker_count}")
        print(f"  Patterns found:   {len(report.patterns)}")
        print(f"  发现模式数:        {len(report.patterns)}")
        print(f"  Dominant trend:   {report.dominant_trend}")
        print(f"  主导趋势:          {report.dominant_trend}")
        print(f"  Anomalies:        {report.anomaly_count}")
        print(f"  异常数:            {report.anomaly_count}")
        if report.patterns:
            print(f"\n  Patterns / 模式:")
            for p in report.patterns[:5]:
                print(f"    [{p.pattern_type:18s}] {p.ticker:6s} "
                      f"strength={p.strength:.3f} - {p.description}")
            if len(report.patterns) > 5:
                print(f"    ... and {len(report.patterns) - 5} more")
        print("=" * 50 + "\n")
