<div align="center">
  <h1>📈 FinanceAgent</h1>
  <p><strong>AI-powered multi-dimensional stock prediction engine</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python 3.8+"></a>
    <a href="https://github.com/596600892/finance-agent"><img src="https://img.shields.io/badge/status-alpha-orange.svg" alt="Status Alpha"></a>
  </p>
</div>

---

## 📋 Overview

**FinanceAgent** is a self-adaptive AI financial prediction engine that evaluates stocks across **8 orthogonal dimensions** to generate ranked predictions. Unlike single-factor models, FinanceAgent uses a multi-dimensional weighted scoring system that self-optimizes over time through error feedback learning.

### Core Philosophy

> "Markets are multi-dimensional. Your predictions should be too."

FinanceAgent treats stock prediction as a **multi-factor optimization problem** — each stock is scored across 8 distinct dimensions, weighted dynamically based on historical prediction accuracy. The system continuously learns from its mistakes, adjusting dimension weights to improve future predictions.

---

## 🏗 Architecture: 8-Dimensional Factor Analysis

```
┌─────────────────────────────────────────────────────────┐
│                    Prediction Engine                       │
│  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐  │
│  │Market│ │News  │ │Price │ │Volume│ │Risk  │ │Sector│  │
│  │ Env  │ │Sent. │ │Moment│ │      │ │Inverse│ │Tail. │  │
│  └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘  │
│     │        │        │        │        │        │       │
│  ┌──┴────────┴────────┴────────┴────────┴────────┴───┐   │
│  │              Weighted Score Aggregation            │   │
│  └───────────────────────┬───────────────────────────┘   │
│                          │                               │
│  ┌───────────────────────┴───────────────────────────┐   │
│  │              Ranked Predictions                    │   │
│  └───────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### The 8 Dimensions

| # | Dimension | Description |
|---|-----------|-------------|
| 1 | **market_env** | Broader market environment & macroeconomic conditions |
| 2 | **news_sentiment** | NLP-driven sentiment from news and social media |
| 3 | **price_momentum** | Short/medium-term price trend analysis |
| 4 | **volume** | Trading volume patterns and anomalies |
| 5 | **risk_inverse** | Inverse risk — lower volatility = higher score |
| 6 | **sector_tailwind** | Industry/sector-level performance boost |
| 7 | **market_catalyst** | Upcoming events, earnings, product launches |
| 8 | **vault_knowledge** | Proprietary/research-driven insights |

### Self-Adaptive Weighting

Weights are not static — they evolve through the **error-learning loop**:

1. ⚡ Engine predicts top N stocks with current weights
2. 📊 Review engine compares predictions vs actual market performance
3. 🔬 Error learner computes prediction errors per dimension
4. ⚖️ Weight optimizer adjusts dimension weights to minimize errors
5. 🔄 Updated weights feed back into the next prediction cycle

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/596600892/finance-agent.git
cd finance-agent

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```python
from finance_agent import PredictionEngine

# Initialize with default configuration
engine = PredictionEngine()

# Load universe and run predictions
predictions = engine.run()
print(predictions.head())
```

### Running the Example

```bash
python examples/run_prediction.py
```

### Running Tests

```bash
python -m pytest tests/
```

---

## 📖 API Documentation

### FinanceAgent Package

#### `finance_agent.config.Config`

Configuration class holding all system parameters.

```python
Config(
    dimension_weights: dict[str, float] = None,  # 8-dimension weights
    output_dir: str = "./output",                 # Output directory
    top_n: int = 5,                               # Top N predictions
    universe_path: str = None,                     # Path to universe.json
)
```

#### `finance_agent.prediction_engine.PredictionEngine`

Core engine that scores and ranks stocks.

```python
engine = PredictionEngine(config: Config = None)

engine.run()                    # Run full prediction cycle → pd.DataFrame
engine.predict(ticker: str)     # Score single ticker → dict
engine.load_universe(path: str) # Load stock universe from JSON
```

#### `finance_agent.review_engine.ReviewEngine`

Validates predictions against actual market data.

```python
reviewer = ReviewEngine()
reviewer.review(predictions, actuals)  # Compare predictions vs reality
```

#### `finance_agent.error_learning.ErrorLearner`

Learns from prediction errors to adapt weights.

```python
learner = ErrorLearner()
errors = learner.compute_errors(predictions, actuals)
```

#### `finance_agent.weight_optimizer.WeightOptimizer`

Optimizes dimension weights using gradient-free search.

```python
optimizer = WeightOptimizer()
new_weights = optimizer.optimize(error_history)
```

#### `finance_agent.market_scanner.MarketScanner`

Scans for market patterns and signals.

```python
scanner = MarketScanner()
patterns = scanner.scan(ticker_data)
```

---

## 💻 Example Usage

### Full Prediction Pipeline

```python
from finance_agent import PredictionEngine, ReviewEngine, ErrorLearner, WeightOptimizer

# Step 1: Run predictions
engine = PredictionEngine()
predictions = engine.run()

# Step 2: Review (after market close)
reviewer = ReviewEngine()
actuals = reviewer.fetch_actuals(predictions.index.tolist())
metrics = reviewer.review(predictions, actuals)

# Step 3: Learn from errors
learner = ErrorLearner()
errors = learner.compute_errors(predictions, actuals)

# Step 4: Optimize weights
optimizer = WeightOptimizer()
new_weights = optimizer.optimize([errors])
engine.config.dimension_weights = new_weights
engine.save_state()
```

### Custom Universe

```json
[
  {"ticker": "AAPL", "sector": "Technology", "price": 175.0},
  {"ticker": "MSFT", "sector": "Technology", "price": 330.0}
]
```

Load with:

```python
engine.load_universe("path/to/universe.json")
```

---

## 📁 Project Structure

```
finance-agent/
├── LICENSE                  # MIT License
├── README.md               # This file
├── setup.py                # Package setup
├── requirements.txt        # Dependencies
├── .gitignore              # Git ignore rules
├── finance_agent/          # Main package
│   ├── __init__.py         # Package exports
│   ├── config.py           # Configuration
│   ├── prediction_engine.py # Core prediction engine
│   ├── review_engine.py    # Prediction validation
│   ├── error_learning.py   # Adaptive error learning
│   ├── weight_optimizer.py # Dynamic weight optimizer
│   └── market_scanner.py   # Market pattern scanner
├── examples/               # Usage examples
│   └── run_prediction.py   # Full pipeline example
├── data/                   # Sample data
│   └── universe.json       # Sample stock universe
└── tests/                  # Unit tests
    └── test_prediction.py  # Prediction engine tests
```

---

## ⚖️ License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Built with ❤️ for quantitative finance</sub>
</div>
