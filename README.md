I’ll inspect the repository structure and key notebooks/code, then add a complete README.md.I have enough repository structure and dependency context. I’ll draft a repository-ready README that clearly distinguishes verified features from project goals.# NexTrade

NexTrade is an open-source optimal trade execution and reinforcement-learning research project for Indian equity markets. It combines Almgren–Chriss execution theory, Gymnasium-based simulation, market-data calibration, and PPO agents to study how to liquidate positions while balancing market impact and execution risk.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/license-TBD-lightgrey.svg)](#license)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](#testing)

## Overview

The project implements:

- A closed-form Almgren–Chriss execution model
- Temporary and permanent market-impact modeling
- An efficient-frontier analysis across risk-aversion levels
- A Gymnasium-compatible reinforcement-learning environment
- PPO training using Stable-Baselines3
- NSE market-data calibration through Yahoo Finance
- Validation tests and Jupyter-based result analysis

The primary target is a sell-order execution problem: divide a fixed quantity of shares across multiple trading intervals while minimizing transaction cost and market-risk exposure.

## Key Features

### Almgren–Chriss Execution Engine

- Closed-form optimal holdings trajectory
- Discrete trade list generation
- Expected execution cost calculation
- Cost variance estimation
- Efficient-frontier generation
- Monte Carlo price-path simulation
- Numerically stable handling of high risk-aversion values
- TWAP fallback for the risk-neutral case

### Gymnasium Trading Environment

- Continuous action space for position liquidation
- Normalized observations
- Temporary and permanent impact costs
- Market-volatility state tracking
- Terminal liquidation penalty
- Configurable number of intervals and seeds
- Reward proportional to negative execution cost

### NSE Data Calibration

Downloads approximately two years of OHLCV data for ten NIFTY 50 constituent stocks:

- Reliance Industries
- TCS
- Infosys
- HDFC Bank
- Wipro
- ICICI Bank
- Axis Bank
- Tata Steel
- Bajaj Finance
- State Bank of India

The pipeline estimates:

- Daily and annualized realized volatility
- Temporary impact coefficient
- Permanent impact coefficient
- Average volume
- Average price
- Spread proxy

## Project Structure

```text
NexTrade/
├── data/
│   ├── data_pipeline.py              # NSE data fetching and calibration
│   └── calibrated_params.json        # Generated after calibration
├── engine/
│   ├── almgren_chriss.py             # Closed-form execution model
│   └── trading_env.py                # Gymnasium RL environment
├── notebooks/
│   ├── day2_validation.ipynb         # Model validation
│   ├── execution_engine_demo.ipynb   # Execution engine demonstration
│   ├── results_analysis.ipynb        # Results visualization
│   └── rl_agent_training.ipynb       # PPO training workflow
├── docs/
│   ├── *.png                         # Charts and visualizations
│   └── *.csv                         # Generated result tables
├── tests/
│   └── test_almgren_chriss.py        # Core model tests
├── requirements.txt                  # Python dependencies
└── .gitignore
```

## Methodology

### Almgren–Chriss Model

The model minimizes execution cost under:

- Temporary market impact
- Permanent market impact
- Inventory risk
- Asset-price volatility
- User-defined risk aversion

The urgency parameter is:

```python
kappa = sqrt(lambda * sigma^2 / eta)
```

where:

- `lambda` is risk aversion
- `sigma` is daily volatility
- `eta` is temporary impact
- `gamma` is permanent impact

As risk aversion approaches zero, the optimal trajectory approaches a TWAP-style linear liquidation.

### Reinforcement-Learning Environment

At each step, the agent selects the fraction of the remaining inventory to sell:

```text
observation = [time remaining, shares remaining, last return, recent volatility]
action      = fraction of remaining shares to sell
reward      = negative normalized execution cost
```

The environment supports PPO and other algorithms from Stable-Baselines3.

## Installation

### Prerequisites

- Python 3.10 or newer
- `pip`
- Jupyter Notebook or JupyterLab
- Internet access for market-data downloads

### Setup

Clone the repository:

```bash
git clone https://github.com/Dhakshitha08/NexTrade.git
cd NexTrade
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### Run the Almgren–Chriss Model

```python
from engine.almgren_chriss import AlmgrenChriss

model = AlmgrenChriss(
    X=1_000_000,
    T=5,
    N=10,
    sigma=0.012,
    eta=2e-9,
    gamma=1e-9,
    lam=0.1
)

print("Urgency parameter:", model.kappa)
print("Holding trajectory:", model.optimal_trajectory())
print("Trade list:", model.trade_list())
print("Expected cost:", model.expected_cost())
print("Cost variance:", model.cost_variance())
```

### Explore the Efficient Frontier

```python
points = model.efficient_frontier(
    X=1_000_000,
    T=5,
    N=10,
    sigma=0.012,
    eta=2e-9,
    gamma=1e-9
)

for point in points:
    print(point)
```

### Use the Trading Environment

```python
from engine.trading_env import ExecutionEnv

env = ExecutionEnv(
    X=1_000_000,
    T=5,
    N=10,
    sigma=0.012,
    eta=2e-9,
    gamma=1e-9,
    seed=42
)

observation, info = env.reset(seed=42)

for _ in range(env.N):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

print("Total cost:", info["total_cost"])
```

### Calibrate NSE Parameters

Run:

```bash
python data/data_pipeline.py
```

This creates:

```text
data/calibrated_params.json
```

Calibrated values can then be reused as inputs for both the Almgren–Chriss engine and Gymnasium environment.

## Training a Reinforcement-Learning Agent

```python
from stable_baselines3 import PPO
from engine.trading_env import ExecutionEnv

env = ExecutionEnv(
    X=1_000_000,
    T=5,
    N=20,
    sigma=0.012,
    eta=2e-9,
    gamma=1e-9,
    seed=42
)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    seed=42
)

model.learn(total_timesteps=100_000)
model.save("nextrade_ppo")
```

You can evaluate the trained policy with:

```python
model = PPO.load("nextrade_ppo")

obs, info = env.reset(seed=42)
done = False

while not done:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

## Jupyter Notebooks

Launch Jupyter:

```bash
jupyter notebook
```

Recommended notebook order:

1. `execution_engine_demo.ipynb`  
   Demonstrates trajectories, trade lists, costs, and simulation.

2. `day2_validation.ipynb`  
   Validates model behavior and numerical edge cases.

3. `rl_agent_training.ipynb`  
   Trains PPO agents in the custom trading environment.

4. `results_analysis.ipynb`  
   Compares strategies and analyzes generated results.

## Testing

Run the test suite:

```bash
pytest -q
```

The core tests verify:

- Trajectories begin with the full inventory
- Trajectories finish at zero holdings
- Trades sum to the total order size
- Low risk aversion produces a TWAP-like trajectory
- Higher risk aversion causes faster early liquidation

## Generated Outputs

The `docs/` directory contains visualizations and result tables such as:

- Calibration charts
- Efficient-frontier plots
- Cost distributions
- Optimal trajectories
- PPO training curves
- Trajectory comparisons
- Generalization results
- Experiment summaries

## Configuration Notes

- `X` is the initial number of shares
- `T` is the total execution horizon
- `N` is the number of trading intervals
- `sigma` is the daily volatility estimate
- `eta` controls temporary market impact
- `gamma` controls permanent market impact
- `lambda` controls risk aversion

The exact scales of `sigma`, `eta`, and `gamma` should be consistent with the instrument's units and the intended order size.

## Limitations

- Daily NSE OHLCV data is used as a proxy for execution parameters
- Realistic slippage and exchange microstructure are not fully modeled
- The RL environment uses simulated Gaussian price shocks
- Calibration does not replace intraday bid/ask or order-book data
- Market-impact estimates are approximate and should be validated empirically
- Strategy performance can differ substantially across stocks and market regimes

## Security and Data Notes

- Yahoo Finance network access is required for calibration
- The pipeline does not store API credentials
- The repository should not contain generated API keys, private datasets, or credentials
- Add local datasets and model checkpoints to `.gitignore` where appropriate

## Contributing

Contributions are welcome. Useful areas include:

- Additional market-impact models
- Intraday or limit-order simulation
- Backtesting and walk-forward validation
- Transaction-cost benchmarking
- Additional RL algorithms
- Improved NSE parameter estimation
- Notebook reproducibility
- Unit and integration tests
- Documentation improvements

Before submitting a pull request:

1. Create a feature branch.
2. Add or update tests.
3. Run `pytest -q`.
4. Re-run affected notebooks.
5. Document configuration or API changes.

## License

A license has not yet been defined in the repository. Add a `LICENSE` file before distributing or publishing the project for public use.

## Acknowledgments

The Almgren–Chriss implementation is based on the optimal execution framework described in:

- Almgren, R., & Chriss, N. (2000). *Optimal Execution of Portfolio Transactions*
- Almgren, R. (2005). *Optimal Execution with Nonlinear Impact Functions*

## Repository

- GitHub: <https://github.com/Dhakshitha08/NexTrade>
- Default branch: `main`
