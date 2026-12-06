# macro-wallet 📈

A production-grade Python framework for personal finance orchestration, multi-asset portfolio rebalancing, and macro-economic scenario simulation.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Base](https://img.shields.io/badge/codebase-~5.5k%20LOC-brightgreen.svg)](#codebase-architecture)

---

## Overview

`macro-wallet` is built for developers and financial modelers who need a grounded engine to project long-term net worth trajectories, stress-test investment portfolios under inflation shocks, and automate target allocation rebalancing.

Unlike basic spreadsheet calculators, `macro-wallet` combines **deterministic monthly cash-flow timelines** with **stochastic vector Monte Carlo simulations** (NumPy), backed by a fully typed domain layer and thread-safe SQLite persistence.

---

## Key Features (Implemented — Core Base)

- **Domain Model & Invariant Layer:** Fully typed models (`Asset`, `Transaction`, `Portfolio`) with automated invariant validation (`macro_wallet.core.validators`).
- **Deterministic Simulation Engine:** Calculates monthly compounding growth, scheduled recurring flows (salary, rent, debt servicing), and liquid cash deposits.
- **Monte Carlo Stochastic Engine:** Vectorized Geometric Brownian Motion (GBM) path generation supporting log-normal asset returns, stochastic shocks, and percentile band derivation ($P_{10}, P_{25}, P_{50}, P_{75}, P_{90}$).
- **Interest & Purchasing Power Engine:** Real vs. nominal interest calculations using the Fisher Effect equation, continuous compounding, and multi-tier inflation index curves.
- **Automated Rebalancing Engine:** Target allocation drift monitoring, threshold-driven execution triggers, and trade order generation.
- **Goal Funding Planner:** Inflation-adjusted savings targets, required monthly contributions, and priority-aware budget allocation.
- **SQLite Persistence & Repository Layer:** Versioned schema migration management and complete transactional CRUD repositories for portfolios, asset holdings, cash flow schedules, and simulation run records.
- **Comprehensive Test Suite:** Includes 900+ lines of unit and integration tests with synthetic dataset generators (`tests/factories.py`).

---

## Completed Feature Roadmap

- [x] **1. Multi-Jurisdiction Progressive Tax Engine (`macro_wallet.engine.tax`)**  
  Progressive tax brackets, capital gains harvesting rules, tax-deferred withdrawal penalties, and tax-exempt municipal asset modeling.
- [x] **2. Scenario Comparison & Decision Diff Engine (`macro_wallet.engine.scenario_diff`)**  
  Side-by-side trajectory comparisons (e.g., *Buying Property* vs. *Renting & Stock Investing*) with delta metrics and break-even timelines.
- [x] **3. Terminal UI & ASCII Plotting Dashboard (`macro_wallet.reporting.tui`)**  
  Terminal-native visual dashboards powered by `plotext` and `rich` for percentile charts and allocation pie breakdown.
- [x] **4. REST API & Export Gateway (`macro_wallet.api`)**  
  FastAPI service interface to export simulation traces to Pandas DataFrames, JSON, CSV, and Parquet formats.
- [x] **5. Synthetic Sequence Backtesting & Jump-Diffusion Engine (`macro_wallet.engine.historical`)**  
  Merton Jump-Diffusion modeling for black-swan scenarios and bootstrap testing over generated return sequences.

## Financial Data Policy

This project is simulation-only: it must not download, connect to, or bundle real
market or economic datasets. Financial time series used by the application,
examples, and tests must be synthetic or generated from hypothetical assumptions.
Generated outputs must be identified as simulated and must not be presented as
observed market history.

## Next Roadmap (Proposed — High Complexity)

These are planned features, not currently implemented. Every feature below uses
synthetic or generated inputs only; no external financial data providers or real
market-data imports are in scope.

Shared simulation interfaces are defined in `macro_wallet.core.contracts`;
synthetic contract fixtures are in `tests/contract_fixtures.py`.

- [ ] **1. Decision-Traceable Branching Simulation & What-If Explorer**
  Represent a plan as a reproducible tree of state snapshots and decision nodes.
  At configurable decision points, branch into alternatives such as changing
  contributions, spending, retirement timing, or rebalancing policy, and carry
  each choice forward across generated synthetic scenarios. Keep a trace of the
  assumptions, choice, resulting state changes, and downstream outcomes for
  every branch. Provide a navigable tree/timeline and side-by-side branch
  comparisons for measures such as ending balance, goal funding, and depletion
  risk. Support explicit branch limits and pruning diagnostics to control
  combinatorial growth; all paths and outcomes remain simulated.

- [ ] **2. Synthetic Financial Dataset Generator & Provenance**
  Generate reproducible, seeded multi-asset price/return histories and
  hypothetical inflation and interest-rate series from configurable statistical
  assumptions. Support correlation, missing observations, calendar alignment,
  and synthetic event adjustments; record generator version, parameters, and
  seed so every dataset can be regenerated and clearly labeled as synthetic.

- [ ] **3. Constrained Portfolio Optimization & Tax-Aware Trade Planning**
  Add optimizers for minimum variance, target risk/return, and risk-parity
  portfolios using generated return estimates and covariance data. Support
  long-only and allocation bounds, liquidity reserves, turnover and transaction
  cost limits, and tax-lot-aware trade selection. Return feasible allocations,
  proposed trades, constraint diagnostics, and risk/return trade-offs rather than
  silently accepting infeasible inputs.

- [ ] **4. Regime-Switching, Correlated Macro Scenario Engine**
  Generate changing hypothetical regimes (such as expansion, inflation shock,
  and recession) using configurable transition probabilities and correlated
  asset, inflation, and interest-rate paths. Report generator diagnostics and
  scenario sensitivity, and integrate generated paths with existing portfolio
  simulation and synthetic-sequence backtesting interfaces.

- [ ] **5. Retirement Decumulation & Adaptive Withdrawal Strategies**
  Simulate the transition from saving to retirement withdrawals across multiple
  account types, with configurable income sources, spending needs, inflation,
  taxes, and withdrawal ordering. Compare fixed, guardrail, and dynamically
  adjusted withdrawal policies across generated Monte Carlo and synthetic
  return-sequence paths, reporting depletion probability, sustainable spending
  ranges, and bequest outcomes.

- [ ] **6. Household Balance Sheet, Debt & Liability Planning**
  Extend planning beyond investment accounts to time-based household income,
  expenses, debts, and major liabilities using configurable hypothetical
  assumptions and generated cash-flow scenarios. Model loan amortization,
  variable-rate debt, payoff strategies, liquidity reserves, and competing
  obligations; combine those cash flows with goals and portfolio simulations to
  evaluate net worth, solvency, and stress-case funding gaps over time.

---

### Configurable tax calculations

`macro_wallet.engine.tax` accepts caller-supplied progressive brackets instead of
embedding rates that can become outdated. It models ordinary income, short- and
long-term gains, configured capital-loss offsets/carryforwards, tax-exempt interest,
tax-lot loss-harvest plans, and incremental tax plus early-withdrawal penalties.
It also compares tax-exempt municipal yields with the after-tax yield of taxable
interest. The caller must provide jurisdiction-specific schedules and tax treatment
assumptions; results are estimates, not tax or legal advice.

---

### Comparing scenarios

`macro_wallet.engine.scenario_diff` compares deterministic portfolio projections
with aligned dates and horizons. It reports per-period balance and percentage
deltas, ranks outcomes by ending balance, and identifies the first step at which
an alternative reaches or exceeds the baseline. Each projection runs on a copy of
its input portfolio, so comparisons do not mutate the supplied scenarios.

---

### Terminal dashboard

Install the optional dashboard dependencies and launch the interactive terminal
report with:

```bash
python -m pip install -e ".[dashboard]"
macro-wallet-dashboard --months 240 --simulations 1000 --starting-funds 100000
```

The dashboard displays Monte Carlo percentile metrics, depletion and drawdown
estimates, starting asset-class weights, and a text-rendered percentile chart.

---

### REST API and exports

Install the optional API dependencies and start the local server:

```bash
python -m pip install -e ".[api]"
macro-wallet-api --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.
The `/simulations/monte-carlo` endpoint returns summary metrics and percentile
paths. The Monte Carlo and deterministic `/export` endpoints accept
`?format=json`, `?format=csv`, or `?format=parquet`.
Simulation request bodies can include a `portfolio` object with asset and
transaction arrays; omit it to use the sample portfolio and `starting_funds`.

---

### Synthetic return-sequence models

`macro_wallet.engine.historical` converts aligned price series to returns, replays
chronological sequences, evaluates rolling windows, and bootstraps return vectors
across assets while preserving cross-asset relationships in the supplied synthetic
series. It also provides a Merton jump-diffusion simulator with configurable
annual jump intensity, mean log jump, and jump volatility. Price histories and
jump assumptions must be generated from hypothetical inputs by the caller; real
market data must not be used. The package does not bundle or retrieve market data
or forecasts.

---

### Return and risk analytics

`macro_wallet.engine.analytics` calculates geometric annualized returns,
annualized volatility, Sharpe and Sortino ratios, maximum drawdown, historical
value at risk and conditional value at risk, and rolling volatility. Inputs are
periodic simple returns, with monthly periods assumed unless specified otherwise.

---

### Savings goals

`macro_wallet.engine.goals` estimates the monthly contribution needed to reach a
future target, optionally adjusts today's target for inflation, projects a capped
monthly budget, and allocates shared savings budgets by goal priority.

---

## Codebase Architecture

```text
macro_wallet/
│
├── core/                         # Domain Entities & Types (~1,290 LOC)
│   ├── types.py                  # Enums, NamedTuples, Simulation Configs
│   ├── exceptions.py             # Domain Exception Hierarchy
│   ├── validators.py             # Structural & Mathematical Constraints
│   └── models.py                 # Asset, Transaction, Portfolio Aggregate Root
│
├── engine/                       # Computational Engines (~1,910 LOC)
│   ├── deterministic.py          # Scheduled Monthly Cash Flow Timeline
│   ├── monte_carlo.py            # Vectorized GBM Stochastic Generator
│   ├── compounding.py            # Present/Future Value & Inflation Curves
│   └── rebalancing.py            # Allocation Drift & Trade Execution Orders
│
├── storage/                      # SQLite Persistence Layer (~1,120 LOC)
│   ├── schema.py                 # Versioned DDL Migrations
│   ├── database.py               # Thread-safe Connection Pool & Context Managers
│   └── repositories.py           # CRUD Operations for Portfolios & Runs
│
└── tests/                        # Test Suite & Synthetic Generators (~1,190 LOC)
    ├── factories.py              # Test Data Generators
    ├── test_core.py              # Unit Tests for Domain Models
    └── test_engine.py            # Integration Tests for Engines
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/user/macro-wallet.git
cd macro-wallet
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[test]"
```

### Running Simulations via CLI

```bash
python -m macro_wallet --months 240 --simulations 1000
```
Running this command in a terminal opens an interactive prompt for starting funds.
Press Enter to use the default of $100,000, or enter a value such as `50000` or `$50,000`.

To skip the prompt:

```bash
python -m macro_wallet --months 240 --simulations 1000 --starting-funds 50000
```

Alternatively, use the installed console command:

```bash
macro-wallet --months 240 --simulations 1000
```

### Running Tests

```bash
python -m pytest tests/
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.