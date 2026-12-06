"""Command-line interface for macro-wallet simulations."""

import argparse
import sys
from datetime import date
from typing import Sequence

from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import (
    AssetClass,
    Currency,
    Frequency,
    SimulationConfig,
)
from macro_wallet.engine.deterministic import DeterministicEngine
from macro_wallet.engine.monte_carlo import MonteCarloEngine


def build_sample_portfolio(starting_funds: float = 100_000.0) -> Portfolio:
    """Build a small diversified portfolio for the default CLI simulation."""
    if starting_funds <= 0:
        raise ValueError("Starting funds must be greater than zero.")

    portfolio = Portfolio(name="CLI Sample Portfolio", base_currency=Currency.USD)
    portfolio.add_asset(
        Asset(
            name="Cash",
            asset_class=AssetClass.CASH,
            balance=starting_funds * 0.20,
            expected_annual_return=0.03,
            annual_volatility=0.005,
        )
    )
    portfolio.add_asset(
        Asset(
            name="Global Equity",
            asset_class=AssetClass.GLOBAL_EQUITY,
            balance=starting_funds * 0.80,
            expected_annual_return=0.08,
            annual_volatility=0.15,
        )
    )
    portfolio.add_transaction(
        Transaction(
            name="Monthly Net Cash Flow",
            amount=3_700.0,
            frequency=Frequency.MONTHLY,
            start_date=date.today(),
        )
    )
    return portfolio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="macro-wallet",
        description="Run deterministic and Monte Carlo portfolio simulations.",
    )
    parser.add_argument("--months", type=int, default=240, help="Projection horizon in months")
    parser.add_argument("--simulations", type=int, default=1000, help="Number of Monte Carlo paths")
    parser.add_argument("--seed", type=int, default=42, help="Monte Carlo random seed")
    parser.add_argument(
        "--starting-funds",
        type=float,
        default=None,
        help="Starting portfolio balance (bypasses the interactive prompt)",
    )
    parser.add_argument(
        "--start-date",
        default=date.today().isoformat(),
        help="Simulation start date in YYYY-MM-DD format",
    )
    return parser


def prompt_starting_funds(default: float = 100_000.0) -> float:
    """Prompt for a positive starting balance, allowing common currency formatting."""
    while True:
        response = input(
            f"Starting funds [default ${default:,.2f}]: "
        ).strip()
        if not response:
            return default

        cleaned = response.replace("$", "").replace(",", "").strip()
        try:
            starting_funds = float(cleaned)
        except ValueError:
            print("Please enter a number, for example 50000 or $50,000.")
            continue

        if starting_funds <= 0:
            print("Starting funds must be greater than zero.")
            continue
        return starting_funds


def print_banner() -> None:
    print("=" * 64)
    print("                    MACRO-WALLET")
    print("        Personal Finance Scenario Simulator")
    print("=" * 64)


def print_configuration(
    starting_funds: float,
    start_date: date,
    months: int,
    simulations: int,
    seed: int,
) -> None:
    print("\nSimulation Setup")
    print("-" * 64)
    print(f"Starting funds       ${starting_funds:>15,.2f}")
    print(f"Start date           {start_date.isoformat():>16}")
    print(f"Projection horizon   {months:>12} months")
    print(f"Monte Carlo paths    {simulations:>16}")
    print(f"Random seed          {seed:>16}")
    print("-" * 64)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.months <= 0:
        raise SystemExit("--months must be greater than zero")
    if args.simulations <= 0:
        raise SystemExit("--simulations must be greater than zero")

    print_banner()

    if args.starting_funds is not None:
        starting_funds = args.starting_funds
    elif argv is None and sys.stdin.isatty():
        starting_funds = prompt_starting_funds()
    else:
        starting_funds = 100_000.0

    if starting_funds <= 0:
        raise SystemExit("--starting-funds must be greater than zero")

    start_date = date.fromisoformat(args.start_date)
    print_configuration(
        starting_funds,
        start_date,
        args.months,
        args.simulations,
        args.seed,
    )
    print("\nRunning deterministic projection...")
    portfolio = build_sample_portfolio(starting_funds)

    deterministic = DeterministicEngine(portfolio)
    snapshots = deterministic.run_projection(start_date=start_date, months=args.months)

    print("Running Monte Carlo simulation...")
    monte_carlo_portfolio = build_sample_portfolio(starting_funds)
    config = SimulationConfig(
        start_date=start_date,
        horizon_months=args.months,
        num_paths=args.simulations,
        base_currency=monte_carlo_portfolio.base_currency,
        inflation_annual_rate=0.02,
        seed=args.seed,
    )
    monte_carlo = MonteCarloEngine(monte_carlo_portfolio, config)
    metrics = monte_carlo.compute_summary_metrics(monte_carlo.run_simulation())

    print("\nResults")
    print("-" * 64)
    print(f"Deterministic ending balance  ${snapshots[-1].ending_balance:>12,.2f}")
    print(f"Monte Carlo median            ${metrics.median_final_value:>12,.2f}")
    print(f"10th percentile               ${metrics.percentile_10:>12,.2f}")
    print(f"90th percentile               ${metrics.percentile_90:>12,.2f}")
    print(f"Probability of depletion      {metrics.probability_of_depletion:>11.2%}")
    print("-" * 64)
    return 0
