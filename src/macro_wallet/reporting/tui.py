"""Interactive terminal dashboard for portfolio Monte Carlo results."""

import argparse
from datetime import date
import unicodedata
from typing import Any, Mapping, Sequence, TextIO

from macro_wallet.cli import build_sample_portfolio
from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import SimulationConfig, SimulationMetrics
from macro_wallet.engine.monte_carlo import MonteCarloEngine


def render_dashboard(
    starting_funds: float = 100_000.0,
    months: int = 240,
    simulations: int = 1_000,
    seed: int = 42,
    output: TextIO | None = None,
) -> SimulationMetrics:
    """Run a Monte Carlo projection and render its summary in the terminal."""
    if starting_funds <= 0:
        raise DomainValidationError("Starting funds must be greater than zero.")
    if months <= 0 or months > 1200:
        raise DomainValidationError("Months must be between 1 and 1200.")
    if simulations <= 0 or simulations > 100_000:
        raise DomainValidationError("Simulations must be between 1 and 100,000.")

    try:
        import plotext
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except ImportError as exc:
        raise SystemExit(
            "The dashboard requires optional packages. Install with "
            '`python -m pip install -e ".[dashboard]"`.'
        ) from exc

    console = Console(file=output) if output is not None else Console()
    start_date = date.today()
    portfolio = build_sample_portfolio(starting_funds)
    config = SimulationConfig(
        start_date=start_date,
        horizon_months=months,
        num_paths=simulations,
        base_currency=portfolio.base_currency,
        inflation_annual_rate=0.02,
        seed=seed,
    )
    engine = MonteCarloEngine(portfolio, config)
    simulation = engine.run_simulation()
    metrics = engine.compute_summary_metrics(simulation)

    console.print(
        Panel(
            f"[bold]Starting balance:[/bold] ${starting_funds:,.2f}\n"
            f"[bold]Projection:[/bold] {months} months  "
            f"[bold]Paths:[/bold] {simulations:,}  "
            f"[bold]Seed:[/bold] {seed}",
            title="Macro-wallet Portfolio Dashboard",
            border_style="cyan",
        )
    )

    results_table = Table(title="Projected Portfolio Results", expand=True)
    results_table.add_column("Measure", style="cyan")
    results_table.add_column("Value", justify="right")
    results_table.add_row("Mean ending balance", f"${metrics.mean_final_value:,.2f}")
    results_table.add_row("Median ending balance", f"${metrics.median_final_value:,.2f}")
    results_table.add_row("10th percentile", f"${metrics.percentile_10:,.2f}")
    results_table.add_row("25th percentile", f"${metrics.percentile_25:,.2f}")
    results_table.add_row("75th percentile", f"${metrics.percentile_75:,.2f}")
    results_table.add_row("90th percentile", f"${metrics.percentile_90:,.2f}")
    results_table.add_row("Median-path max drawdown", f"{metrics.max_drawdown_p50:.2%}")
    results_table.add_row("Probability of depletion", f"{metrics.probability_of_depletion:.2%}")
    console.print(results_table)

    allocation_table = Table(title="Starting Asset Allocation", expand=True)
    allocation_table.add_column("Asset class", style="cyan")
    allocation_table.add_column("Balance", justify="right")
    allocation_table.add_column("Weight", justify="right")
    allocation_table.add_column("Allocation", style="green")
    total_assets = portfolio.total_assets
    for asset_class, balance in portfolio.get_allocation_by_class().items():
        if balance <= 0:
            continue
        weight = balance / total_assets if total_assets else 0.0
        bar = "#" * round(weight * 20)
        allocation_table.add_row(
            asset_class.value.replace("_", " ").title(),
            f"${balance:,.2f}",
            f"{weight:.1%}",
            bar,
        )
    console.print(allocation_table)

    chart = _build_percentile_chart(plotext, simulation["percentiles"], months)
    console.print(Panel(Text(chart), title="Percentile Trajectories", border_style="blue"))
    return metrics


def _build_percentile_chart(
    plotext: Any,
    percentiles: Mapping[str, Any],
    months: int,
) -> str:
    figure = plotext.figure
    figure.clear()
    figure.plot_size(width=78, height=20)
    figure.title("Portfolio value by percentile")
    figure.label("Month", axis="x")
    figure.label("Portfolio value ($)", axis="y")
    x_values = list(range(months + 1))

    for key in ("p10", "p25", "p50", "p75", "p90"):
        signal = figure.signal(x_values, percentiles[key].tolist())
        signal.lines()
        signal.label(key.upper())
        figure.draw(signal)

    chart = figure.build().string(colorless=True)
    return "".join(_ascii_chart_character(character) for character in chart)


def _ascii_chart_character(character: str) -> str:
    if ord(character) < 128:
        return character

    glyph_name = unicodedata.name(character, "")
    if "HORIZONTAL" in glyph_name:
        return "-"
    if "VERTICAL" in glyph_name:
        return "|"
    if "BOX DRAWINGS" in glyph_name:
        return "+"
    if "BLOCK" in glyph_name or "QUADRANT" in glyph_name:
        return "#"
    return "?"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="macro-wallet-dashboard",
        description="Display portfolio simulation results in a terminal dashboard.",
    )
    parser.add_argument("--months", type=int, default=240, help="Projection horizon in months")
    parser.add_argument("--simulations", type=int, default=1000, help="Monte Carlo path count")
    parser.add_argument("--seed", type=int, default=42, help="Monte Carlo random seed")
    parser.add_argument(
        "--starting-funds",
        type=float,
        default=100_000.0,
        help="Starting portfolio balance",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    render_dashboard(
        starting_funds=args.starting_funds,
        months=args.months,
        simulations=args.simulations,
        seed=args.seed,
    )
    return 0
