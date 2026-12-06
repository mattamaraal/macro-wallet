from datetime import date

import pytest

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.models import Asset, Portfolio
from macro_wallet.core.types import AssetClass
from macro_wallet.engine.scenario_diff import (
    ScenarioComparisonEngine,
    ScenarioDefinition,
)


def portfolio_with_asset(balance: float, annual_return: float) -> Portfolio:
    portfolio = Portfolio(name="Scenario")
    portfolio.add_asset(
        Asset(
            name="Investment",
            asset_class=AssetClass.GLOBAL_EQUITY,
            balance=balance,
            expected_annual_return=annual_return,
            annual_volatility=0.0,
        )
    )
    return portfolio


def scenario(name: str, balance: float, annual_return: float, months: int = 12):
    return ScenarioDefinition(
        name=name,
        portfolio=portfolio_with_asset(balance, annual_return),
        start_date=date(2026, 1, 1),
        horizon_months=months,
    )


def test_comparison_reports_monthly_deltas_and_ranks_final_balances():
    baseline = scenario("Rent", 100_000.0, 0.03)
    alternative = scenario("Buy", 100_000.0, 0.06)

    result = ScenarioComparisonEngine().compare(baseline, [alternative])
    delta = result.alternative("Buy")

    assert len(delta.dates) == 12
    assert delta.final_balance_delta > 0.0
    assert delta.final_percentage_delta > 0.0
    assert result.final_balance_ranking()[0][0] == "Buy"


def test_comparison_finds_first_step_alternative_catches_baseline():
    baseline = scenario("Baseline", 100_000.0, 0.0)
    alternative = scenario("Alternative", 90_000.0, 0.10, months=24)
    baseline = scenario("Baseline", 100_000.0, 0.0, months=24)

    result = ScenarioComparisonEngine().compare(baseline, [alternative])
    delta = result.alternative("Alternative")

    assert delta.break_even_step is not None
    assert delta.break_even_date == delta.dates[delta.break_even_step]
    assert delta.scenario_balances[delta.break_even_step] >= delta.baseline_balances[
        delta.break_even_step
    ]


def test_comparison_reports_no_break_even_if_alternative_stays_behind():
    baseline = scenario("Baseline", 100_000.0, 0.08)
    alternative = scenario("Alternative", 80_000.0, 0.0)

    delta = ScenarioComparisonEngine().compare(
        baseline, [alternative]
    ).alternative("Alternative")

    assert delta.break_even_step is None
    assert delta.break_even_date is None


def test_comparison_does_not_mutate_input_portfolios():
    baseline = scenario("Baseline", 100_000.0, 0.08)
    alternative = scenario("Alternative", 100_000.0, 0.02)
    baseline_before = baseline.portfolio.total_value
    alternative_before = alternative.portfolio.total_value

    ScenarioComparisonEngine().compare(baseline, [alternative])

    assert baseline.portfolio.total_value == baseline_before
    assert alternative.portfolio.total_value == alternative_before


def test_comparison_requires_matching_start_date_and_horizon():
    baseline = scenario("Baseline", 100_000.0, 0.03)
    mismatched_horizon = scenario("Alternative", 100_000.0, 0.03, months=6)

    with pytest.raises(DomainValidationError, match="horizon"):
        ScenarioComparisonEngine().compare(baseline, [mismatched_horizon])


def test_comparison_requires_alternatives_and_unique_names():
    baseline = scenario("Baseline", 100_000.0, 0.03)
    with pytest.raises(DomainValidationError, match="alternative"):
        ScenarioComparisonEngine().compare(baseline, [])
    with pytest.raises(DomainValidationError, match="unique"):
        ScenarioComparisonEngine().compare(
            baseline, [scenario("Baseline", 90_000.0, 0.02)]
        )
