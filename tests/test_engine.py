"""
Unit and Integration Test Suite for simulation, compounding, and rebalancing engines.
"""

from datetime import date
import pytest
import numpy as np

from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import AssetClass, Frequency, SimulationConfig
from macro_wallet.engine.compounding import (
    CompoundingFrequency,
    InflationCurve,
    InterestCalculator,
    RealPurchasingPowerEngine,
)
from macro_wallet.engine.deterministic import DeterministicEngine
from macro_wallet.engine.monte_carlo import MonteCarloEngine
from macro_wallet.engine.rebalancing import RebalanceEngine
from tests.factories import (
    create_diversified_portfolio,
    create_sample_asset,
    create_sample_inflation_curve,
    create_sample_target_allocation,
)


class TestInterestCalculator:
    """Tests for discrete and continuous interest compounding math."""

    def test_future_value_discrete(self):
        # $10,000 at 5% annual compounded monthly for 2 years -> $11,049.41
        fv = InterestCalculator.calculate_future_value(
            principal=10000.0,
            nominal_annual_rate=0.05,
            years=2.0,
            compounding=CompoundingFrequency.MONTHLY,
        )
        assert pytest.approx(fv, abs=1e-2) == 11049.41

    def test_future_value_continuous(self):
        # $10,000 at 5% continuous for 2 years -> 10000 * e^(0.10) = $11,051.71
        fv = InterestCalculator.calculate_future_value(
            principal=10000.0,
            nominal_annual_rate=0.05,
            years=2.0,
            compounding=CompoundingFrequency.CONTINUOUS,
        )
        assert pytest.approx(fv, abs=1e-2) == 11051.71

    def test_present_value_discounting(self):
        pv = InterestCalculator.calculate_present_value(
            future_value=10000.0, discount_rate=0.05, years=2.0
        )
        fv_check = InterestCalculator.calculate_future_value(
            principal=pv, nominal_annual_rate=0.05, years=2.0, compounding=CompoundingFrequency.ANNUALLY
        )
        assert pytest.approx(fv_check, abs=1e-4) == 10000.0

    def test_nominal_to_real_rate_fisher_effect(self):
        # 8% nominal with 3% inflation -> (1.08 / 1.03) - 1 = 4.8544%
        real_rate = InterestCalculator.nominal_to_real_rate(nominal_rate=0.08, inflation_rate=0.03)
        assert pytest.approx(real_rate, abs=1e-5) == 0.0485436893


class TestDeterministicEngine:
    """Tests for Deterministic cash flow timeline simulation."""

    def test_deterministic_projection_length(self):
        portfolio = create_diversified_portfolio()
        engine = DeterministicEngine(portfolio)
        snapshots = engine.run_projection(start_date=date(2026, 1, 1), months=24)

        assert len(snapshots) == 24
        assert snapshots[0].step_index == 0
        assert snapshots[-1].step_index == 23

    def test_deterministic_cash_flow_growth(self):
        portfolio = create_diversified_portfolio(cash_balance=10000.0, equity_balance=0.0, bond_balance=0.0)
        initial_val = portfolio.total_value

        engine = DeterministicEngine(portfolio)
        snapshots = engine.run_projection(start_date=date(2026, 1, 1), months=12)

        # Monthly net cash flow: +$6,500 salary - $2,800 rent = +$3,700 net cash flow/month
        # Total portfolio balance must grow
        assert snapshots[-1].ending_balance > initial_val


class TestMonteCarloEngine:
    """Tests for vector Monte Carlo stochastic simulations."""

    def test_monte_carlo_dimensions(self):
        portfolio = create_diversified_portfolio()
        config = SimulationConfig(
            start_date=date(2026, 1, 1),
            horizon_months=12,
            num_paths=100,
            base_currency=portfolio.base_currency,
            inflation_annual_rate=0.02,
            seed=42,
        )

        engine = MonteCarloEngine(portfolio, config)
        results = engine.run_simulation()

        trajectories = results["trajectories"]
        assert trajectories.shape == (100, 13)  # 100 paths x 13 timesteps (0 to 12)

    def test_monte_carlo_reproducibility_with_seed(self):
        portfolio = create_diversified_portfolio()
        config1 = SimulationConfig(
            start_date=date(2026, 1, 1),
            horizon_months=6,
            num_paths=50,
            base_currency=portfolio.base_currency,
            inflation_annual_rate=0.02,
            seed=123,
        )
        config2 = SimulationConfig(
            start_date=date(2026, 1, 1),
            horizon_months=6,
            num_paths=50,
            base_currency=portfolio.base_currency,
            inflation_annual_rate=0.02,
            seed=123,
        )

        res1 = MonteCarloEngine(portfolio, config1).run_simulation()
        res2 = MonteCarloEngine(portfolio, config2).run_simulation()

        np.testing.assert_array_almost_equal(res1["trajectories"], res2["trajectories"])

    def test_monte_carlo_summary_metrics(self):
        portfolio = create_diversified_portfolio()
        config = SimulationConfig(
            start_date=date(2026, 1, 1),
            horizon_months=12,
            num_paths=200,
            base_currency=portfolio.base_currency,
            inflation_annual_rate=0.02,
            seed=42,
        )

        engine = MonteCarloEngine(portfolio, config)
        res = engine.run_simulation()
        metrics = engine.compute_summary_metrics(res)

        assert metrics.median_final_value > 0.0
        assert metrics.percentile_10 <= metrics.median_final_value <= metrics.percentile_90
        assert 0.0 <= metrics.probability_of_depletion <= 1.0

    @pytest.mark.parametrize("monthly_flow, expected_ending_balance", [(100.0, 1300.0), (-100.0, 700.0)])
    def test_monte_carlo_applies_monthly_cash_flows(
        self, monthly_flow, expected_ending_balance
    ):
        portfolio = Portfolio(name="Cash Flow Test")
        portfolio.add_asset(
            Asset(
                name="Zero-return asset",
                asset_class=AssetClass.GLOBAL_EQUITY,
                balance=1000.0,
                expected_annual_return=0.0,
                annual_volatility=0.0,
            )
        )
        portfolio.add_transaction(
            Transaction(
                name="Monthly cash flow",
                amount=monthly_flow,
                frequency=Frequency.MONTHLY,
                start_date=date(2026, 1, 1),
            )
        )
        config = SimulationConfig(
            start_date=date(2026, 1, 1),
            horizon_months=3,
            num_paths=5,
            base_currency=portfolio.base_currency,
            inflation_annual_rate=0.0,
            seed=1,
        )

        trajectories = MonteCarloEngine(portfolio, config).run_simulation()[
            "trajectories"
        ]

        assert np.all(trajectories[:, -1] == expected_ending_balance)


class TestRebalanceEngine:
    """Tests for portfolio target allocation rebalancing."""

    def test_rebalance_trigger_on_drift(self):
        # Create heavily imbalanced portfolio
        portfolio = create_diversified_portfolio(
            cash_balance=90000.0, equity_balance=10000.0, bond_balance=0.0
        )
        target_alloc = create_sample_target_allocation()
        engine = RebalanceEngine(portfolio, target_alloc)

        triggered, max_drift, drifted_class = engine.should_rebalance()
        assert triggered is True
        assert max_drift > 0.05

    def test_rebalance_execution(self):
        portfolio = create_diversified_portfolio(
            cash_balance=90000.0, equity_balance=10000.0, bond_balance=0.0
        )
        target_alloc = create_sample_target_allocation()
        engine = RebalanceEngine(portfolio, target_alloc)

        result = engine.execute_rebalance(force=True)
        assert result.triggered is True
        assert len(result.orders) > 0
        assert pytest.approx(result.portfolio_value_before, rel=1e-4) == result.portfolio_value_after