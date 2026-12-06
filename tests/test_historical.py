from datetime import date
import math

import numpy as np
import pytest

from macro_wallet.core.exceptions import (
    DomainValidationError,
    InsufficientHistoricalDataError,
)
from macro_wallet.core.models import Asset, Portfolio
from macro_wallet.core.types import AssetClass
from macro_wallet.engine.historical import (
    HistoricalBacktester,
    HistoricalReturnData,
    JumpDiffusionConfig,
    MertonJumpDiffusionEngine,
    calculate_jump_compensator,
)


def build_portfolio() -> Portfolio:
    portfolio = Portfolio(name="History Test Portfolio")
    portfolio.add_asset(
        Asset(
            name="Equity",
            asset_class=AssetClass.GLOBAL_EQUITY,
            balance=10_000.0,
            expected_annual_return=0.08,
            annual_volatility=0.15,
        )
    )
    return portfolio


def build_history(asset_id: str) -> HistoricalReturnData:
    return HistoricalReturnData(
        dates=(date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)),
        asset_returns={asset_id: (0.10, -0.20, 0.05)},
    )


def test_historical_bootstrap_preserves_observed_return_steps():
    portfolio = build_portfolio()
    history = build_history(portfolio.assets[0].asset_id)

    result = HistoricalBacktester(portfolio, history).run_bootstrap(
        horizon_months=1,
        num_paths=200,
        seed=17,
    )

    assert result.trajectories.shape == (200, 2)
    assert np.all(result.trajectories[:, 0] == 10_000.0)
    assert set(result.trajectories[:, 1]) == {8_000.0, 11_000.0, 10_500.0}
    assert result.percentiles["p10"].shape == (2,)


def test_historical_bootstrap_is_reproducible_with_seed():
    portfolio = build_portfolio()
    backtester = HistoricalBacktester(
        portfolio, build_history(portfolio.assets[0].asset_id)
    )

    first = backtester.run_bootstrap(12, 50, seed=9)
    second = backtester.run_bootstrap(12, 50, seed=9)

    np.testing.assert_array_equal(first.trajectories, second.trajectories)


def test_historical_bootstrap_rejects_missing_asset_returns():
    portfolio = build_portfolio()
    history = HistoricalReturnData(
        dates=(date(2024, 1, 1), date(2024, 2, 1)),
        asset_returns={"another-asset": (0.01, 0.02)},
    )

    with pytest.raises(DomainValidationError, match="missing"):
        HistoricalBacktester(portfolio, history).run_bootstrap(12, 10)


def test_historical_data_can_be_built_from_aligned_prices():
    history = HistoricalReturnData.from_prices(
        dates=(
            date(2024, 1, 1),
            date(2024, 2, 1),
            date(2024, 3, 1),
        ),
        asset_prices={"asset": (100.0, 110.0, 99.0)},
    )

    assert history.dates == (date(2024, 2, 1), date(2024, 3, 1))
    assert history.asset_returns["asset"] == pytest.approx((0.10, -0.10))


def test_historical_replay_uses_observations_in_original_order():
    portfolio = build_portfolio()
    backtester = HistoricalBacktester(
        portfolio, build_history(portfolio.assets[0].asset_id)
    )

    result = backtester.run_replay()

    assert result.trajectories.shape == (1, 4)
    assert result.trajectories[0, 1] == pytest.approx(11_000.0)
    assert result.trajectories[0, 2] == pytest.approx(8_800.0)
    assert result.compute_summary_metrics().median_final_value == pytest.approx(
        result.trajectories[0, -1]
    )


def test_rolling_backtest_reports_start_dates_and_window_outcomes():
    portfolio = build_portfolio()
    history = HistoricalReturnData(
        dates=tuple(date(2024, month, 1) for month in range(1, 6)),
        asset_returns={
            portfolio.assets[0].asset_id: (0.01, 0.02, -0.03, 0.04, 0.05)
        },
    )
    result = HistoricalBacktester(portfolio, history).run_rolling_backtest(
        horizon_months=2,
        step_months=2,
    )

    assert result.start_dates == (date(2024, 1, 1), date(2024, 3, 1))
    assert result.paths.trajectories.shape == (2, 3)
    assert result.best_final_value >= result.worst_final_value


def test_rolling_backtest_rejects_horizon_longer_than_available_history():
    portfolio = build_portfolio()
    history = build_history(portfolio.assets[0].asset_id)

    with pytest.raises(InsufficientHistoricalDataError):
        HistoricalBacktester(portfolio, history).run_rolling_backtest(
            horizon_months=4
        )


@pytest.mark.parametrize(
    ("values", "exception"),
    [
        ((date(2024, 1, 1),), InsufficientHistoricalDataError),
        (
            (date(2024, 2, 1), date(2024, 1, 1)),
            DomainValidationError,
        ),
    ],
)
def test_historical_data_requires_multiple_ordered_dates(values, exception):
    with pytest.raises(exception):
        HistoricalReturnData(
            dates=values,
            asset_returns={"asset": tuple(0.01 for _ in values)},
        )


def test_historical_data_rejects_invalid_returns_and_alignment():
    two_dates = (date(2024, 1, 1), date(2024, 2, 1))

    with pytest.raises(DomainValidationError, match="greater than -100%"):
        HistoricalReturnData(dates=two_dates, asset_returns={"asset": (-1.0, 0.0)})
    with pytest.raises(DomainValidationError, match="for 2 dates"):
        HistoricalReturnData(dates=two_dates, asset_returns={"asset": (0.01,)})


def test_jump_compensator_matches_merton_drift_adjustment():
    intensity = 0.5
    mean_jump = -0.2
    jump_volatility = 0.3

    expected = intensity * (
        math.exp(mean_jump + 0.5 * jump_volatility**2) - 1.0
    )
    actual = calculate_jump_compensator(intensity, mean_jump, jump_volatility)

    assert actual == pytest.approx(expected)
    assert calculate_jump_compensator(0.0, mean_jump, jump_volatility) == 0.0


def test_jump_diffusion_is_reproducible_and_returns_percentile_paths():
    engine = MertonJumpDiffusionEngine(
        build_portfolio(),
        JumpDiffusionConfig(
            jump_intensity_annual=0.8,
            mean_log_jump=-0.2,
            jump_volatility=0.25,
        ),
    )

    first = engine.run_simulation(24, 80, inflation_annual_rate=0.02, seed=23)
    second = engine.run_simulation(24, 80, inflation_annual_rate=0.02, seed=23)

    assert first.trajectories.shape == (80, 25)
    np.testing.assert_array_equal(first.trajectories, second.trajectories)
    assert first.percentiles["p10"][-1] <= first.percentiles["p50"][-1]
    assert first.compute_summary_metrics().median_final_value > 0.0


def test_jump_diffusion_rejects_invalid_jump_parameters():
    with pytest.raises(DomainValidationError):
        JumpDiffusionConfig(-0.1, -0.2, 0.1)
    with pytest.raises(DomainValidationError):
        JumpDiffusionConfig(0.1, -0.2, -0.1)
