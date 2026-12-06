import math

import numpy as np
import pytest

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.engine.analytics import PortfolioAnalytics


def test_annualized_return_uses_geometric_compounding():
    returns = [0.01] * 12

    result = PortfolioAnalytics.annualized_return(returns)

    assert result == pytest.approx((1.01**12) - 1.0)


def test_annualized_volatility_uses_sample_deviation_and_frequency():
    returns = [0.01, -0.02, 0.03, -0.01]

    result = PortfolioAnalytics.annualized_volatility(returns, periods_per_year=4)

    assert result == pytest.approx(np.std(returns, ddof=1) * math.sqrt(4))


def test_sharpe_and_sortino_ratios_handle_constant_returns():
    returns = [0.01] * 12

    assert PortfolioAnalytics.sharpe_ratio(returns) == 0.0
    assert PortfolioAnalytics.sortino_ratio(returns) == 0.0


def test_maximum_drawdown_uses_running_peak():
    values = [100.0, 120.0, 90.0, 108.0, 60.0]

    assert PortfolioAnalytics.maximum_drawdown(values) == pytest.approx(0.5)


def test_var_and_cvar_capture_lower_tail_losses():
    returns = [-0.20, -0.10, -0.05, 0.01, 0.03, 0.08]

    var = PortfolioAnalytics.value_at_risk(returns, confidence_level=0.75)
    cvar = PortfolioAnalytics.conditional_value_at_risk(
        returns, confidence_level=0.75
    )

    assert var == pytest.approx(0.0875)
    assert cvar >= var


def test_rolling_volatility_returns_one_value_per_complete_window():
    result = PortfolioAnalytics.rolling_volatility(
        [0.01, -0.01, 0.02, -0.02, 0.03],
        window=3,
        periods_per_year=12,
    )

    assert result.shape == (3,)
    assert np.all(result >= 0.0)


def test_summarize_returns_all_expected_risk_metrics():
    report = PortfolioAnalytics.summarize(
        [-0.05, 0.02, 0.03, -0.01, 0.04, 0.01]
    )

    assert report.observation_count == 6
    assert report.annualized_volatility > 0.0
    assert report.maximum_drawdown > 0.0
    assert report.value_at_risk >= 0.0
    assert report.conditional_value_at_risk >= report.value_at_risk


@pytest.mark.parametrize(
    "operation",
    [
        lambda: PortfolioAnalytics.annualized_return([]),
        lambda: PortfolioAnalytics.annualized_volatility([0.01]),
        lambda: PortfolioAnalytics.annualized_return([float("nan")]),
        lambda: PortfolioAnalytics.annualized_return([-1.0]),
        lambda: PortfolioAnalytics.annualized_volatility([0.01, 0.02], 0),
        lambda: PortfolioAnalytics.value_at_risk([0.0], 1.0),
        lambda: PortfolioAnalytics.maximum_drawdown([1.0, -1.0]),
        lambda: PortfolioAnalytics.rolling_volatility([0.01, 0.02], 3),
    ],
)
def test_analytics_rejects_invalid_inputs(operation):
    with pytest.raises(DomainValidationError):
        operation()
