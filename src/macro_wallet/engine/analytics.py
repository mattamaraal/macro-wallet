"""Return, volatility, drawdown, and tail-risk analytics."""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from macro_wallet.core.exceptions import DomainValidationError


@dataclass(frozen=True)
class ReturnAnalytics:
    """Risk and performance statistics for a series of periodic simple returns."""

    observation_count: int
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    maximum_drawdown: float
    value_at_risk: float
    conditional_value_at_risk: float


class PortfolioAnalytics:
    """Stateless helpers for performance and downside risk calculations."""

    @staticmethod
    def annualized_return(
        returns: Sequence[float],
        periods_per_year: int = 12,
    ) -> float:
        values = _validated_returns(returns)
        _validate_periods(periods_per_year)
        mean_log_return = float(np.mean(np.log1p(values)))
        return float(np.expm1(mean_log_return * periods_per_year))

    @staticmethod
    def annualized_volatility(
        returns: Sequence[float],
        periods_per_year: int = 12,
    ) -> float:
        values = _validated_returns(returns)
        _validate_periods(periods_per_year)
        if values.size < 2:
            raise DomainValidationError(
                "At least two return observations are required for volatility."
            )
        return float(np.std(values, ddof=1) * math.sqrt(periods_per_year))

    @staticmethod
    def sharpe_ratio(
        returns: Sequence[float],
        annual_risk_free_rate: float = 0.0,
        periods_per_year: int = 12,
    ) -> float:
        values = _validated_returns(returns)
        _validate_periods(periods_per_year)
        _validate_rate(annual_risk_free_rate, "Annual risk-free rate")
        periodic_risk_free_rate = math.expm1(
            math.log1p(annual_risk_free_rate) / periods_per_year
        )
        excess_returns = values - periodic_risk_free_rate
        volatility = float(np.std(excess_returns, ddof=1)) if values.size > 1 else 0.0
        if volatility <= np.finfo(float).eps:
            return 0.0
        return float(
            np.mean(excess_returns)
            / volatility
            * math.sqrt(periods_per_year)
        )

    @staticmethod
    def sortino_ratio(
        returns: Sequence[float],
        annual_target_return: float = 0.0,
        periods_per_year: int = 12,
    ) -> float:
        values = _validated_returns(returns)
        _validate_periods(periods_per_year)
        _validate_rate(annual_target_return, "Annual target return")
        periodic_target = math.expm1(
            math.log1p(annual_target_return) / periods_per_year
        )
        downside = np.minimum(values - periodic_target, 0.0)
        downside_deviation = float(
            math.sqrt(float(np.mean(np.square(downside))) * periods_per_year)
        )
        if downside_deviation == 0.0:
            return 0.0
        annualized_excess = (
            PortfolioAnalytics.annualized_return(values, periods_per_year)
            - annual_target_return
        )
        return annualized_excess / downside_deviation

    @staticmethod
    def maximum_drawdown(values: Sequence[float]) -> float:
        """Return peak-to-trough drawdown as a fraction of the prior peak."""
        series = _validated_values(values, "Portfolio values", allow_empty=False)
        if np.any(series < 0.0):
            raise DomainValidationError("Portfolio values cannot be negative.")
        running_max = np.maximum.accumulate(series)
        drawdowns = np.divide(
            running_max - series,
            running_max,
            out=np.zeros_like(series, dtype=float),
            where=running_max > 0.0,
        )
        return float(np.max(drawdowns))

    @staticmethod
    def value_at_risk(
        returns: Sequence[float],
        confidence_level: float = 0.95,
    ) -> float:
        """Historical VaR as a nonnegative loss fraction at the requested confidence."""
        values = _validated_returns(returns)
        _validate_confidence(confidence_level)
        quantile = float(np.quantile(values, 1.0 - confidence_level))
        return max(0.0, -quantile)

    @staticmethod
    def conditional_value_at_risk(
        returns: Sequence[float],
        confidence_level: float = 0.95,
    ) -> float:
        """Mean loss in the return tail at or below the VaR quantile."""
        values = _validated_returns(returns)
        _validate_confidence(confidence_level)
        quantile = float(np.quantile(values, 1.0 - confidence_level))
        tail_returns = values[values <= quantile]
        if tail_returns.size == 0:
            return 0.0
        return max(0.0, -float(np.mean(tail_returns)))

    @staticmethod
    def rolling_volatility(
        returns: Sequence[float],
        window: int,
        periods_per_year: int = 12,
    ) -> np.ndarray:
        """Return annualized sample volatility for each full rolling window."""
        values = _validated_returns(returns)
        _validate_periods(periods_per_year)
        if window < 2:
            raise DomainValidationError(
                "Rolling volatility window must contain at least two observations."
            )
        if window > values.size:
            raise DomainValidationError(
                "Rolling volatility window cannot exceed the number of observations."
            )
        return np.array(
            [
                np.std(values[start : start + window], ddof=1)
                * math.sqrt(periods_per_year)
                for start in range(values.size - window + 1)
            ],
            dtype=float,
        )

    @classmethod
    def summarize(
        cls,
        returns: Sequence[float],
        annual_risk_free_rate: float = 0.0,
        confidence_level: float = 0.95,
        periods_per_year: int = 12,
    ) -> ReturnAnalytics:
        """Compute a consistent summary report from a periodic return series."""
        values = _validated_returns(returns)
        return ReturnAnalytics(
            observation_count=int(values.size),
            annualized_return=cls.annualized_return(values, periods_per_year),
            annualized_volatility=cls.annualized_volatility(
                values, periods_per_year
            ),
            sharpe_ratio=cls.sharpe_ratio(
                values,
                annual_risk_free_rate,
                periods_per_year,
            ),
            sortino_ratio=cls.sortino_ratio(
                values,
                annual_target_return=annual_risk_free_rate,
                periods_per_year=periods_per_year,
            ),
            maximum_drawdown=cls.maximum_drawdown(np.cumprod(1.0 + values)),
            value_at_risk=cls.value_at_risk(values, confidence_level),
            conditional_value_at_risk=cls.conditional_value_at_risk(
                values, confidence_level
            ),
        )


def _validated_returns(returns: Sequence[float]) -> np.ndarray:
    values = _validated_values(returns, "Returns", allow_empty=False)
    if np.any(values <= -1.0):
        raise DomainValidationError("Simple returns must be greater than -100%.")
    return values


def _validated_values(
    values: Sequence[float],
    label: str,
    allow_empty: bool,
) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise DomainValidationError(f"{label} must contain numeric values.") from exc
    if array.ndim != 1:
        raise DomainValidationError(f"{label} must be a one-dimensional series.")
    if not allow_empty and array.size == 0:
        raise DomainValidationError(f"{label} cannot be empty.")
    if not np.all(np.isfinite(array)):
        raise DomainValidationError(f"{label} must contain only finite values.")
    return array


def _validate_periods(periods_per_year: int) -> None:
    if not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise DomainValidationError("Periods per year must be a positive integer.")


def _validate_rate(rate: float, label: str) -> None:
    if not math.isfinite(rate) or rate <= -1.0:
        raise DomainValidationError(f"{label} must be finite and greater than -100%.")


def _validate_confidence(confidence_level: float) -> None:
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise DomainValidationError("Confidence level must be between 0 and 1.")
