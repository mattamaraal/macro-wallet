"""Historical return bootstrapping and Merton jump-diffusion simulations."""

from dataclasses import dataclass
from datetime import date
import math
from typing import Dict, List, Mapping, Tuple

import numpy as np

from macro_wallet.core.exceptions import (
    DomainValidationError,
    InsufficientHistoricalDataError,
    SimulationError,
)
from macro_wallet.core.models import Asset, Portfolio
from macro_wallet.core.types import SimulationMetrics
from macro_wallet.core.validators import FinancialValidator


@dataclass(frozen=True)
class HistoricalReturnData:
    """Aligned monthly simple returns keyed by portfolio asset ID."""

    dates: Tuple[date, ...]
    asset_returns: Mapping[str, Tuple[float, ...]]

    @classmethod
    def from_prices(
        cls,
        dates: Tuple[date, ...],
        asset_prices: Mapping[str, Tuple[float, ...]],
    ) -> "HistoricalReturnData":
        """Create aligned simple-return observations from asset price histories."""
        if len(dates) < 3:
            raise InsufficientHistoricalDataError(
                "price history", required_points=3, available_points=len(dates)
            )
        if tuple(sorted(set(dates))) != dates:
            raise DomainValidationError(
                "Historical price dates must be unique and strictly increasing."
            )
        if not asset_prices:
            raise DomainValidationError("Price history must include at least one asset.")

        returns: Dict[str, Tuple[float, ...]] = {}
        for asset_id, prices in asset_prices.items():
            if len(prices) != len(dates):
                raise DomainValidationError(
                    f"Asset {asset_id!r} has {len(prices)} prices for {len(dates)} dates."
                )
            try:
                price_array = np.asarray(prices, dtype=float)
            except (TypeError, ValueError) as exc:
                raise DomainValidationError(
                    f"Prices for asset {asset_id!r} must be numeric."
                ) from exc
            if not np.all(np.isfinite(price_array)) or np.any(price_array <= 0.0):
                raise DomainValidationError(
                    f"Prices for asset {asset_id!r} must be finite and greater than zero."
                )
            returns[asset_id] = tuple(
                float(value)
                for value in (price_array[1:] / price_array[:-1] - 1.0)
            )
        return cls(dates=dates[1:], asset_returns=returns)

    def __post_init__(self) -> None:
        if len(self.dates) < 2:
            raise InsufficientHistoricalDataError(
                "portfolio", required_points=2, available_points=len(self.dates)
            )
        if tuple(sorted(set(self.dates))) != self.dates:
            raise DomainValidationError(
                "Historical return dates must be unique and strictly increasing."
            )
        if not self.asset_returns:
            raise DomainValidationError("Historical returns must include at least one asset.")

        for asset_id, returns in self.asset_returns.items():
            if not asset_id:
                raise DomainValidationError("Historical return asset IDs cannot be empty.")
            if len(returns) != len(self.dates):
                raise DomainValidationError(
                    f"Asset {asset_id!r} has {len(returns)} returns for "
                    f"{len(self.dates)} dates."
                )
            for value in returns:
                if not math.isfinite(value) or value <= -1.0:
                    raise DomainValidationError(
                        f"Historical simple returns must be finite and greater than -100%; "
                        f"asset {asset_id!r} has {value!r}."
                    )


@dataclass(frozen=True)
class PathSimulationResult:
    """Portfolio paths and cross-path percentile bands."""

    trajectories: np.ndarray
    percentiles: Dict[str, np.ndarray]

    @property
    def num_paths(self) -> int:
        return int(self.trajectories.shape[0])

    @property
    def horizon_months(self) -> int:
        return int(self.trajectories.shape[1] - 1)

    def compute_summary_metrics(self) -> SimulationMetrics:
        final_values = self.trajectories[:, -1]
        median_path = self.percentiles["p50"]
        running_max = np.maximum.accumulate(median_path)
        drawdowns = (running_max - median_path) / np.maximum(running_max, 1e-6)
        return SimulationMetrics(
            mean_final_value=float(np.mean(final_values)),
            median_final_value=float(np.median(final_values)),
            std_dev_final_value=float(np.std(final_values)),
            percentile_10=float(np.percentile(final_values, 10)),
            percentile_25=float(np.percentile(final_values, 25)),
            percentile_75=float(np.percentile(final_values, 75)),
            percentile_90=float(np.percentile(final_values, 90)),
            max_drawdown_p50=float(np.max(drawdowns)),
            probability_of_depletion=float(np.mean(final_values <= 0.0)),
        )


@dataclass(frozen=True)
class JumpDiffusionConfig:
    """Annual jump parameters for the Merton log-normal jump model."""

    jump_intensity_annual: float
    mean_log_jump: float
    jump_volatility: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.jump_intensity_annual) or self.jump_intensity_annual < 0:
            raise DomainValidationError("Jump intensity must be finite and nonnegative.")
        if not math.isfinite(self.mean_log_jump):
            raise DomainValidationError("Mean log jump must be finite.")
        if not math.isfinite(self.jump_volatility) or self.jump_volatility < 0:
            raise DomainValidationError("Jump volatility must be finite and nonnegative.")


@dataclass(frozen=True)
class RollingBacktestResult:
    """Chronological portfolio outcomes for overlapping historical windows."""

    start_dates: Tuple[date, ...]
    paths: PathSimulationResult

    @property
    def final_values(self) -> np.ndarray:
        return self.paths.trajectories[:, -1]

    @property
    def best_final_value(self) -> float:
        return float(np.max(self.final_values))

    @property
    def worst_final_value(self) -> float:
        return float(np.min(self.final_values))


class HistoricalBacktester:
    """Bootstrap aligned historical asset returns with replacement."""

    def __init__(self, portfolio: Portfolio, history: HistoricalReturnData) -> None:
        self.portfolio = portfolio
        self.history = history

    def run_bootstrap(
        self,
        horizon_months: int,
        num_paths: int,
        seed: int | None = None,
    ) -> PathSimulationResult:
        """Project the portfolio by resampling observed monthly return vectors."""
        FinancialValidator.validate_simulation_parameters(
            horizon_months=horizon_months,
            num_paths=num_paths,
            inflation_rate=0.0,
        )
        assets, initial_balances, asset_returns = self._asset_return_matrix()
        rng = np.random.default_rng(seed)
        sampled_months = rng.integers(
            0, len(self.history.dates), size=(num_paths, horizon_months)
        )
        trajectories = np.zeros((num_paths, horizon_months + 1), dtype=float)
        trajectories[:, 0] = self.portfolio.total_value
        balances = np.broadcast_to(
            initial_balances, (num_paths, len(assets))
        ).copy()

        for month in range(horizon_months):
            monthly_returns = asset_returns[sampled_months[:, month], :]
            balances *= 1.0 + monthly_returns
            trajectories[:, month + 1] = np.sum(balances, axis=1)

        return _build_result(trajectories)

    def run_replay(self, horizon_months: int | None = None) -> PathSimulationResult:
        """Replay the first chronological historical window without resampling."""
        months = (
            len(self.history.dates)
            if horizon_months is None
            else horizon_months
        )
        if months <= 0 or months > len(self.history.dates):
            raise InsufficientHistoricalDataError(
                "portfolio",
                required_points=months,
                available_points=len(self.history.dates),
            )
        _, initial_balances, asset_returns = self._asset_return_matrix()
        balances = initial_balances.copy()
        trajectory = np.zeros((1, months + 1), dtype=float)
        trajectory[0, 0] = self.portfolio.total_value
        for month in range(months):
            balances *= 1.0 + asset_returns[month, :]
            trajectory[0, month + 1] = np.sum(balances)
        return _build_result(trajectory)

    def run_rolling_backtest(
        self,
        horizon_months: int,
        step_months: int = 1,
    ) -> RollingBacktestResult:
        """Replay every rolling historical window at the requested step interval."""
        if horizon_months <= 0:
            raise DomainValidationError("Backtest horizon must be greater than zero.")
        if step_months <= 0:
            raise DomainValidationError("Backtest step must be greater than zero.")
        if horizon_months > len(self.history.dates):
            raise InsufficientHistoricalDataError(
                "portfolio",
                required_points=horizon_months,
                available_points=len(self.history.dates),
            )

        _, initial_balances, asset_returns = self._asset_return_matrix()
        start_indices = np.arange(
            0,
            len(self.history.dates) - horizon_months + 1,
            step_months,
        )
        start_dates = tuple(self.history.dates[index] for index in start_indices)
        balances = np.broadcast_to(
            initial_balances, (len(start_indices), len(initial_balances))
        ).copy()
        trajectories = np.zeros(
            (len(start_indices), horizon_months + 1),
            dtype=float,
        )
        trajectories[:, 0] = self.portfolio.total_value

        for month in range(horizon_months):
            historical_indices = start_indices + month
            balances *= asset_returns[historical_indices, :]
            trajectories[:, month + 1] = np.sum(balances, axis=1)

        return RollingBacktestResult(
            start_dates=start_dates,
            paths=_build_result(trajectories),
        )

    def _asset_return_matrix(
        self,
    ) -> Tuple[List[Asset], np.ndarray, np.ndarray]:
        assets = [asset for asset in self.portfolio.assets if asset.balance > 0]
        if not assets:
            raise SimulationError(
                "Historical simulation requires positive-balance assets."
            )
        missing_assets = [
            asset.asset_id
            for asset in assets
            if asset.asset_id not in self.history.asset_returns
        ]
        if missing_assets:
            raise DomainValidationError(
                "Historical returns are missing for asset IDs: "
                + ", ".join(missing_assets)
            )
        initial_balances = np.array([asset.balance for asset in assets], dtype=float)
        asset_returns = np.array(
            [self.history.asset_returns[asset.asset_id] for asset in assets],
            dtype=float,
        ).T
        return assets, initial_balances, asset_returns


class MertonJumpDiffusionEngine:
    """Simulate asset paths with diffusion risk and compound Poisson jumps."""

    def __init__(self, portfolio: Portfolio, config: JumpDiffusionConfig) -> None:
        self.portfolio = portfolio
        self.config = config

    def run_simulation(
        self,
        horizon_months: int,
        num_paths: int,
        inflation_annual_rate: float = 0.0,
        seed: int | None = None,
    ) -> PathSimulationResult:
        """Generate monthly portfolio paths with Merton jump-diffusion returns."""
        FinancialValidator.validate_simulation_parameters(
            horizon_months=horizon_months,
            num_paths=num_paths,
            inflation_rate=inflation_annual_rate,
        )
        assets = [asset for asset in self.portfolio.assets if asset.balance > 0]
        if not assets:
            raise SimulationError(
                "Jump-diffusion simulation requires positive-balance assets."
            )

        num_assets = len(assets)
        initial_balances = np.array([asset.balance for asset in assets], dtype=float)
        expected_returns = np.array(
            [asset.expected_annual_return for asset in assets], dtype=float
        ) - inflation_annual_rate
        volatilities = np.array(
            [asset.annual_volatility for asset in assets], dtype=float
        )
        rng = np.random.default_rng(seed)
        dt = 1.0 / 12.0
        jump_rate = self.config.jump_intensity_annual
        jump_compensator = calculate_jump_compensator(
            jump_rate,
            self.config.mean_log_jump,
            self.config.jump_volatility,
        )
        drift = (
            expected_returns
            - 0.5 * np.square(volatilities)
            - jump_compensator
        ) * dt
        diffusion_scale = volatilities * math.sqrt(dt)

        trajectories = np.zeros((num_paths, horizon_months + 1), dtype=float)
        trajectories[:, 0] = self.portfolio.total_value
        balances = np.broadcast_to(
            initial_balances, (num_paths, num_assets)
        ).copy()

        for month in range(horizon_months):
            diffusion_shocks = rng.standard_normal((num_paths, num_assets))
            jump_counts = rng.poisson(
                jump_rate * dt,
                size=(num_paths, num_assets),
            )
            jump_shocks = rng.standard_normal((num_paths, num_assets))
            jump_returns = (
                jump_counts * self.config.mean_log_jump
                + np.sqrt(jump_counts)
                * self.config.jump_volatility
                * jump_shocks
            )
            log_returns = (
                drift
                + diffusion_scale * diffusion_shocks
                + jump_returns
            )
            balances *= np.exp(log_returns)
            trajectories[:, month + 1] = np.sum(balances, axis=1)

        return _build_result(trajectories)


def calculate_jump_compensator(
    jump_intensity_annual: float,
    mean_log_jump: float,
    jump_volatility: float,
) -> float:
    """Return kappa = E[J] for the Merton drift adjustment."""
    config = JumpDiffusionConfig(
        jump_intensity_annual=jump_intensity_annual,
        mean_log_jump=mean_log_jump,
        jump_volatility=jump_volatility,
    )
    return config.jump_intensity_annual * (
        math.exp(config.mean_log_jump + 0.5 * config.jump_volatility**2) - 1.0
    )


def _build_result(trajectories: np.ndarray) -> PathSimulationResult:
    percentiles = {
        f"p{percentile}": np.percentile(trajectories, percentile, axis=0)
        for percentile in (10, 25, 50, 75, 90)
    }
    return PathSimulationResult(trajectories, percentiles)
