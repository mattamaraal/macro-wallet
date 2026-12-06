"""
Monte Carlo Stochastic Engine using Geometric Brownian Motion (GBM).

Simulates probabilistic wealth trajectories across correlated asset portfolios,
computing log-normal return distribution paths and confidence interval bounds.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from dateutil.relativedelta import relativedelta

from macro_wallet.core.exceptions import SimulationError
from macro_wallet.core.models import Portfolio
from macro_wallet.core.types import AssetClass, SimulationConfig, SimulationMetrics
from macro_wallet.core.validators import FinancialValidator


class MonteCarloEngine:
    """Stochastic engine simulating portfolio trajectories via vector NumPy GBM paths."""

    def __init__(self, portfolio: Portfolio, config: SimulationConfig) -> None:
        self.portfolio = portfolio
        self.config = config
        self._validate_engine_setup()

    def _validate_engine_setup(self) -> None:
        FinancialValidator.validate_simulation_parameters(
            horizon_months=self.config.horizon_months,
            num_paths=self.config.num_paths,
            inflation_rate=self.config.inflation_annual_rate,
        )

    def _generate_uncorrelated_shocks(
        self,
        num_assets: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generates standard normal stochastic shocks Z ~ N(0, 1) matrix of shape (num_paths, num_assets)."""
        return rng.standard_normal((self.config.num_paths, num_assets))

    def run_simulation(self) -> Dict[str, np.ndarray]:
        """
        Executes vector Monte Carlo trajectory paths.

        Returns:
            Dictionary containing:
            - 'trajectories': ndarray shape (num_paths, horizon_months + 1)
            - 'percentiles': dict mapping percentile keys ('p10', 'p25', 'p50', 'p75', 'p90') to time series arrays.
        """
        num_paths = self.config.num_paths
        months = self.config.horizon_months
        dt = 1.0 / 12.0  # Monthly timestep fraction

        initial_val = self.portfolio.total_value
        if initial_val <= 0:
            raise SimulationError("Cannot execute Monte Carlo simulation on zero or negative portfolio balance.")

        assets = [a for a in self.portfolio.assets if a.balance > 0]
        num_assets = len(assets)

        if num_assets == 0:
            raise SimulationError("Portfolio contains no positive balance assets to simulate.")

        # Asset vectors
        initial_balances = np.array([a.balance for a in assets])
        expected_returns = np.array([a.expected_annual_return for a in assets]) - self.config.inflation_annual_rate
        volatilities = np.array([a.annual_volatility for a in assets])

        # Drift term for log-normal GBM: mu - 0.5 * sigma^2
        drifts = (expected_returns - 0.5 * (volatilities ** 2)) * dt
        vol_dt = volatilities * np.sqrt(dt)

        # Output trajectory array: paths x timesteps
        portfolio_paths = np.zeros((num_paths, months + 1))
        portfolio_paths[:, 0] = initial_val

        # Current balance state matrix per asset for each path
        current_asset_matrix = np.tile(initial_balances, (num_paths, 1))
        cash_asset_indices = [
            index
            for index, asset in enumerate(assets)
            if asset.asset_class == AssetClass.CASH
        ]
        uninvested_cash = np.zeros(num_paths)
        rng = np.random.default_rng(self.config.seed)
        current_date = self.config.start_date

        for t in range(1, months + 1):
            net_cash_flow = sum(
                transaction.amount
                for transaction in self.portfolio.transactions
                if transaction.applies_on_month(current_date)
            )
            if cash_asset_indices:
                current_asset_matrix[:, cash_asset_indices[0]] += net_cash_flow
            else:
                uninvested_cash += net_cash_flow

            # Stochastic normal random matrix Z ~ N(0, 1)
            z = self._generate_uncorrelated_shocks(num_assets, rng)

            # Multiplicative log-normal return factors
            return_factors = np.exp(drifts + vol_dt * z)

            # Update asset balances
            current_asset_matrix *= return_factors

            # Sum asset values across paths to get total portfolio value at month t
            portfolio_paths[:, t] = (
                np.sum(current_asset_matrix, axis=1) + uninvested_cash
            )
            current_date += relativedelta(months=1)

        # Calculate percentile bands across trajectories
        p10 = np.percentile(portfolio_paths, 10, axis=0)
        p25 = np.percentile(portfolio_paths, 25, axis=0)
        p50 = np.percentile(portfolio_paths, 50, axis=0)
        p75 = np.percentile(portfolio_paths, 75, axis=0)
        p90 = np.percentile(portfolio_paths, 90, axis=0)

        return {
            "trajectories": portfolio_paths,
            "percentiles": {
                "p10": p10,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
            },
        }

    def compute_summary_metrics(self, sim_output: Dict[str, np.ndarray]) -> SimulationMetrics:
        """Derives aggregate statistical risk metrics from simulation trajectory outputs."""
        final_values = sim_output["trajectories"][:, -1]
        trajectories = sim_output["trajectories"]

        # Maximum drawdown estimation on median trajectory path
        p50 = sim_output["percentiles"]["p50"]
        running_max = np.maximum.accumulate(p50)
        drawdowns = (running_max - p50) / np.maximum(running_max, 1e-6)
        max_dd_p50 = float(np.max(drawdowns))

        depletion_count = np.sum(final_values <= 0)
        prob_depletion = float(depletion_count / self.config.num_paths)

        return SimulationMetrics(
            mean_final_value=float(np.mean(final_values)),
            median_final_value=float(np.median(final_values)),
            std_dev_final_value=float(np.std(final_values)),
            percentile_10=float(np.percentile(final_values, 10)),
            percentile_25=float(np.percentile(final_values, 25)),
            percentile_75=float(np.percentile(final_values, 75)),
            percentile_90=float(np.percentile(final_values, 90)),
            max_drawdown_p50=max_dd_p50,
            probability_of_depletion=prob_depletion,
        )