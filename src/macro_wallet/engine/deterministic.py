"""
Deterministic Simulation Engine for cash flows and asset growth projections.

Executes exact month-by-month financial timeline projections, compounding growth,
processing scheduled cash flows, and handling liquid balance allocations.
"""

from dataclasses import dataclass
from datetime import date
from dateutil.relativedelta import relativedelta
from typing import Dict, List, Optional, Tuple

from macro_wallet.core.exceptions import NegativeCashFlowError, SimulationError
from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import AssetClass, Frequency
from macro_wallet.core.validators import FinancialValidator


@dataclass
class MonthlySnapshot:
    """Represents the complete financial state of a portfolio at a single month step."""

    step_index: int
    current_date: date
    starting_balance: float
    total_inflow: float
    total_outflow: float
    net_cash_flow: float
    investment_growth: float
    ending_balance: float
    asset_balances: Dict[str, float]


class DeterministicEngine:
    """Engine executing deterministic, non-stochastic cash flow and wealth projections."""

    def __init__(self, portfolio: Portfolio, allow_negative_cash: bool = False) -> None:
        self.portfolio = portfolio
        self.allow_negative_cash = allow_negative_cash

    def _calculate_monthly_cash_flow(self, current_date: date) -> Tuple[float, float, float]:
        """
        Calculates total inflows, total outflows, and net cash flow for a specific month.
        Returns: (inflow, outflow, net_flow)
        """
        inflow = 0.0
        outflow = 0.0

        for tx in self.portfolio.transactions:
            if tx.applies_on_month(current_date):
                if tx.amount >= 0:
                    inflow += tx.amount
                else:
                    outflow += abs(tx.amount)

        return inflow, outflow, inflow - outflow

    def _apply_monthly_asset_growth(self) -> float:
        """
        Applies discrete monthly compound return to each portfolio asset.
        Returns total monetary investment growth generated across all assets.
        """
        total_growth = 0.0
        for asset in self.portfolio.assets:
            if asset.balance <= 0:
                continue
            m_rate = asset.expected_monthly_return()
            growth = asset.balance * m_rate
            asset.balance += growth
            total_growth += growth
        return total_growth

    def _deposit_net_cash_flow(self, net_flow: float) -> None:
        """Deposits positive cash flow into liquid cash assets or deducts from liquid pools."""
        if net_flow == 0.0:
            return

        # Locate primary cash asset
        cash_assets = [a for a in self.portfolio.assets if a.asset_class == AssetClass.CASH]

        if cash_assets:
            cash_assets[0].balance += net_flow
        else:
            # Create a default cash holding if none exists
            new_cash = Asset(
                name="Primary Cash Account",
                asset_class=AssetClass.CASH,
                balance=max(0.0, net_flow),
                expected_annual_return=0.01,
                annual_volatility=0.0,
            )
            self.portfolio.add_asset(new_cash)

    def run_projection(self, start_date: date, months: int) -> List[MonthlySnapshot]:
        """
        Runs the deterministic monthly timeline projection.

        Args:
            start_date: Calendar start date for step 0.
            months: Number of monthly steps to project.

        Returns:
            List of MonthlySnapshot objects capturing timeline evolution.
        """
        FinancialValidator.validate_simulation_parameters(
            horizon_months=months, num_paths=1, inflation_rate=0.0
        )

        snapshots: List[MonthlySnapshot] = []
        current_date = start_date

        for step in range(months):
            starting_val = self.portfolio.total_value

            # 1. Calculate scheduled cash flows
            inflow, outflow, net_flow = self._calculate_monthly_cash_flow(current_date)

            # Check liquid balance constraint
            if not self.allow_negative_cash and (starting_val + net_flow < 0):
                raise NegativeCashFlowError(
                    date_str=current_date.isoformat(),
                    cash_flow=net_flow,
                    current_liquid=starting_val,
                )

            # 2. Deposit/Deduct cash flow
            self._deposit_net_cash_flow(net_flow)

            # 3. Compound growth across investment assets
            growth = self._apply_monthly_asset_growth()

            ending_val = self.portfolio.total_value
            asset_snapshot = {a.name: a.balance for a in self.portfolio.assets}

            snapshots.append(
                MonthlySnapshot(
                    step_index=step,
                    current_date=current_date,
                    starting_balance=starting_val,
                    total_inflow=inflow,
                    total_outflow=outflow,
                    net_cash_flow=net_flow,
                    investment_growth=growth,
                    ending_balance=ending_val,
                    asset_balances=asset_snapshot,
                )
            )

            current_date += relativedelta(months=1)

        return snapshots