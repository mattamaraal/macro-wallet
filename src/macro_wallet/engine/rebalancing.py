"""
Portfolio Target Allocation and Automated Rebalancing Engine.

Implements portfolio weight tracking, target asset allocation alignment,
threshold-based rebalancing, periodic schedule rebalancing, and trade execution order generation.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple, Union

from macro_wallet.core.exceptions import DomainValidationError, SimulationError
from macro_wallet.core.models import Asset, Portfolio
from macro_wallet.core.types import AssetClass
from macro_wallet.core.validators import FinancialValidator


@dataclass
class TargetAllocation:
    """Defines target asset class percentage allocation weights for portfolio rebalancing."""

    target_weights: Dict[AssetClass, float]
    rebalance_threshold: float = 0.05  # Trigger rebalance when class weight drifts by > 5%

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Ensures target weights sum to 1.0 (100%) and threshold is valid."""
        if self.rebalance_threshold < 0.0 or self.rebalance_threshold > 0.50:
            raise DomainValidationError(
                f"Rebalance threshold ({self.rebalance_threshold:.2%}) must be between 0% and 50%."
            )

        total_weight = sum(self.target_weights.values())
        if abs(total_weight - 1.0) > 1e-4:
            raise DomainValidationError(
                f"Target allocation weights must sum to 1.0 (100%). Current sum: {total_weight:.4f}"
            )

        for asset_class, weight in self.target_weights.items():
            if weight < 0.0 or weight > 1.0:
                raise DomainValidationError(
                    f"Target weight for '{asset_class.value}' must be between 0.0 and 1.0. Got: {weight}"
                )


@dataclass
class TradeOrder:
    """Represents a buy or sell execution order required to restore target portfolio weights."""

    asset_id: str
    asset_name: str
    asset_class: AssetClass
    current_balance: float
    target_balance: float
    trade_amount: float  # Positive = Buy, Negative = Sell
    trade_type: str      # "BUY" or "SELL"

    def to_dict(self) -> Dict[str, Union[str, float]]:
        return {
            "asset_id": self.asset_id,
            "asset_name": self.asset_name,
            "asset_class": self.asset_class.value,
            "current_balance": self.current_balance,
            "target_balance": self.target_balance,
            "trade_amount": self.trade_amount,
            "trade_type": self.trade_type,
        }


@dataclass
class RebalanceResult:
    """Summary output of a portfolio rebalancing check or execution."""

    triggered: bool
    reason: str
    max_drift: float
    orders: List[TradeOrder]
    portfolio_value_before: float
    portfolio_value_after: float


class RebalanceEngine:
    """Engine executing asset allocation drift monitoring and trade rebalancing."""

    def __init__(self, portfolio: Portfolio, target_allocation: TargetAllocation) -> None:
        self.portfolio = portfolio
        self.target_allocation = target_allocation

    def calculate_current_class_weights(self) -> Dict[AssetClass, float]:
        """Calculates current monetary weight percentage of each asset class in the portfolio."""
        total_val = self.portfolio.total_assets
        if total_val <= 0:
            return {ac: 0.0 for ac in AssetClass}

        class_balances = self.portfolio.get_allocation_by_class()
        return {ac: balance / total_val for ac, balance in class_balances.items()}

    def calculate_allocation_drift(self) -> Dict[AssetClass, float]:
        """
        Calculates the weight drift for each asset class:
        drift = current_weight - target_weight
        """
        current_weights = self.calculate_current_class_weights()
        drifts: Dict[AssetClass, float] = {}

        for ac, target_w in self.target_allocation.target_weights.items():
            curr_w = current_weights.get(ac, 0.0)
            drifts[ac] = curr_w - target_w

        return drifts

    def should_rebalance(self) -> Tuple[bool, float, Optional[AssetClass]]:
        """
        Checks if any asset class has drifted past the defined rebalance_threshold.
        Returns: (triggered, max_drift_value, drifted_asset_class)
        """
        drifts = self.calculate_allocation_drift()
        max_drift = 0.0
        drifted_class = None

        for ac, drift in drifts.items():
            abs_drift = abs(drift)
            if abs_drift > max_drift:
                max_drift = abs_drift
                drifted_class = ac

        triggered = max_drift >= self.target_allocation.rebalance_threshold
        return triggered, max_drift, drifted_class

    def generate_rebalance_orders(self) -> List[TradeOrder]:
        """
        Generates buy/sell trade orders needed to bring the portfolio back to target weights.
        Trade amounts are calculated proportional to current asset balances within each class.
        """
        total_val = self.portfolio.total_assets
        if total_val <= 0:
            return []

        orders: List[TradeOrder] = []
        class_balances = self.portfolio.get_allocation_by_class()

        for ac, target_w in self.target_allocation.target_weights.items():
            target_class_balance = total_val * target_w
            current_class_balance = class_balances.get(ac, 0.0)
            class_trade_delta = target_class_balance - current_class_balance

            if abs(class_trade_delta) < 1e-2:
                continue

            # Identify assets belonging to this asset class
            matching_assets = [a for a in self.portfolio.assets if a.asset_class == ac]

            if matching_assets:
                # Distribute class trade delta across assets proportional to current balance
                for asset in matching_assets:
                    asset_ratio = (asset.balance / current_class_balance) if current_class_balance > 0 else (1.0 / len(matching_assets))
                    asset_trade_amount = class_trade_delta * asset_ratio
                    target_asset_balance = asset.balance + asset_trade_amount

                    orders.append(
                        TradeOrder(
                            asset_id=asset.asset_id,
                            asset_name=asset.name,
                            asset_class=ac,
                            current_balance=asset.balance,
                            target_balance=target_asset_balance,
                            trade_amount=asset_trade_amount,
                            trade_type="BUY" if asset_trade_amount > 0 else "SELL",
                        )
                    )

        return orders

    def execute_rebalance(self, force: bool = False) -> RebalanceResult:
        """
        Executes rebalance by adjusting asset balances in place if triggered or forced.
        """
        triggered, max_drift, drifted_class = self.should_rebalance()
        val_before = self.portfolio.total_value

        if not triggered and not force:
            return RebalanceResult(
                triggered=False,
                reason=f"Max drift ({max_drift:.2%}) is below threshold ({self.target_allocation.rebalance_threshold:.2%}).",
                max_drift=max_drift,
                orders=[],
                portfolio_value_before=val_before,
                portfolio_value_after=val_before,
            )

        orders = self.generate_rebalance_orders()

        # Apply trade execution to asset balances
        for order in orders:
            for asset in self.portfolio.assets:
                if asset.asset_id == order.asset_id:
                    asset.update_balance(order.target_balance)

        val_after = self.portfolio.total_value
        reason_msg = f"Rebalanced due to '{drifted_class.value if drifted_class else 'N/A'}' drift of {max_drift:.2%}." if triggered else "Forced rebalance executed."

        return RebalanceResult(
            triggered=True,
            reason=reason_msg,
            max_drift=max_drift,
            orders=orders,
            portfolio_value_before=val_before,
            portfolio_value_after=val_after,
        )