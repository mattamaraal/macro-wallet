"""
Domain entities for financial holdings, cash flow schedules, and portfolio aggregations.

Contains complete object methods, invariant validation hooks, internal conversions, and JSON serialization logic.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import uuid

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import (
    AccountType,
    AssetClass,
    Currency,
    Frequency,
    TaxCategory,
)
from macro_wallet.core.validators import FinancialValidator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Asset:
    """Represents a financial asset, cash balance, investment position, or liability holding."""

    name: str
    asset_class: AssetClass
    balance: float
    expected_annual_return: float
    annual_volatility: float
    currency: Currency = Currency.USD
    tax_category: TaxCategory = TaxCategory.TAXABLE
    asset_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforces domain invariants via FinancialValidator."""
        FinancialValidator.validate_asset_parameters(
            name=self.name,
            balance=self.balance,
            asset_class=self.asset_class,
            expected_return=self.expected_annual_return,
            volatility=self.annual_volatility,
        )

    def update_balance(self, new_balance: float) -> float:
        """
        Updates the asset balance in place and refreshes updated_at timestamp.
        Returns the delta change in balance.
        """
        old_balance = self.balance
        self.balance = new_balance
        try:
            self.validate()
        except DomainValidationError:
            self.balance = old_balance
            raise
        self.updated_at = _utc_now()
        return new_balance - old_balance

    def expected_monthly_return(self) -> float:
        """Calculates compound monthly rate: r_m = (1 + r_a)^(1/12) - 1."""
        return (1.0 + self.expected_annual_return) ** (1.0 / 12.0) - 1.0

    def expected_monthly_volatility(self) -> float:
        """Calculates scaled monthly volatility using square-root-of-time scaling."""
        return self.annual_volatility / (12.0 ** 0.5)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes asset instance to JSON-compatible dictionary."""
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "asset_class": self.asset_class.value,
            "balance": self.balance,
            "expected_annual_return": self.expected_annual_return,
            "annual_volatility": self.annual_volatility,
            "currency": self.currency.value,
            "tax_category": self.tax_category.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Asset":
        """Reconstructs asset instance from serialized dictionary."""
        return cls(
            asset_id=data.get("asset_id", str(uuid.uuid4())),
            name=data["name"],
            asset_class=AssetClass(data["asset_class"]),
            balance=float(data["balance"]),
            expected_annual_return=float(data["expected_annual_return"]),
            annual_volatility=float(data["annual_volatility"]),
            currency=Currency(data.get("currency", Currency.USD.value)),
            tax_category=TaxCategory(data.get("tax_category", TaxCategory.TAXABLE.value)),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else _utc_now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if "updated_at" in data else _utc_now(),
        )


@dataclass
class Transaction:
    """Represents a scheduled income stream, recurring expense, or periodic capital cash flow."""

    name: str
    amount: float
    frequency: Frequency
    start_date: date
    end_date: Optional[date] = None
    category: str = "general"
    tax_deductible: bool = False
    transaction_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        FinancialValidator.validate_non_empty_string(self.name, "transaction_name")
        FinancialValidator.validate_transaction_dates(self.start_date, self.end_date)

    def is_active(self, current_date: date) -> bool:
        """Determines if the transaction is legally active on a specific calendar date."""
        if current_date < self.start_date:
            return False
        if self.end_date and current_date > self.end_date:
            return False
        return True

    def applies_on_month(self, current_date: date) -> bool:
        """Evaluates whether the recurring cash flow triggers during the given month."""
        if not self.is_active(current_date):
            return False

        if self.frequency == Frequency.MONTHLY:
            return True
        elif self.frequency == Frequency.ANNUALLY:
            return current_date.month == self.start_date.month
        elif self.frequency == Frequency.QUARTERLY:
            month_diff = (current_date.year - self.start_date.year) * 12 + (current_date.month - self.start_date.month)
            return month_diff % 3 == 0
        elif self.frequency == Frequency.SEMI_ANNUALLY:
            month_diff = (current_date.year - self.start_date.year) * 12 + (current_date.month - self.start_date.month)
            return month_diff % 6 == 0
        elif self.frequency == Frequency.ONCE:
            return current_date.year == self.start_date.year and current_date.month == self.start_date.month
        return False

    def annual_equivalent_amount(self) -> float:
        """Normalizes transaction value into an annualized cash flow figure."""
        if self.frequency == Frequency.MONTHLY:
            return self.amount * 12.0
        elif self.frequency == Frequency.QUARTERLY:
            return self.amount * 4.0
        elif self.frequency == Frequency.SEMI_ANNUALLY:
            return self.amount * 2.0
        elif self.frequency == Frequency.ANNUALLY:
            return self.amount
        elif self.frequency == Frequency.WEEKLY:
            return self.amount * 52.0
        elif self.frequency == Frequency.BIWEEKLY:
            return self.amount * 26.0
        return self.amount

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "name": self.name,
            "amount": self.amount,
            "frequency": self.frequency.value,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "category": self.category,
            "tax_deductible": self.tax_deductible,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Transaction":
        return cls(
            transaction_id=data.get("transaction_id", str(uuid.uuid4())),
            name=data["name"],
            amount=float(data["amount"]),
            frequency=Frequency(data["frequency"]),
            start_date=date.fromisoformat(data["start_date"]),
            end_date=date.fromisoformat(data["end_date"]) if data.get("end_date") else None,
            category=data.get("category", "general"),
            tax_deductible=bool(data.get("tax_deductible", False)),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else _utc_now(),
        )


@dataclass
class Portfolio:
    """Aggregates multiple assets, liabilities, and recurring transactions."""

    name: str
    portfolio_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    assets: List[Asset] = field(default_factory=list)
    transactions: List[Transaction] = field(default_factory=list)
    base_currency: Currency = Currency.USD
    created_at: datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        FinancialValidator.validate_non_empty_string(self.name, "portfolio_name")

    @property
    def total_value(self) -> float:
        """Aggregates total net worth across all constituent holdings."""
        return sum(asset.balance for asset in self.assets)

    @property
    def total_assets(self) -> float:
        """Sums gross balance of all non-debt asset holdings."""
        return sum(asset.balance for asset in self.assets if asset.balance > 0)

    @property
    def total_liabilities(self) -> float:
        """Sums total debt liabilities."""
        return abs(sum(asset.balance for asset in self.assets if asset.balance < 0))

    def get_allocation_by_class(self) -> Dict[AssetClass, float]:
        """Calculates monetary balance total aggregated by AssetClass."""
        allocation: Dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
        for asset in self.assets:
            allocation[asset.asset_class] += asset.balance
        return allocation

    def get_asset_weights(self) -> Dict[str, float]:
        """Calculates normalized weight for each asset relative to gross positive assets."""
        gross = self.total_assets
        if gross <= 0:
            return {asset.asset_id: 0.0 for asset in self.assets}
        return {asset.asset_id: max(0.0, asset.balance) / gross for asset in self.assets}

    def weighted_expected_annual_return(self) -> float:
        """Calculates asset-weighted average expected annual portfolio return."""
        gross = self.total_assets
        if gross <= 0:
            return 0.0
        weighted_sum = sum(max(0.0, a.balance) * a.expected_annual_return for a in self.assets)
        return weighted_sum / gross

    def weighted_annual_volatility(self) -> float:
        """Calculates uncorrelated asset-weighted average portfolio volatility."""
        gross = self.total_assets
        if gross <= 0:
            return 0.0
        weighted_var = sum((max(0.0, a.balance) * a.annual_volatility) ** 2 for a in self.assets)
        return (weighted_var ** 0.5) / gross

    def add_asset(self, asset: Asset) -> None:
        """Adds asset entity to portfolio."""
        self.assets.append(asset)

    def remove_asset(self, asset_id: str) -> bool:
        """Removes asset matching asset_id. Returns True if found and removed."""
        initial_count = len(self.assets)
        self.assets = [a for a in self.assets if a.asset_id != asset_id]
        return len(self.assets) < initial_count

    def add_transaction(self, transaction: Transaction) -> None:
        """Adds cash flow transaction entity to portfolio."""
        self.transactions.append(transaction)

    def remove_transaction(self, transaction_id: str) -> bool:
        """Removes transaction matching transaction_id."""
        initial_count = len(self.transactions)
        self.transactions = [t for t in self.transactions if t.transaction_id != transaction_id]
        return len(self.transactions) < initial_count

    def to_dict(self) -> Dict[str, Any]:
        """Serializes full portfolio domain model structure into JSON dict."""
        return {
            "portfolio_id": self.portfolio_id,
            "name": self.name,
            "base_currency": self.base_currency.value,
            "assets": [asset.to_dict() for asset in self.assets],
            "transactions": [tx.to_dict() for tx in self.transactions],
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Portfolio":
        """Reconstructs portfolio instance from serialized dictionary."""
        portfolio = cls(
            portfolio_id=data.get("portfolio_id", str(uuid.uuid4())),
            name=data["name"],
            base_currency=Currency(data.get("base_currency", Currency.USD.value)),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else _utc_now(),
        )
        if "assets" in data:
            portfolio.assets = [Asset.from_dict(a) for a in data["assets"]]
        if "transactions" in data:
            portfolio.transactions = [Transaction.from_dict(t) for t in data["transactions"]]
        return portfolio