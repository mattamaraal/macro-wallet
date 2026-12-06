"""
Synthetic Dataset Generators and Test Factories for macro-wallet.

Provides deterministic and randomized sample dataset generators for Portfolios,
Assets, Transactions, and Inflation Curves used across unit and integration tests.
"""

import random
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional
import uuid

from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import (
    AccountType,
    AssetClass,
    Currency,
    Frequency,
    TaxCategory,
)
from macro_wallet.engine.compounding import InflationCurve
from macro_wallet.engine.rebalancing import TargetAllocation


def create_sample_asset(
    name: str = "Test Equity Index",
    asset_class: AssetClass = AssetClass.GLOBAL_EQUITY,
    balance: float = 50000.0,
    expected_return: float = 0.08,
    volatility: float = 0.15,
    currency: Currency = Currency.USD,
    tax_category: TaxCategory = TaxCategory.TAXABLE,
) -> Asset:
    """Creates a single valid Asset instance for testing."""
    return Asset(
        asset_id=str(uuid.uuid4()),
        name=name,
        asset_class=asset_class,
        balance=balance,
        expected_annual_return=expected_return,
        annual_volatility=volatility,
        currency=currency,
        tax_category=tax_category,
    )


def create_sample_transaction(
    name: str = "Salary Inflow",
    amount: float = 5000.0,
    frequency: Frequency = Frequency.MONTHLY,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    category: str = "income",
    tax_deductible: bool = False,
) -> Transaction:
    """Creates a single valid Transaction instance for testing."""
    s_date = start_date or date.today()
    return Transaction(
        transaction_id=str(uuid.uuid4()),
        name=name,
        amount=amount,
        frequency=frequency,
        start_date=s_date,
        end_date=end_date,
        category=category,
        tax_deductible=tax_deductible,
    )


def create_diversified_portfolio(
    name: str = "Diversified Test Portfolio",
    cash_balance: float = 20000.0,
    equity_balance: float = 100000.0,
    bond_balance: float = 30000.0,
) -> Portfolio:
    """Generates a standard balanced multi-asset portfolio entity."""
    portfolio = Portfolio(name=name, base_currency=Currency.USD)

    portfolio.add_asset(
        create_sample_asset(
            name="Emergency Cash Savings",
            asset_class=AssetClass.CASH,
            balance=cash_balance,
            expected_return=0.03,
            volatility=0.005,
        )
    )
    portfolio.add_asset(
        create_sample_asset(
            name="US Total Market ETF",
            asset_class=AssetClass.DOMESTIC_EQUITY,
            balance=equity_balance * 0.6,
            expected_return=0.09,
            volatility=0.16,
        )
    )
    portfolio.add_asset(
        create_sample_asset(
            name="International Developed ETF",
            asset_class=AssetClass.GLOBAL_EQUITY,
            balance=equity_balance * 0.4,
            expected_return=0.075,
            volatility=0.18,
        )
    )
    portfolio.add_asset(
        create_sample_asset(
            name="Intermediate Treasury Bond ETF",
            asset_class=AssetClass.FIXED_INCOME_GOVT,
            balance=bond_balance,
            expected_return=0.045,
            volatility=0.06,
        )
    )

    # Attach core monthly cash flows
    portfolio.add_transaction(
        create_sample_transaction(
            name="Monthly Net Salary",
            amount=6500.0,
            frequency=Frequency.MONTHLY,
            category="income",
        )
    )
    portfolio.add_transaction(
        create_sample_transaction(
            name="Mortgage & Utilities",
            amount=-2800.0,
            frequency=Frequency.MONTHLY,
            category="housing",
        )
    )
    portfolio.add_transaction(
        create_sample_transaction(
            name="Annual Insurance Premium",
            amount=-1200.0,
            frequency=Frequency.ANNUALLY,
            category="insurance",
        )
    )

    return portfolio


def create_random_portfolio_dataset(seed: int = 42, num_assets: int = 5) -> Portfolio:
    """Generates a pseudo-randomized portfolio for stress testing and Monte Carlo validation."""
    random.seed(seed)
    portfolio = Portfolio(name=f"Random Portfolio {seed}")

    asset_classes = list(AssetClass)
    for i in range(num_assets):
        ac = random.choice(asset_classes)
        bal = round(random.uniform(1000.0, 150000.0), 2)
        ret = round(random.uniform(-0.02, 0.20), 4)
        vol = round(random.uniform(0.01, 0.35), 4)

        portfolio.add_asset(
            Asset(
                name=f"Random Asset {i+1} ({ac.value})",
                asset_class=ac,
                balance=bal,
                expected_annual_return=ret,
                annual_volatility=vol,
            )
        )

    return portfolio


def create_sample_target_allocation() -> TargetAllocation:
    """Generates a standard 60/30/10 target asset allocation structure."""
    return TargetAllocation(
        target_weights={
            AssetClass.CASH: 0.10,
            AssetClass.DOMESTIC_EQUITY: 0.40,
            AssetClass.GLOBAL_EQUITY: 0.20,
            AssetClass.FIXED_INCOME_GOVT: 0.30,
            AssetClass.EMERGING_MARKETS: 0.0,
            AssetClass.FIXED_INCOME_CORP: 0.0,
            AssetClass.REAL_ESTATE: 0.0,
            AssetClass.COMMODITIES: 0.0,
            AssetClass.CRYPTOASSETS: 0.0,
            AssetClass.DEBT: 0.0,
        },
        rebalance_threshold=0.05,
    )


def create_sample_inflation_curve() -> InflationCurve:
    """Generates a baseline inflation curve with an inflation spike model."""
    return InflationCurve(
        base_rate=0.025,
        rate_adjustments={
            12: 0.045,
            13: 0.050,
            14: 0.048,
            24: 0.030,
        },
    )