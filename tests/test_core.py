"""
Unit Test Suite for macro_wallet.core models, types, and validators.
"""

import math
from datetime import date, datetime
import pytest

from macro_wallet.core.exceptions import (
    DomainValidationError,
    InvalidAssetBalanceError,
    InvalidVolatilityError,
)
from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import AssetClass, Currency, Frequency, TaxCategory
from macro_wallet.core.validators import FinancialValidator
from tests.factories import create_diversified_portfolio, create_sample_asset, create_sample_transaction


class TestAssetModel:
    """Tests for Asset entity domain behavior and invariants."""

    def test_asset_initialization_valid(self):
        asset = create_sample_asset()
        assert asset.name == "Test Equity Index"
        assert asset.balance == 50000.0
        assert asset.expected_annual_return == 0.08
        assert asset.annual_volatility == 0.15

    def test_asset_negative_balance_non_debt_raises_error(self):
        with pytest.raises(InvalidAssetBalanceError):
            create_sample_asset(balance=-500.0, asset_class=AssetClass.DOMESTIC_EQUITY)

    def test_asset_negative_balance_allowed_for_debt(self):
        asset = create_sample_asset(balance=-250000.0, asset_class=AssetClass.DEBT)
        assert asset.balance == -250000.0

    def test_asset_invalid_volatility_raises_error(self):
        with pytest.raises(InvalidVolatilityError):
            create_sample_asset(volatility=-0.05)

    def test_update_balance_valid(self):
        asset = create_sample_asset(balance=1000.0)
        delta = asset.update_balance(1500.0)
        assert asset.balance == 1500.0
        assert delta == 500.0

    def test_update_balance_invalid_rolls_back(self):
        asset = create_sample_asset(balance=1000.0, asset_class=AssetClass.CASH)
        with pytest.raises(InvalidAssetBalanceError):
            asset.update_balance(-500.0)
        assert asset.balance == 1000.0  # Balance preserved on failure

    def test_monthly_return_and_volatility_math(self):
        asset = create_sample_asset(expected_return=0.12, volatility=0.20)
        expected_m_return = (1.12 ** (1.0 / 12.0)) - 1.0
        expected_m_vol = 0.20 / (12.0 ** 0.5)

        assert pytest.approx(asset.expected_monthly_return(), rel=1e-5) == expected_m_return
        assert pytest.approx(asset.expected_monthly_volatility(), rel=1e-5) == expected_m_vol

    def test_asset_serialization(self):
        asset = create_sample_asset()
        serialized = asset.to_dict()
        reconstructed = Asset.from_dict(serialized)

        assert reconstructed.asset_id == asset.asset_id
        assert reconstructed.name == asset.name
        assert reconstructed.balance == asset.balance
        assert reconstructed.asset_class == asset.asset_class


class TestTransactionModel:
    """Tests for scheduled Transaction domain logic."""

    def test_transaction_activity_check(self):
        start = date(2026, 1, 1)
        end = date(2026, 12, 31)
        tx = create_sample_transaction(start_date=start, end_date=end)

        assert not tx.is_active(date(2025, 12, 31))
        assert tx.is_active(date(2026, 6, 15))
        assert not tx.is_active(date(2027, 1, 1))

    def test_transaction_invalid_date_order_raises_error(self):
        with pytest.raises(DomainValidationError):
            create_sample_transaction(start_date=date(2026, 6, 1), end_date=date(2026, 1, 1))

    def test_applies_on_month_recurrence(self):
        tx_monthly = create_sample_transaction(frequency=Frequency.MONTHLY, start_date=date(2026, 1, 1))
        tx_annual = create_sample_transaction(frequency=Frequency.ANNUALLY, start_date=date(2026, 3, 1))

        assert tx_monthly.applies_on_month(date(2026, 5, 1))
        assert tx_annual.applies_on_month(date(2026, 3, 15))
        assert not tx_annual.applies_on_month(date(2026, 4, 15))

    def test_annual_equivalent_amount(self):
        tx_m = create_sample_transaction(amount=1000.0, frequency=Frequency.MONTHLY)
        tx_q = create_sample_transaction(amount=3000.0, frequency=Frequency.QUARTERLY)

        assert tx_m.annual_equivalent_amount() == 12000.0
        assert tx_q.annual_equivalent_amount() == 12000.0


class TestPortfolioModel:
    """Tests for Portfolio aggregate root methods."""

    def test_portfolio_aggregations(self):
        portfolio = create_diversified_portfolio(cash_balance=10000.0, equity_balance=50000.0, bond_balance=20000.0)
        assert portfolio.total_assets == 80000.0
        assert portfolio.total_liabilities == 0.0
        assert portfolio.total_value == 80000.0

    def test_portfolio_asset_weight_calculations(self):
        portfolio = create_diversified_portfolio(cash_balance=20000.0, equity_balance=80000.0, bond_balance=0.0)
        weights = portfolio.get_asset_weights()
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)

    def test_remove_asset(self):
        portfolio = create_diversified_portfolio()
        target_asset = portfolio.assets[0]
        initial_count = len(portfolio.assets)

        removed = portfolio.remove_asset(target_asset.asset_id)
        assert removed is True
        assert len(portfolio.assets) == initial_count - 1

    def test_portfolio_serialization_roundtrip(self):
        portfolio = create_diversified_portfolio()
        serialized = portfolio.to_dict()
        reconstructed = Portfolio.from_dict(serialized)

        assert reconstructed.portfolio_id == portfolio.portfolio_id
        assert reconstructed.name == portfolio.name
        assert len(reconstructed.assets) == len(portfolio.assets)
        assert len(reconstructed.transactions) == len(portfolio.transactions)


class TestFinancialValidator:
    """Tests for FinancialValidator utility logic."""

    def test_validate_non_empty_string(self):
        assert FinancialValidator.validate_non_empty_string("  Portfolio A ", "name") == "Portfolio A"
        with pytest.raises(DomainValidationError):
            FinancialValidator.validate_non_empty_string("   ", "name")

    def test_validate_currency(self):
        assert FinancialValidator.validate_currency("usd") == Currency.USD
        with pytest.raises(DomainValidationError):
            FinancialValidator.validate_currency("XYZ_INVALID")

    def test_validate_covariance_matrix_asymmetric(self):
        matrix = [[1.0, 0.5], [0.2, 1.0]]
        with pytest.raises(DomainValidationError):
            FinancialValidator.validate_covariance_matrix(matrix)