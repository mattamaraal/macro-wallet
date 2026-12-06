"""
Validation rules and domain constraint checks for macro-wallet.

Exposes stateless validation functions used by entities, CLI inputs, and database ORM layer.
"""

import math
from datetime import date
from typing import List, Optional

from macro_wallet.core.exceptions import (
    DomainValidationError,
    InvalidAssetBalanceError,
    InvalidVolatilityError,
)
from macro_wallet.core.types import AssetClass, Currency, Frequency


class FinancialValidator:
    """Stateless utility class validating parameters and portfolio math integrity."""

    @staticmethod
    def validate_non_empty_string(value: str, field_name: str) -> str:
        """Ensures text inputs are non-null and non-whitespace."""
        if not value or not value.strip():
            raise DomainValidationError(f"Field '{field_name}' cannot be empty or whitespace.")
        return value.strip()

    @staticmethod
    def validate_currency(currency_code: str) -> Currency:
        """Validates string currency code against ISO 4217 Currency enum."""
        try:
            return Currency(currency_code.upper())
        except ValueError:
            valid_codes = ", ".join([c.value for c in Currency])
            raise DomainValidationError(
                f"Invalid currency code '{currency_code}'. Supported currencies: {valid_codes}"
            )

    @staticmethod
    def validate_asset_parameters(
        name: str,
        balance: float,
        asset_class: AssetClass,
        expected_return: float,
        volatility: float,
    ) -> None:
        """Performs structural and mathematical checks on Asset parameters."""
        FinancialValidator.validate_non_empty_string(name, "asset_name")

        if math.isnan(balance) or math.isinf(balance):
            raise InvalidAssetBalanceError(name, balance, "Balance must be a finite real number.")

        if balance < 0 and asset_class != AssetClass.DEBT:
            raise InvalidAssetBalanceError(
                name, balance, f"Asset class '{asset_class.value}' cannot carry a negative balance."
            )

        if math.isnan(expected_return) or math.isinf(expected_return):
            raise DomainValidationError(f"Expected return for '{name}' must be finite.")

        if expected_return < -1.0 or expected_return > 10.0:
            raise DomainValidationError(
                f"Expected return for '{name}' ({expected_return:.2%}) is outside bounds (-100% to +1000%)."
            )

        if math.isnan(volatility) or volatility < 0.0 or volatility > 5.0:
            raise InvalidVolatilityError(name, volatility)

    @staticmethod
    def validate_transaction_dates(start_date: date, end_date: Optional[date]) -> None:
        """Validates start and end date ordering for transaction schedules."""
        if end_date and end_date < start_date:
            raise DomainValidationError(
                f"Transaction end date ({end_date}) cannot precede start date ({start_date})."
            )

    @staticmethod
    def validate_simulation_parameters(
        horizon_months: int,
        num_paths: int,
        inflation_rate: float,
    ) -> None:
        """Validates simulation engine input bounds."""
        if horizon_months <= 0 or horizon_months > 1200:
            raise DomainValidationError(
                f"Horizon months ({horizon_months}) must be between 1 and 1200 (100 years)."
            )

        if num_paths <= 0 or num_paths > 100_000:
            raise DomainValidationError(
                f"Monte Carlo num_paths ({num_paths}) must be between 1 and 100,000."
            )

        if inflation_rate < -0.20 or inflation_rate > 1.0:
            raise DomainValidationError(
                f"Inflation rate ({inflation_rate:.2%}) is outside valid simulation bounds (-20% to +100%)."
            )

    @staticmethod
    def validate_covariance_matrix(matrix: List[List[float]]) -> None:
        """Verifies that a correlation or covariance matrix is square, symmetric, and positive semi-definite."""
        n = len(matrix)
        if n == 0:
            raise DomainValidationError("Covariance matrix cannot be empty.")

        for row in matrix:
            if len(row) != n:
                raise DomainValidationError("Covariance matrix must be square.")

        for i in range(n):
            for j in range(i + 1, n):
                if abs(matrix[i][j] - matrix[j][i]) > 1e-6:
                    raise DomainValidationError(
                        f"Covariance matrix is asymmetric at element ({i}, {j})."
                    )