"""
Compounding and Inflation Adjustment Engine for macro-wallet.

Provides math models for interest schedule compounding, continuous compounding,
present value/future value discounting, real vs. nominal return conversions,
and multi-tier inflation index curves.
"""

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Union

from macro_wallet.core.exceptions import DomainValidationError, SimulationError
from macro_wallet.core.types import Frequency
from macro_wallet.core.validators import FinancialValidator


class CompoundingFrequency(str):
    """Supported compounding frequencies for interest calculations."""
    CONTINUOUS = "continuous"
    DAILY = "daily"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    SEMI_ANNUALLY = "semi_annually"
    ANNUALLY = "annually"


@dataclass
class InflationCurve:
    """
    Represents a time-varying annual inflation rate forecast schedule.
    Allows modeling variable inflation shocks across different simulation horizons.
    """

    base_rate: float
    rate_adjustments: Dict[int, float] = field(default_factory=dict)  # month_index -> annual_rate

    def __post_init__(self) -> None:
        if self.base_rate < -0.50 or self.base_rate > 2.0:
            raise DomainValidationError(f"Base inflation rate {self.base_rate:.2%} is outside realistic bounds.")
        for month, rate in self.rate_adjustments.items():
            if month < 0:
                raise DomainValidationError(f"Invalid month index in inflation curve: {month}")
            if rate < -0.50 or rate > 2.0:
                raise DomainValidationError(f"Inflation rate adjustment {rate:.2%} at month {month} is out of bounds.")

    def get_annual_rate(self, month_index: int) -> float:
        """Returns the active annual inflation rate for a given projection month."""
        return self.rate_adjustments.get(month_index, self.base_rate)

    def get_monthly_factor(self, month_index: int) -> float:
        """Calculates the monthly purchasing power inflation multiplier for a specific month."""
        annual_rate = self.get_annual_rate(month_index)
        return (1.0 + annual_rate) ** (1.0 / 12.0)


class InterestCalculator:
    """Mathematical utility class for compounding interest, present value, and yield calculations."""

    @staticmethod
    def get_compounding_periods_per_year(compounding: Union[CompoundingFrequency, str]) -> float:
        """Returns the number of compounding periods n per year."""
        comp = str(compounding).lower()
        if comp == CompoundingFrequency.DAILY:
            return 365.0
        elif comp == CompoundingFrequency.MONTHLY:
            return 12.0
        elif comp == CompoundingFrequency.QUARTERLY:
            return 4.0
        elif comp == CompoundingFrequency.SEMI_ANNUALLY:
            return 2.0
        elif comp == CompoundingFrequency.ANNUALLY:
            return 1.0
        elif comp == CompoundingFrequency.CONTINUOUS:
            return float("inf")
        else:
            raise DomainValidationError(f"Unsupported compounding frequency: {compounding}")

    @staticmethod
    def calculate_future_value(
        principal: float,
        nominal_annual_rate: float,
        years: float,
        compounding: Union[CompoundingFrequency, str] = CompoundingFrequency.MONTHLY,
    ) -> float:
        """
        Calculates Future Value (FV) given principal, nominal annual rate, time, and compounding style.
        
        Formula (Discrete): FV = P * (1 + r / n)^(n * t)
        Formula (Continuous): FV = P * e^(r * t)
        """
        if principal < 0:
            raise DomainValidationError(f"Principal amount cannot be negative: {principal}")
        if years < 0:
            raise DomainValidationError(f"Time horizon in years cannot be negative: {years}")

        comp = str(compounding).lower()
        if comp == CompoundingFrequency.CONTINUOUS:
            return principal * math.exp(nominal_annual_rate * years)

        n = InterestCalculator.get_compounding_periods_per_year(comp)
        period_rate = nominal_annual_rate / n
        total_periods = n * years
        return principal * ((1.0 + period_rate) ** total_periods)

    @staticmethod
    def calculate_present_value(
        future_value: float,
        discount_rate: float,
        years: float,
        compounding: Union[CompoundingFrequency, str] = CompoundingFrequency.ANNUALLY,
    ) -> float:
        """Calculates Present Value (PV) by discounting future value back to present time."""
        if years < 0:
            raise DomainValidationError("Discounting time horizon cannot be negative.")

        comp = str(compounding).lower()
        if comp == CompoundingFrequency.CONTINUOUS:
            return future_value * math.exp(-discount_rate * years)

        n = InterestCalculator.get_compounding_periods_per_year(comp)
        period_rate = discount_rate / n
        total_periods = n * years
        return future_value / ((1.0 + period_rate) ** total_periods)

    @staticmethod
    def nominal_to_real_rate(nominal_rate: float, inflation_rate: float) -> float:
        """
        Converts nominal annual interest rate to real interest rate using the Fisher Effect equation:
        1 + r_real = (1 + r_nominal) / (1 + r_inflation)
        """
        if inflation_rate <= -1.0:
            raise DomainValidationError("Inflation rate cannot be -100% or lower.")
        return ((1.0 + nominal_rate) / (1.0 + inflation_rate)) - 1.0

    @staticmethod
    def real_to_nominal_rate(real_rate: float, inflation_rate: float) -> float:
        """Converts real interest rate to nominal rate given an expected inflation rate."""
        return ((1.0 + real_rate) * (1.0 + inflation_rate)) - 1.0

    @staticmethod
    def effective_annual_rate(
        nominal_rate: float, compounding: Union[CompoundingFrequency, str]
    ) -> float:
        """
        Calculates Effective Annual Rate (EAR) / Annual Percentage Yield (APY) from nominal rate.
        
        EAR = (1 + r / n)^n - 1
        EAR_continuous = e^r - 1
        """
        comp = str(compounding).lower()
        if comp == CompoundingFrequency.CONTINUOUS:
            return math.exp(nominal_rate) - 1.0

        n = InterestCalculator.get_compounding_periods_per_year(comp)
        return ((1.0 + nominal_rate / n) ** n) - 1.0


class RealPurchasingPowerEngine:
    """
    Engine for tracking purchasing power loss and deflating nominal cash flow traces
    over multi-year simulation timelines.
    """

    def __init__(self, inflation_curve: InflationCurve) -> None:
        self.inflation_curve = inflation_curve

    def compute_cumulative_inflation_index(self, months: int) -> List[float]:
        """
        Computes the cumulative price index array across a simulation timeline.
        Index starts at 1.0 at step 0.
        """
        index_series = [1.0]
        current_index = 1.0

        for month in range(1, months + 1):
            monthly_factor = self.inflation_curve.get_monthly_factor(month - 1)
            current_index *= monthly_factor
            index_series.append(current_index)

        return index_series

    def deflate_nominal_series(self, nominal_values: List[float]) -> List[float]:
        """Converts a nominal cash flow array into constant purchasing power real currency values."""
        months = len(nominal_values) - 1
        if months < 0:
            return []

        inflation_indices = self.compute_cumulative_inflation_index(months)
        return [nominal / index for nominal, index in zip(nominal_values, inflation_indices)]