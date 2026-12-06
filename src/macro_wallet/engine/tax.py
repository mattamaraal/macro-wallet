"""Configurable progressive income, capital-gains, and withdrawal tax calculations.

The engine intentionally ships without jurisdiction-specific rates. Callers provide
current brackets and tax treatments for the jurisdiction they are modeling.
"""

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Dict, Mapping, Sequence, Tuple

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import TaxCategory


class CapitalGainTerm(str, Enum):
    """Holding-period category used to select the applicable gains schedule."""

    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"


@dataclass(frozen=True)
class TaxBracket:
    """A marginal-rate bracket with an exclusive upper bound."""

    lower_bound: float
    rate: float
    upper_bound: float | None = None

    def __post_init__(self) -> None:
        _validate_finite_nonnegative(self.lower_bound, "Bracket lower bound")
        if self.upper_bound is not None:
            _validate_finite_nonnegative(self.upper_bound, "Bracket upper bound")
            if self.upper_bound <= self.lower_bound:
                raise DomainValidationError(
                    "Tax bracket upper bound must be greater than its lower bound."
                )
        if not math.isfinite(self.rate) or not 0.0 <= self.rate <= 1.0:
            raise DomainValidationError(
                f"Tax bracket rate must be between 0 and 1; received {self.rate!r}."
            )


@dataclass(frozen=True)
class ProgressiveRateSchedule:
    """Ordered, contiguous marginal tax brackets for a single filing context."""

    jurisdiction: str
    tax_year: int
    filing_status: str
    brackets: Tuple[TaxBracket, ...]

    def __post_init__(self) -> None:
        if not self.jurisdiction.strip():
            raise DomainValidationError("Tax jurisdiction cannot be empty.")
        if not 1 <= self.tax_year <= 9999:
            raise DomainValidationError("Tax year must be between 1 and 9999.")
        if not self.filing_status.strip():
            raise DomainValidationError("Filing status cannot be empty.")
        if not self.brackets:
            raise DomainValidationError("A tax schedule must contain at least one bracket.")

        if self.brackets[0].lower_bound != 0.0:
            raise DomainValidationError("The first tax bracket must start at zero.")

        for current, following in zip(self.brackets, self.brackets[1:]):
            if current.upper_bound is None:
                raise DomainValidationError(
                    "Only the final tax bracket may have no upper bound."
                )
            if current.upper_bound != following.lower_bound:
                raise DomainValidationError(
                    "Tax brackets must be ordered and contiguous without gaps or overlaps."
                )

        if self.brackets[-1].upper_bound is not None:
            raise DomainValidationError(
                "The final tax bracket must have no upper bound."
            )

    def calculate_tax(self, taxable_income: float) -> float:
        """Return progressive tax due for nonnegative taxable income."""
        _validate_finite_nonnegative(taxable_income, "Taxable income")
        tax_due = 0.0
        for bracket in self.brackets:
            if taxable_income <= bracket.lower_bound:
                break
            upper = (
                taxable_income
                if bracket.upper_bound is None
                else min(taxable_income, bracket.upper_bound)
            )
            tax_due += (upper - bracket.lower_bound) * bracket.rate
            if bracket.upper_bound is None or taxable_income <= bracket.upper_bound:
                break
        return tax_due

    def marginal_rate(self, taxable_income: float) -> float:
        """Return the rate applying to the next unit of taxable income."""
        _validate_finite_nonnegative(taxable_income, "Taxable income")
        for bracket in self.brackets:
            if bracket.upper_bound is None or taxable_income < bracket.upper_bound:
                return bracket.rate
        return self.brackets[-1].rate


@dataclass(frozen=True)
class TaxRules:
    """Tax schedules and configurable loss and early-withdrawal treatments."""

    ordinary_income_schedule: ProgressiveRateSchedule
    long_term_gains_schedule: ProgressiveRateSchedule
    early_withdrawal_penalty_rate: float = 0.10
    early_withdrawal_age: float = 59.5
    capital_loss_ordinary_offset_limit: float = 0.0
    withdrawal_penalty_categories: Tuple[TaxCategory, ...] = (
        TaxCategory.TAX_DEFERRED_401K,
        TaxCategory.TAX_DEFERRED_IRA,
    )
    capital_loss_offset_order: Tuple[CapitalGainTerm, ...] = (
        CapitalGainTerm.SHORT_TERM,
        CapitalGainTerm.LONG_TERM,
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.early_withdrawal_penalty_rate <= 1.0:
            raise DomainValidationError(
                "Early withdrawal penalty rate must be between 0 and 1."
            )
        _validate_finite_nonnegative(self.early_withdrawal_age, "Early withdrawal age")
        _validate_finite_nonnegative(
            self.capital_loss_ordinary_offset_limit,
            "Capital loss ordinary-income offset limit",
        )
        if set(self.capital_loss_offset_order) != set(CapitalGainTerm):
            raise DomainValidationError(
                "Capital loss offset order must include short-term and long-term gains once each."
            )
        if len(self.capital_loss_offset_order) != len(CapitalGainTerm):
            raise DomainValidationError(
                "Capital loss offset order cannot contain duplicate gain terms."
            )

        schedules = (
            self.ordinary_income_schedule,
            self.long_term_gains_schedule,
        )
        contexts = {
            (schedule.jurisdiction, schedule.tax_year, schedule.filing_status)
            for schedule in schedules
        }
        if len(contexts) != 1:
            raise DomainValidationError(
                "Ordinary-income and capital-gains schedules must share jurisdiction, "
                "tax year, and filing status."
            )


@dataclass(frozen=True)
class AnnualTaxInput:
    """Annual income and realized losses before applying configured loss rules."""

    ordinary_income: float = 0.0
    short_term_gains: float = 0.0
    long_term_gains: float = 0.0
    capital_losses: float = 0.0
    tax_exempt_interest: float = 0.0

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            _validate_finite_nonnegative(value, name.replace("_", " ").capitalize())

    def to_dict(self) -> Dict[str, float]:
        return {
            "ordinary_income": self.ordinary_income,
            "short_term_gains": self.short_term_gains,
            "long_term_gains": self.long_term_gains,
            "capital_losses": self.capital_losses,
            "tax_exempt_interest": self.tax_exempt_interest,
        }


@dataclass(frozen=True)
class TaxCalculation:
    """Breakdown of annual taxable income, offsets, tax, and unused losses."""

    taxable_ordinary_income: float
    taxable_short_term_gains: float
    taxable_long_term_gains: float
    tax_exempt_interest: float
    short_term_loss_offset: float
    long_term_loss_offset: float
    ordinary_income_loss_offset: float
    unused_capital_loss: float
    ordinary_income_tax: float
    long_term_gains_tax: float

    @property
    def total_tax(self) -> float:
        return self.ordinary_income_tax + self.long_term_gains_tax

    @property
    def total_taxable_income(self) -> float:
        return (
            self.taxable_ordinary_income
            + self.taxable_short_term_gains
            + self.taxable_long_term_gains
        )

    @property
    def effective_tax_rate(self) -> float:
        if self.total_taxable_income == 0.0:
            return 0.0
        return self.total_tax / self.total_taxable_income


@dataclass(frozen=True)
class MunicipalYieldComparison:
    """Compare a tax-exempt yield with the after-tax yield of a taxable investment."""

    tax_exempt_yield: float
    taxable_yield: float
    marginal_tax_rate: float
    taxable_yield_after_tax: float
    tax_equivalent_yield: float

    @property
    def municipal_yield_is_higher(self) -> bool:
        return self.tax_exempt_yield > self.taxable_yield_after_tax


def compare_municipal_yields(
    tax_exempt_yield: float,
    taxable_yield: float,
    marginal_tax_rate: float,
) -> MunicipalYieldComparison:
    """Compare annual yields using a caller-supplied marginal tax rate.

    This models interest exemption and taxable interest only. Other taxes,
    credit risk, liquidity, and jurisdiction-specific rules must be considered
    separately by the caller.
    """
    _validate_finite_nonnegative(tax_exempt_yield, "Tax-exempt yield")
    _validate_finite_nonnegative(taxable_yield, "Taxable yield")
    if not math.isfinite(marginal_tax_rate) or not 0.0 <= marginal_tax_rate < 1.0:
        raise DomainValidationError(
            "Marginal tax rate must be finite and between 0 and 1."
        )

    taxable_after_tax = taxable_yield * (1.0 - marginal_tax_rate)
    return MunicipalYieldComparison(
        tax_exempt_yield=tax_exempt_yield,
        taxable_yield=taxable_yield,
        marginal_tax_rate=marginal_tax_rate,
        taxable_yield_after_tax=taxable_after_tax,
        tax_equivalent_yield=tax_exempt_yield / (1.0 - marginal_tax_rate),
    )


@dataclass(frozen=True)
class WithdrawalTax:
    """Tax and penalty estimate for a single account withdrawal."""

    gross_amount: float
    taxable_amount: float
    incremental_income_tax: float
    early_withdrawal_penalty: float

    @property
    def total_tax_and_penalty(self) -> float:
        return self.incremental_income_tax + self.early_withdrawal_penalty

    @property
    def net_amount(self) -> float:
        return self.gross_amount - self.total_tax_and_penalty


@dataclass(frozen=True)
class TaxLot:
    """A quantity of an asset acquired at a known per-unit cost basis."""

    asset_id: str
    acquired_on: date
    quantity: float
    cost_basis_per_unit: float
    current_price_per_unit: float
    replacement_group: str | None = None

    def __post_init__(self) -> None:
        if not self.asset_id.strip():
            raise DomainValidationError("Tax lot asset ID cannot be empty.")
        _validate_finite_nonnegative(self.quantity, "Tax lot quantity")
        if self.quantity == 0.0:
            raise DomainValidationError("Tax lot quantity must be greater than zero.")
        _validate_finite_nonnegative(self.cost_basis_per_unit, "Tax lot cost basis")
        _validate_finite_nonnegative(self.current_price_per_unit, "Tax lot market price")

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price_per_unit

    @property
    def unrealized_gain(self) -> float:
        return self.quantity * (
            self.current_price_per_unit - self.cost_basis_per_unit
        )


@dataclass(frozen=True)
class TaxLotSale:
    """One proposed tax-lot sale and its realized gain or loss."""

    asset_id: str
    acquired_on: date
    quantity_sold: float
    proceeds: float
    cost_basis: float
    realized_gain: float
    term: CapitalGainTerm


@dataclass(frozen=True)
class TaxLotHarvestPlan:
    """Loss-harvesting sales and remaining sale capacity."""

    sales: Tuple[TaxLotSale, ...]
    total_proceeds: float
    short_term_losses: float
    long_term_losses: float
    remaining_proceeds_target: float

    @property
    def total_realized_losses(self) -> float:
        return self.short_term_losses + self.long_term_losses


@dataclass(frozen=True)
class TaxLotHarvestingPolicy:
    """Tax-law assumptions that control loss lot eligibility and holding terms."""

    minimum_loss_amount: float = 0.0
    exclusion_window_days: int = 0
    long_term_holding_days: int = 365

    def __post_init__(self) -> None:
        _validate_finite_nonnegative(self.minimum_loss_amount, "Minimum harvest loss")
        if self.exclusion_window_days < 0:
            raise DomainValidationError("Exclusion window cannot be negative.")
        if self.long_term_holding_days < 0:
            raise DomainValidationError("Long-term holding period cannot be negative.")


class CapitalLossHarvester:
    """Create non-mutating sale plans from eligible loss-bearing tax lots."""

    def __init__(self, policy: TaxLotHarvestingPolicy | None = None) -> None:
        self.policy = policy or TaxLotHarvestingPolicy()

    def plan(
        self,
        lots: Sequence[TaxLot],
        as_of_date: date,
        sale_proceeds_target: float,
        replacement_purchase_dates: Mapping[str, Sequence[date]] | None = None,
    ) -> TaxLotHarvestPlan:
        """Select eligible loss lots up to a proceeds target.

        Lots are prioritized by loss as a proportion of market value. Replacement
        groups with a purchase inside the configured exclusion window are skipped;
        this is opt-in because replacement and wash-sale rules differ by jurisdiction.
        """
        _validate_finite_nonnegative(sale_proceeds_target, "Sale proceeds target")
        if sale_proceeds_target == 0.0:
            raise DomainValidationError("Sale proceeds target must be greater than zero.")

        purchases = replacement_purchase_dates or {}
        excluded_groups = {
            group
            for group, dates in purchases.items()
            if any(
                abs((purchase_date - as_of_date).days)
                <= self.policy.exclusion_window_days
                for purchase_date in dates
            )
        }

        eligible = [
            lot
            for lot in lots
            if self._is_eligible(lot, as_of_date, excluded_groups)
        ]
        eligible.sort(
            key=lambda lot: (
                -(lot.cost_basis_per_unit - lot.current_price_per_unit)
                / lot.current_price_per_unit,
                lot.acquired_on,
                lot.asset_id,
            )
        )

        sales = []
        short_term_losses = 0.0
        long_term_losses = 0.0
        remaining_target = sale_proceeds_target

        for lot in eligible:
            if remaining_target <= 0.0:
                break
            quantity_sold = min(
                lot.quantity,
                remaining_target / lot.current_price_per_unit,
            )
            proceeds = quantity_sold * lot.current_price_per_unit
            cost_basis = quantity_sold * lot.cost_basis_per_unit
            realized_gain = proceeds - cost_basis
            holding_days = (as_of_date - lot.acquired_on).days
            term = (
                CapitalGainTerm.LONG_TERM
                if holding_days >= self.policy.long_term_holding_days
                else CapitalGainTerm.SHORT_TERM
            )
            sales.append(
                TaxLotSale(
                    asset_id=lot.asset_id,
                    acquired_on=lot.acquired_on,
                    quantity_sold=quantity_sold,
                    proceeds=proceeds,
                    cost_basis=cost_basis,
                    realized_gain=realized_gain,
                    term=term,
                )
            )
            if term == CapitalGainTerm.SHORT_TERM:
                short_term_losses += -realized_gain
            else:
                long_term_losses += -realized_gain
            remaining_target -= proceeds

        return TaxLotHarvestPlan(
            sales=tuple(sales),
            total_proceeds=sale_proceeds_target - remaining_target,
            short_term_losses=short_term_losses,
            long_term_losses=long_term_losses,
            remaining_proceeds_target=max(0.0, remaining_target),
        )

    def _is_eligible(
        self,
        lot: TaxLot,
        as_of_date: date,
        excluded_groups: set[str],
    ) -> bool:
        if lot.acquired_on > as_of_date or lot.current_price_per_unit == 0.0:
            return False
        if lot.unrealized_gain >= 0.0:
            return False
        if -lot.unrealized_gain < self.policy.minimum_loss_amount:
            return False
        if lot.replacement_group and lot.replacement_group in excluded_groups:
            return False
        return True


class ProgressiveTaxEngine:
    """Apply caller-supplied progressive tax rules to income and withdrawals."""

    def __init__(self, rules: TaxRules) -> None:
        self.rules = rules

    def calculate_annual_tax(self, income: AnnualTaxInput) -> TaxCalculation:
        """Calculate income tax after capital-loss offsets and exempt-interest treatment."""
        remaining_loss = income.capital_losses
        offsets = {
            CapitalGainTerm.SHORT_TERM: 0.0,
            CapitalGainTerm.LONG_TERM: 0.0,
        }
        gains = {
            CapitalGainTerm.SHORT_TERM: income.short_term_gains,
            CapitalGainTerm.LONG_TERM: income.long_term_gains,
        }

        for term in self.rules.capital_loss_offset_order:
            offset = min(gains[term], remaining_loss)
            offsets[term] = offset
            remaining_loss -= offset

        ordinary_offset = min(
            income.ordinary_income,
            remaining_loss,
            self.rules.capital_loss_ordinary_offset_limit,
        )
        remaining_loss -= ordinary_offset

        taxable_ordinary = income.ordinary_income - ordinary_offset
        taxable_short_term = (
            income.short_term_gains - offsets[CapitalGainTerm.SHORT_TERM]
        )
        taxable_long_term = (
            income.long_term_gains - offsets[CapitalGainTerm.LONG_TERM]
        )
        ordinary_tax = self.rules.ordinary_income_schedule.calculate_tax(
            taxable_ordinary + taxable_short_term
        )
        long_term_tax = self.rules.long_term_gains_schedule.calculate_tax(
            taxable_long_term
        )

        return TaxCalculation(
            taxable_ordinary_income=taxable_ordinary,
            taxable_short_term_gains=taxable_short_term,
            taxable_long_term_gains=taxable_long_term,
            tax_exempt_interest=income.tax_exempt_interest,
            short_term_loss_offset=offsets[CapitalGainTerm.SHORT_TERM],
            long_term_loss_offset=offsets[CapitalGainTerm.LONG_TERM],
            ordinary_income_loss_offset=ordinary_offset,
            unused_capital_loss=remaining_loss,
            ordinary_income_tax=ordinary_tax,
            long_term_gains_tax=long_term_tax,
        )

    def calculate_withdrawal_tax(
        self,
        amount: float,
        account_category: TaxCategory,
        age: float,
        existing_ordinary_income: float = 0.0,
        taxable_amount: float | None = None,
        penalty_exempt: bool = False,
    ) -> WithdrawalTax:
        """Estimate incremental tax and any applicable early-withdrawal penalty.

        Tax-deferred withdrawals default to fully taxable. Roth IRA withdrawals
        default to tax-free; callers can supply a taxable portion when applicable.
        Taxable-account withdrawals default to no ordinary income because realized
        gains must be supplied separately to ``calculate_annual_tax``.
        """
        _validate_finite_nonnegative(amount, "Withdrawal amount")
        _validate_finite_nonnegative(age, "Age")
        _validate_finite_nonnegative(existing_ordinary_income, "Existing ordinary income")

        if taxable_amount is None:
            taxable_amount = (
                amount
                if account_category
                in (
                    TaxCategory.TAX_DEFERRED_401K,
                    TaxCategory.TAX_DEFERRED_IRA,
                    TaxCategory.TAX_DEFERRED_529,
                )
                else 0.0
            )
        _validate_finite_nonnegative(taxable_amount, "Taxable withdrawal amount")
        if taxable_amount > amount:
            raise DomainValidationError(
                "Taxable withdrawal amount cannot exceed gross withdrawal amount."
            )

        schedule = self.rules.ordinary_income_schedule
        incremental_tax = schedule.calculate_tax(
            existing_ordinary_income + taxable_amount
        ) - schedule.calculate_tax(existing_ordinary_income)

        penalty = 0.0
        if (
            account_category in self.rules.withdrawal_penalty_categories
            and age < self.rules.early_withdrawal_age
            and not penalty_exempt
        ):
            penalty = amount * self.rules.early_withdrawal_penalty_rate

        return WithdrawalTax(
            gross_amount=amount,
            taxable_amount=taxable_amount,
            incremental_income_tax=incremental_tax,
            early_withdrawal_penalty=penalty,
        )


def _validate_finite_nonnegative(value: float, label: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise DomainValidationError(
            f"{label} must be a finite nonnegative number; received {value!r}."
        )
