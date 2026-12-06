from datetime import date

import pytest

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import TaxCategory
from macro_wallet.engine.tax import (
    AnnualTaxInput,
    CapitalLossHarvester,
    CapitalGainTerm,
    ProgressiveRateSchedule,
    ProgressiveTaxEngine,
    TaxBracket,
    TaxLot,
    TaxLotHarvestingPolicy,
    TaxRules,
    compare_municipal_yields,
)


def build_schedule(
    brackets: tuple[TaxBracket, ...],
    *,
    jurisdiction: str = "Example",
) -> ProgressiveRateSchedule:
    return ProgressiveRateSchedule(
        jurisdiction=jurisdiction,
        tax_year=2026,
        filing_status="individual",
        brackets=brackets,
    )


def build_engine(
    *,
    ordinary_brackets: tuple[TaxBracket, ...] | None = None,
    capital_gains_brackets: tuple[TaxBracket, ...] | None = None,
    **rule_options: object,
) -> ProgressiveTaxEngine:
    ordinary = build_schedule(
        ordinary_brackets
        or (
            TaxBracket(0.0, 0.10, 10_000.0),
            TaxBracket(10_000.0, 0.20, 20_000.0),
            TaxBracket(20_000.0, 0.30),
        )
    )
    capital_gains = build_schedule(
        capital_gains_brackets
        or (
            TaxBracket(0.0, 0.0, 10_000.0),
            TaxBracket(10_000.0, 0.15),
        )
    )
    return ProgressiveTaxEngine(TaxRules(ordinary, capital_gains, **rule_options))


def test_progressive_schedule_applies_marginal_rates_and_boundaries():
    schedule = build_schedule(
        (
            TaxBracket(0.0, 0.10, 10_000.0),
            TaxBracket(10_000.0, 0.20, 20_000.0),
            TaxBracket(20_000.0, 0.30),
        )
    )

    assert schedule.calculate_tax(10_000.0) == 1_000.0
    assert schedule.calculate_tax(25_000.0) == 4_500.0
    assert schedule.marginal_rate(20_000.0) == 0.30


def test_tax_calculation_applies_distinct_short_and_long_term_schedules():
    engine = build_engine()

    result = engine.calculate_annual_tax(
        AnnualTaxInput(
            ordinary_income=10_000.0,
            short_term_gains=5_000.0,
            long_term_gains=12_000.0,
            tax_exempt_interest=800.0,
        )
    )

    assert result.ordinary_income_tax == 2_000.0
    assert result.long_term_gains_tax == 300.0
    assert result.total_tax == 2_300.0
    assert result.tax_exempt_interest == 800.0
    assert result.total_taxable_income == 27_000.0


def test_municipal_yield_comparison_reports_tax_equivalent_return():
    comparison = compare_municipal_yields(
        tax_exempt_yield=0.04,
        taxable_yield=0.055,
        marginal_tax_rate=0.25,
    )

    assert comparison.taxable_yield_after_tax == pytest.approx(0.04125)
    assert comparison.tax_equivalent_yield == pytest.approx(0.04 / 0.75)
    assert not comparison.municipal_yield_is_higher


def test_municipal_yield_is_preferred_when_taxable_return_is_lower():
    comparison = compare_municipal_yields(
        tax_exempt_yield=0.05,
        taxable_yield=0.04,
        marginal_tax_rate=0.30,
    )

    assert comparison.municipal_yield_is_higher


@pytest.mark.parametrize(
    ("tax_exempt_yield", "taxable_yield", "marginal_tax_rate"),
    [
        (-0.01, 0.05, 0.2),
        (0.03, -0.01, 0.2),
        (0.03, 0.05, 1.0),
        (0.03, 0.05, float("nan")),
    ],
)
def test_municipal_yield_comparison_rejects_invalid_assumptions(
    tax_exempt_yield,
    taxable_yield,
    marginal_tax_rate,
):
    with pytest.raises(DomainValidationError):
        compare_municipal_yields(
            tax_exempt_yield,
            taxable_yield,
            marginal_tax_rate,
        )


def test_capital_losses_offset_gains_in_configured_order_and_carry_forward():
    engine = build_engine(
        capital_loss_offset_order=(
            CapitalGainTerm.LONG_TERM,
            CapitalGainTerm.SHORT_TERM,
        )
    )

    result = engine.calculate_annual_tax(
        AnnualTaxInput(
            ordinary_income=10_000.0,
            short_term_gains=4_000.0,
            long_term_gains=3_000.0,
            capital_losses=10_000.0,
        )
    )

    assert result.long_term_loss_offset == 3_000.0
    assert result.short_term_loss_offset == 4_000.0
    assert result.unused_capital_loss == 3_000.0
    assert result.taxable_short_term_gains == 0.0
    assert result.taxable_long_term_gains == 0.0


def test_capital_losses_only_offset_ordinary_income_to_configured_limit():
    engine = build_engine(capital_loss_ordinary_offset_limit=2_000.0)

    result = engine.calculate_annual_tax(
        AnnualTaxInput(ordinary_income=10_000.0, capital_losses=5_000.0)
    )

    assert result.ordinary_income_loss_offset == 2_000.0
    assert result.taxable_ordinary_income == 8_000.0
    assert result.unused_capital_loss == 3_000.0


def test_tax_deferred_early_withdrawal_calculates_incremental_tax_and_penalty():
    engine = build_engine()

    result = engine.calculate_withdrawal_tax(
        amount=10_000.0,
        account_category=TaxCategory.TAX_DEFERRED_401K,
        age=40.0,
        existing_ordinary_income=20_000.0,
    )

    assert result.taxable_amount == 10_000.0
    assert result.incremental_income_tax == 3_000.0
    assert result.early_withdrawal_penalty == 1_000.0
    assert result.net_amount == 6_000.0


def test_penalty_exemption_and_roth_withdrawal_treatment():
    engine = build_engine()

    exempt = engine.calculate_withdrawal_tax(
        10_000.0,
        TaxCategory.TAX_DEFERRED_IRA,
        age=40.0,
        penalty_exempt=True,
    )
    roth = engine.calculate_withdrawal_tax(
        10_000.0,
        TaxCategory.ROTH_IRA,
        age=40.0,
    )

    assert exempt.early_withdrawal_penalty == 0.0
    assert exempt.incremental_income_tax > 0.0
    assert roth.taxable_amount == 0.0
    assert roth.total_tax_and_penalty == 0.0


def test_taxable_part_of_roth_withdrawal_can_be_provided_explicitly():
    engine = build_engine()

    result = engine.calculate_withdrawal_tax(
        amount=10_000.0,
        account_category=TaxCategory.ROTH_IRA,
        age=40.0,
        taxable_amount=2_000.0,
    )

    assert result.taxable_amount == 2_000.0
    assert result.incremental_income_tax == 200.0


@pytest.mark.parametrize(
    "brackets",
    [
        (),
        (TaxBracket(1.0, 0.10),),
        (TaxBracket(0.0, 0.10, 5_000.0), TaxBracket(6_000.0, 0.20)),
        (TaxBracket(0.0, 0.10, 5_000.0),),
    ],
)
def test_invalid_progressive_bracket_schedules_are_rejected(brackets):
    with pytest.raises(DomainValidationError):
        build_schedule(brackets)


def test_tax_schedules_must_match_jurisdiction_year_and_filing_status():
    ordinary = build_schedule((TaxBracket(0.0, 0.10),), jurisdiction="A")
    capital_gains = build_schedule((TaxBracket(0.0, 0.05),), jurisdiction="B")

    with pytest.raises(DomainValidationError, match="share jurisdiction"):
        TaxRules(ordinary, capital_gains)


def test_tax_inputs_and_withdrawals_reject_negative_amounts():
    engine = build_engine()

    with pytest.raises(DomainValidationError):
        AnnualTaxInput(ordinary_income=-1.0)
    with pytest.raises(DomainValidationError):
        engine.calculate_withdrawal_tax(
            amount=-1.0,
            account_category=TaxCategory.TAX_DEFERRED_IRA,
            age=40.0,
        )
    with pytest.raises(DomainValidationError):
        engine.calculate_withdrawal_tax(
            amount=10.0,
            account_category=TaxCategory.TAX_DEFERRED_IRA,
            age=40.0,
            taxable_amount=10.01,
        )


def test_loss_harvester_prioritizes_loss_ratio_and_caps_sale_proceeds():
    lots = (
        TaxLot(
            asset_id="moderate-loss",
            acquired_on=date(2025, 1, 1),
            quantity=10.0,
            cost_basis_per_unit=110.0,
            current_price_per_unit=100.0,
        ),
        TaxLot(
            asset_id="large-loss",
            acquired_on=date(2025, 2, 1),
            quantity=10.0,
            cost_basis_per_unit=150.0,
            current_price_per_unit=100.0,
        ),
        TaxLot(
            asset_id="gain",
            acquired_on=date(2025, 3, 1),
            quantity=10.0,
            cost_basis_per_unit=80.0,
            current_price_per_unit=100.0,
        ),
    )

    plan = CapitalLossHarvester().plan(
        lots,
        as_of_date=date(2026, 12, 1),
        sale_proceeds_target=500.0,
    )

    assert len(plan.sales) == 1
    assert plan.sales[0].asset_id == "large-loss"
    assert plan.total_proceeds == 500.0
    assert plan.total_realized_losses == 250.0
    assert plan.remaining_proceeds_target == 0.0


def test_loss_harvester_respects_replacement_exclusion_window():
    lot = TaxLot(
        asset_id="tax-lot",
        acquired_on=date(2025, 1, 1),
        quantity=5.0,
        cost_basis_per_unit=120.0,
        current_price_per_unit=100.0,
        replacement_group="broad-market",
    )
    harvester = CapitalLossHarvester(
        TaxLotHarvestingPolicy(exclusion_window_days=30)
    )

    plan = harvester.plan(
        [lot],
        as_of_date=date(2026, 1, 1),
        sale_proceeds_target=500.0,
        replacement_purchase_dates={
            "broad-market": (date(2025, 12, 20),)
        },
    )

    assert plan.sales == ()
    assert plan.total_proceeds == 0.0
    assert plan.remaining_proceeds_target == 500.0


def test_loss_harvester_reports_holding_term_and_keeps_lots_unchanged():
    lot = TaxLot(
        asset_id="short-term",
        acquired_on=date(2026, 6, 1),
        quantity=2.0,
        cost_basis_per_unit=110.0,
        current_price_per_unit=100.0,
    )

    plan = CapitalLossHarvester().plan(
        [lot],
        as_of_date=date(2026, 12, 1),
        sale_proceeds_target=100.0,
    )

    assert plan.sales[0].term == CapitalGainTerm.SHORT_TERM
    assert plan.short_term_losses == 10.0
    assert lot.quantity == 2.0


def test_loss_harvester_rejects_invalid_sale_targets():
    with pytest.raises(DomainValidationError):
        CapitalLossHarvester().plan(
            [],
            as_of_date=date(2026, 1, 1),
            sale_proceeds_target=0.0,
        )
