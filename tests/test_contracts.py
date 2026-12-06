"""Validation tests for the frozen parallel-task contracts."""

from datetime import date

import numpy as np
import pytest

from macro_wallet.core.contracts import (
    HouseholdProjection,
    ScenarioPaths,
    SimulationInputs,
    SimulationResult,
    SyntheticDataProvenance,
    SyntheticDataset,
)
from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import Currency
from tests.contract_fixtures import (
    make_household_projection,
    make_provenance,
    make_scenario_paths,
    make_simulation_inputs,
    make_synthetic_dataset,
)


def test_synthetic_dataset_freezes_series_and_provenance():
    dataset = make_synthetic_dataset()

    assert dataset.provenance.data_kind == "synthetic"
    assert dataset.asset_returns["equity"] == (0.02, -0.01, 0.015)
    assert dataset.provenance.assumptions["annual_return"] == 0.04
    with pytest.raises(TypeError):
        dataset.asset_returns["equity"] = (0.0, 0.0, 0.0)
    with pytest.raises(TypeError):
        dataset.provenance.assumptions["annual_return"] = 0.1


@pytest.mark.parametrize(
    "values",
    [
        (0.01, float("nan")),
        (0.01, -1.0),
    ],
)
def test_synthetic_dataset_rejects_invalid_returns(values):
    with pytest.raises(DomainValidationError):
        SyntheticDataset(
            dates=(date(2025, 1, 1), date(2025, 2, 1)),
            asset_returns={"equity": values},
            macro_series={},
            provenance=make_provenance(),
        )


def test_scenario_paths_validate_shape_and_are_read_only():
    paths = make_scenario_paths()

    assert paths.num_paths == 2
    assert paths.horizon_months == 3
    assert paths.asset_returns.shape == (2, 3, 2)
    assert paths.macro_paths["inflation"].shape == (2, 3)
    with pytest.raises(ValueError):
        paths.asset_returns[0, 0, 0] = 0.5

    with pytest.raises(DomainValidationError, match="shape"):
        ScenarioPaths(
            dates=paths.dates,
            asset_ids=paths.asset_ids,
            asset_returns=np.zeros((2, 3, 1)),
            macro_paths={},
            provenance=paths.provenance,
        )


def test_simulation_inputs_adapt_to_existing_config():
    inputs = make_simulation_inputs()
    legacy = inputs.to_legacy_config()

    assert legacy.start_date == inputs.start_date
    assert legacy.horizon_months == inputs.horizon_months
    assert legacy.num_paths == inputs.num_paths
    assert legacy.seed == inputs.seed
    assert legacy.base_currency == Currency.USD


@pytest.mark.parametrize(
    ("horizon_months", "num_paths", "seed"),
    [
        (0, 1, 1),
        (1, 0, 1),
        (1.5, 1, 1),
        (1, 1, -1),
    ],
)
def test_simulation_inputs_reject_invalid_configuration(
    horizon_months,
    num_paths,
    seed,
):
    with pytest.raises(DomainValidationError):
        SimulationInputs(
            start_date=date(2025, 1, 1),
            horizon_months=horizon_months,
            num_paths=num_paths,
            seed=seed,
        )


def test_simulation_result_uses_common_path_and_summary_conventions():
    inputs = make_simulation_inputs()
    result = SimulationResult(
        inputs=inputs,
        path_values=np.array(
            [
                [100.0, 110.0, 105.0, 120.0],
                [100.0, 90.0, 95.0, 80.0],
            ]
        ),
        provenance=make_provenance(),
    )

    assert result.path_values.shape == (2, 4)
    assert set(result.percentiles) == {"p10", "p25", "p50", "p75", "p90"}
    assert result.percentiles["p50"].shape == (4,)
    assert result.metrics.mean_final_value == pytest.approx(100.0)
    assert result.metrics.probability_of_depletion == 0.0
    with pytest.raises(ValueError):
        result.path_values[0, 0] = 0.0

    with pytest.raises(DomainValidationError, match="shape"):
        SimulationResult(
            inputs=inputs,
            path_values=np.zeros((1, 4)),
            provenance=make_provenance(),
        )


def test_household_projection_provides_net_worth_and_cash_flow_paths():
    projection = make_household_projection()

    assert projection.net_worth.shape == (2, 4)
    assert projection.net_worth[0, 0] == pytest.approx(80_000.0)
    assert projection.net_cash_flow.shape == (2, 3)
    assert projection.net_cash_flow[0, 0] == pytest.approx(2_000.0)
    with pytest.raises(ValueError):
        projection.net_worth[0, 0] = 0.0


def test_household_projection_rejects_misaligned_dates_and_balances():
    projection = make_household_projection()
    with pytest.raises(DomainValidationError, match="start date"):
        HouseholdProjection(
            inputs=projection.inputs,
            dates=(
                date(2025, 1, 2),
                date(2025, 2, 1),
                date(2025, 3, 1),
                date(2025, 4, 1),
            ),
            asset_values=projection.asset_values,
            liability_values=projection.liability_values,
            account_balances=projection.account_balances,
            account_tax_categories=projection.account_tax_categories,
            income=projection.income,
            expenses=projection.expenses,
            debt_payments=projection.debt_payments,
            provenance=projection.provenance,
        )
    with pytest.raises(DomainValidationError, match="nonnegative"):
        HouseholdProjection(
            inputs=projection.inputs,
            dates=projection.dates,
            asset_values=projection.asset_values,
            liability_values=-np.ones((2, 4)),
            account_balances=projection.account_balances,
            account_tax_categories=projection.account_tax_categories,
            income=projection.income,
            expenses=projection.expenses,
            debt_payments=projection.debt_payments,
            provenance=projection.provenance,
        )


def test_household_projection_requires_tax_category_for_each_account():
    projection = make_household_projection()
    with pytest.raises(DomainValidationError, match="identical IDs"):
        HouseholdProjection(
            inputs=projection.inputs,
            dates=projection.dates,
            asset_values=projection.asset_values,
            liability_values=projection.liability_values,
            account_balances=projection.account_balances,
            account_tax_categories={"taxable": projection.account_tax_categories["taxable"]},
            income=projection.income,
            expenses=projection.expenses,
            debt_payments=projection.debt_payments,
            provenance=projection.provenance,
        )


def test_household_projection_rejects_account_balances_above_total_assets():
    projection = make_household_projection()
    with pytest.raises(DomainValidationError, match="cannot exceed total asset"):
        HouseholdProjection(
            inputs=projection.inputs,
            dates=projection.dates,
            asset_values=np.zeros((2, 4)),
            liability_values=projection.liability_values,
            account_balances=projection.account_balances,
            account_tax_categories=projection.account_tax_categories,
            income=projection.income,
            expenses=projection.expenses,
            debt_payments=projection.debt_payments,
            provenance=projection.provenance,
        )


def test_provenance_rejects_non_reproducible_assumptions():
    with pytest.raises(DomainValidationError, match="finite"):
        SyntheticDataProvenance(
            generator_name="fixture",
            generator_version="1",
            seed=2,
            assumptions={"volatility": float("inf")},
        )
