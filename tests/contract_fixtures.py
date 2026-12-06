"""Small deterministic fixtures implementing the shared simulation contracts."""

from datetime import date

import numpy as np

from macro_wallet.core.contracts import (
    HouseholdProjection,
    ScenarioPaths,
    SimulationInputs,
    SyntheticDataProvenance,
    SyntheticDataset,
)
from macro_wallet.core.types import Currency, TaxCategory


def make_provenance(seed: int | None = 17) -> SyntheticDataProvenance:
    return SyntheticDataProvenance(
        generator_name="contract-fixture",
        generator_version="1",
        seed=seed,
        assumptions={"annual_return": 0.04, "description": "test-only synthetic data"},
    )


def make_synthetic_dataset() -> SyntheticDataset:
    return SyntheticDataset(
        dates=(
            date(2025, 1, 1),
            date(2025, 2, 1),
            date(2025, 3, 1),
        ),
        asset_returns={
            "equity": (0.02, -0.01, 0.015),
            "bond": (0.003, 0.002, 0.004),
        },
        macro_series={"inflation": (0.02, 0.021, 0.019)},
        provenance=make_provenance(),
    )


def make_simulation_inputs(
    num_paths: int = 2,
    horizon_months: int = 3,
) -> SimulationInputs:
    return SimulationInputs(
        start_date=date(2025, 1, 1),
        horizon_months=horizon_months,
        num_paths=num_paths,
        base_currency=Currency.USD,
        inflation_annual_rate=0.02,
        seed=17,
    )


def make_scenario_paths() -> ScenarioPaths:
    return ScenarioPaths(
        dates=(
            date(2025, 1, 1),
            date(2025, 2, 1),
            date(2025, 3, 1),
            date(2025, 4, 1),
        ),
        asset_ids=("equity", "bond"),
        asset_returns=np.array(
            [
                [[0.02, 0.003], [-0.01, 0.002], [0.015, 0.004]],
                [[0.01, 0.002], [0.005, 0.003], [-0.02, 0.001]],
            ]
        ),
        macro_paths={"inflation": np.full((2, 3), 0.02)},
        provenance=make_provenance(),
    )


def make_household_projection() -> HouseholdProjection:
    return HouseholdProjection(
        inputs=make_simulation_inputs(),
        dates=(
            date(2025, 1, 1),
            date(2025, 2, 1),
            date(2025, 3, 1),
            date(2025, 4, 1),
        ),
        asset_values=np.array(
            [[100_000.0, 101_000.0, 102_000.0, 103_000.0],
             [100_000.0, 99_000.0, 101_000.0, 102_000.0]]
        ),
        liability_values=np.array(
            [[20_000.0, 19_500.0, 19_000.0, 18_500.0],
             [20_000.0, 19_500.0, 19_000.0, 18_500.0]]
        ),
        account_balances={
            "taxable": np.array(
                [[60_000.0, 61_000.0, 62_000.0, 63_000.0],
                 [60_000.0, 59_000.0, 61_000.0, 62_000.0]]
            ),
            "ira": np.array(
                [[25_000.0, 25_500.0, 26_000.0, 26_500.0],
                 [25_000.0, 24_500.0, 25_000.0, 25_500.0]]
            ),
        },
        account_tax_categories={
            "taxable": TaxCategory.TAXABLE,
            "ira": TaxCategory.TAX_DEFERRED_IRA,
        },
        income=np.full((2, 3), 5_000.0),
        expenses=np.full((2, 3), 2_500.0),
        debt_payments=np.full((2, 3), 500.0),
        provenance=make_provenance(),
    )
