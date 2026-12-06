"""Frozen data contracts shared by parallel simulation feature workstreams.

All time series represented here are synthetic or generated from hypothetical
assumptions. Array fields are copied on construction and made read-only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import math
from numbers import Real
from types import MappingProxyType
from typing import TypeAlias

import numpy as np

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.types import (
    Currency,
    SimulationConfig,
    SimulationMetrics,
    TaxCategory,
)


AssumptionValue: TypeAlias = str | int | float | bool | None
Assumptions: TypeAlias = Mapping[str, AssumptionValue]

_PERCENTILES = (10, 25, 50, 75, 90)
CONTRACT_VERSION = 1


@dataclass(frozen=True)
class SyntheticDataProvenance:
    """Reproducibility metadata for a generated dataset or simulation result."""

    generator_name: str
    generator_version: str
    seed: int | None
    assumptions: Assumptions

    def __post_init__(self) -> None:
        _validate_non_empty(self.generator_name, "Generator name")
        _validate_non_empty(self.generator_version, "Generator version")
        _validate_seed(self.seed)
        object.__setattr__(
            self,
            "assumptions",
            _normalize_assumptions(self.assumptions),
        )

    @property
    def data_kind(self) -> str:
        """Return the fixed provenance label; real-data sources are unsupported."""
        return "synthetic"


@dataclass(frozen=True)
class SyntheticDataset:
    """Generated asset returns and macro series aligned to periodic observation dates.

    Each asset return and macro observation corresponds to the period ending on
    the matching date. Assumptions are stored in the provenance object.
    """

    dates: tuple[date, ...]
    asset_returns: Mapping[str, Sequence[float]]
    macro_series: Mapping[str, Sequence[float]]
    provenance: SyntheticDataProvenance
    periods_per_year: int = 12

    def __post_init__(self) -> None:
        dates = _normalize_dates(self.dates, "Dataset dates", minimum=1)
        if (
            not isinstance(self.periods_per_year, int)
            or isinstance(self.periods_per_year, bool)
            or self.periods_per_year <= 0
        ):
            raise DomainValidationError("Periods per year must be a positive integer.")
        if not isinstance(self.provenance, SyntheticDataProvenance):
            raise DomainValidationError(
                "Dataset provenance must be SyntheticDataProvenance."
            )

        asset_returns = _normalize_series_mapping(
            self.asset_returns,
            label="Asset returns",
            expected_length=len(dates),
            allow_empty=False,
            lower_bound=-1.0,
        )
        macro_series = _normalize_series_mapping(
            self.macro_series,
            label="Macro series",
            expected_length=len(dates),
            allow_empty=True,
        )
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "asset_returns", asset_returns)
        object.__setattr__(self, "macro_series", macro_series)


@dataclass(frozen=True)
class SimulationInputs:
    """Canonical settings shared by deterministic and stochastic simulations.

    Paths use monthly steps. A deterministic run uses ``num_paths=1``.
    ``seed=None`` is permitted for a deterministic run; stochastic callers
    should provide a seed to make generated outcomes reproducible.
    """

    start_date: date
    horizon_months: int
    num_paths: int
    base_currency: Currency = Currency.USD
    inflation_annual_rate: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        _normalize_dates((self.start_date,), "Simulation start date", minimum=1)
        if (
            not isinstance(self.horizon_months, int)
            or isinstance(self.horizon_months, bool)
            or not 1 <= self.horizon_months <= 1200
        ):
            raise DomainValidationError(
                "Simulation horizon must be an integer between 1 and 1200 months."
            )
        if (
            not isinstance(self.num_paths, int)
            or isinstance(self.num_paths, bool)
            or not 1 <= self.num_paths <= 100_000
        ):
            raise DomainValidationError(
                "Simulation path count must be an integer between 1 and 100000."
            )
        if not isinstance(self.base_currency, Currency):
            raise DomainValidationError("Base currency must be a Currency value.")
        if (
            not isinstance(self.inflation_annual_rate, Real)
            or isinstance(self.inflation_annual_rate, bool)
            or not math.isfinite(self.inflation_annual_rate)
            or not -0.20 <= self.inflation_annual_rate <= 1.0
        ):
            raise DomainValidationError(
                "Annual inflation must be finite and between -20% and 100%."
            )
        _validate_seed(self.seed)

    def to_legacy_config(self) -> SimulationConfig:
        """Adapt to the existing engine config without changing current APIs."""
        return SimulationConfig(
            start_date=self.start_date,
            horizon_months=self.horizon_months,
            num_paths=self.num_paths,
            base_currency=self.base_currency,
            inflation_annual_rate=self.inflation_annual_rate,
            seed=self.seed,
        )


@dataclass(frozen=True)
class ScenarioPaths:
    """Generated, aligned return and macro paths shared across simulation engines.

    ``asset_returns`` has shape ``(num_paths, horizon_months, num_assets)``.
    Each macro array has shape ``(num_paths, horizon_months)``. Dates include
    the initial point, so their length is ``horizon_months + 1``.
    """

    dates: tuple[date, ...]
    asset_ids: tuple[str, ...]
    asset_returns: np.ndarray
    macro_paths: Mapping[str, np.ndarray]
    provenance: SyntheticDataProvenance

    def __post_init__(self) -> None:
        dates = _normalize_dates(self.dates, "Scenario dates", minimum=2)
        asset_ids = tuple(self.asset_ids)
        if not asset_ids or any(
            not isinstance(asset_id, str) or not asset_id.strip()
            for asset_id in asset_ids
        ):
            raise DomainValidationError("Scenario paths require non-empty asset IDs.")
        if len(set(asset_ids)) != len(asset_ids):
            raise DomainValidationError("Scenario asset IDs must be unique.")
        if not isinstance(self.provenance, SyntheticDataProvenance):
            raise DomainValidationError(
                "Scenario provenance must be SyntheticDataProvenance."
            )

        asset_returns = _readonly_array(
            self.asset_returns,
            label="Scenario asset returns",
            dimensions=3,
        )
        num_paths, horizon_months, num_assets = asset_returns.shape
        if num_paths < 1 or horizon_months < 1 or num_assets != len(asset_ids):
            raise DomainValidationError(
                "Scenario asset-return shape must be "
                "(positive paths, positive periods, number of asset IDs)."
            )
        if len(dates) != horizon_months + 1:
            raise DomainValidationError(
                "Scenario dates must contain one initial date plus one date per period."
            )
        if np.any(asset_returns <= -1.0):
            raise DomainValidationError(
                "Scenario simple asset returns must be greater than -100%."
            )

        macro_paths = _normalize_path_mapping(
            self.macro_paths,
            label="Scenario macro paths",
            expected_shape=(num_paths, horizon_months),
        )
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "asset_ids", asset_ids)
        object.__setattr__(self, "asset_returns", asset_returns)
        object.__setattr__(self, "macro_paths", macro_paths)

    @property
    def num_paths(self) -> int:
        return int(self.asset_returns.shape[0])

    @property
    def horizon_months(self) -> int:
        return int(self.asset_returns.shape[1])


@dataclass(frozen=True)
class SimulationResult:
    """Standard path output with consistent percentile and summary conventions.

    ``path_values`` has shape ``(num_paths, horizon_months + 1)``. Column zero
    is the initial value; the final column is the value at the end of the
    horizon. Percentile arrays summarize paths at each time step.
    """

    inputs: SimulationInputs
    path_values: np.ndarray
    provenance: SyntheticDataProvenance
    percentiles: Mapping[str, np.ndarray] = field(init=False)
    metrics: SimulationMetrics = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, SimulationInputs):
            raise DomainValidationError("Simulation result inputs must be SimulationInputs.")
        if not isinstance(self.provenance, SyntheticDataProvenance):
            raise DomainValidationError(
                "Simulation result provenance must be SyntheticDataProvenance."
            )
        path_values = _readonly_array(
            self.path_values,
            label="Simulation path values",
            dimensions=2,
            expected_shape=(
                self.inputs.num_paths,
                self.inputs.horizon_months + 1,
            ),
        )
        percentiles = {
            f"p{percentile}": _readonly_array(
                np.percentile(path_values, percentile, axis=0),
                label=f"P{percentile} trajectory",
                dimensions=1,
                expected_shape=(self.inputs.horizon_months + 1,),
            )
            for percentile in _PERCENTILES
        }
        final_values = path_values[:, -1]
        median_path = percentiles["p50"]
        running_max = np.maximum.accumulate(median_path)
        drawdowns = (running_max - median_path) / np.maximum(running_max, 1e-6)
        metrics = SimulationMetrics(
            mean_final_value=float(np.mean(final_values)),
            median_final_value=float(np.median(final_values)),
            std_dev_final_value=float(np.std(final_values)),
            percentile_10=float(np.percentile(final_values, 10)),
            percentile_25=float(np.percentile(final_values, 25)),
            percentile_75=float(np.percentile(final_values, 75)),
            percentile_90=float(np.percentile(final_values, 90)),
            max_drawdown_p50=float(np.max(drawdowns)),
            probability_of_depletion=float(np.mean(final_values <= 0.0)),
        )
        object.__setattr__(self, "path_values", path_values)
        object.__setattr__(self, "percentiles", MappingProxyType(percentiles))
        object.__setattr__(self, "metrics", metrics)


@dataclass(frozen=True)
class HouseholdProjection:
    """Generated household balance-sheet and cash-flow paths for retirement planning.

    Balance arrays have shape ``(num_paths, horizon_months + 1)``. Cash-flow
    arrays have shape ``(num_paths, horizon_months)``. Debt payments include
    principal and interest; expenses exclude debt payments. Account balances
    are a subset of ``asset_values``. Income excludes portfolio returns, which
    are represented by account and asset value changes.
    """

    inputs: SimulationInputs
    dates: tuple[date, ...]
    asset_values: np.ndarray
    liability_values: np.ndarray
    account_balances: Mapping[str, np.ndarray]
    account_tax_categories: Mapping[str, TaxCategory]
    income: np.ndarray
    expenses: np.ndarray
    debt_payments: np.ndarray
    provenance: SyntheticDataProvenance

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, SimulationInputs):
            raise DomainValidationError(
                "Household projection inputs must be SimulationInputs."
            )
        if not isinstance(self.provenance, SyntheticDataProvenance):
            raise DomainValidationError(
                "Household projection provenance must be SyntheticDataProvenance."
            )
        dates = _normalize_dates(
            self.dates,
            "Household projection dates",
            minimum=self.inputs.horizon_months + 1,
        )
        if len(dates) != self.inputs.horizon_months + 1:
            raise DomainValidationError(
                "Household projection dates must match the configured horizon."
            )
        if dates[0] != self.inputs.start_date:
            raise DomainValidationError(
                "Household projection must begin on the configured start date."
            )

        balance_shape = (self.inputs.num_paths, self.inputs.horizon_months + 1)
        flow_shape = (self.inputs.num_paths, self.inputs.horizon_months)
        assets = _readonly_array(
            self.asset_values,
            label="Household asset values",
            dimensions=2,
            expected_shape=balance_shape,
            nonnegative=True,
        )
        liabilities = _readonly_array(
            self.liability_values,
            label="Household liability values",
            dimensions=2,
            expected_shape=balance_shape,
            nonnegative=True,
        )
        account_balances = _normalize_path_mapping(
            self.account_balances,
            label="Household account balances",
            expected_shape=balance_shape,
            nonnegative=True,
        )
        if account_balances:
            account_total = np.sum(
                np.stack(tuple(account_balances.values()), axis=0),
                axis=0,
            )
            if np.any(account_total > assets + 1e-8):
                raise DomainValidationError(
                    "Household account balances cannot exceed total asset values."
                )
        account_tax_categories = _normalize_account_categories(
            self.account_tax_categories,
            expected_account_ids=set(account_balances),
        )
        income = _readonly_array(
            self.income,
            label="Household income",
            dimensions=2,
            expected_shape=flow_shape,
            nonnegative=True,
        )
        expenses = _readonly_array(
            self.expenses,
            label="Household expenses",
            dimensions=2,
            expected_shape=flow_shape,
            nonnegative=True,
        )
        debt_payments = _readonly_array(
            self.debt_payments,
            label="Household debt payments",
            dimensions=2,
            expected_shape=flow_shape,
            nonnegative=True,
        )
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "asset_values", assets)
        object.__setattr__(self, "liability_values", liabilities)
        object.__setattr__(self, "account_balances", account_balances)
        object.__setattr__(self, "account_tax_categories", account_tax_categories)
        object.__setattr__(self, "income", income)
        object.__setattr__(self, "expenses", expenses)
        object.__setattr__(self, "debt_payments", debt_payments)

    @property
    def net_worth(self) -> np.ndarray:
        """Return a read-only net-worth path for each scenario."""
        return _readonly_array(
            self.asset_values - self.liability_values,
            label="Household net worth",
            dimensions=2,
        )

    @property
    def net_cash_flow(self) -> np.ndarray:
        """Return a read-only net flow after expenses and debt payments."""
        return _readonly_array(
            self.income - self.expenses - self.debt_payments,
            label="Household net cash flow",
            dimensions=2,
        )


def _validate_non_empty(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"{label} cannot be empty.")


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
    ):
        raise DomainValidationError("Seed must be a nonnegative integer or None.")


def _normalize_assumptions(assumptions: Assumptions) -> Assumptions:
    if not isinstance(assumptions, Mapping):
        raise DomainValidationError("Assumptions must be a mapping of scalar values.")
    normalized: dict[str, AssumptionValue] = {}
    for key, value in assumptions.items():
        _validate_non_empty(key, "Assumption key")
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise DomainValidationError(
                f"Assumption {key!r} must be a scalar value."
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise DomainValidationError(
                f"Assumption {key!r} must be finite."
            )
        normalized[key] = value
    return MappingProxyType(normalized)


def _normalize_dates(
    dates: Sequence[date],
    label: str,
    minimum: int,
) -> tuple[date, ...]:
    try:
        normalized = tuple(dates)
    except TypeError as exc:
        raise DomainValidationError(f"{label} must be a sequence of dates.") from exc
    if len(normalized) < minimum:
        raise DomainValidationError(
            f"{label} must contain at least {minimum} date(s)."
        )
    if any(not isinstance(value, date) or isinstance(value, datetime) for value in normalized):
        raise DomainValidationError(f"{label} must contain date values without times.")
    if any(
        normalized[index] <= normalized[index - 1]
        for index in range(1, len(normalized))
    ):
        raise DomainValidationError(f"{label} must be strictly increasing.")
    return normalized


def _normalize_series_mapping(
    series: Mapping[str, Sequence[float]],
    label: str,
    expected_length: int,
    allow_empty: bool,
    lower_bound: float | None = None,
) -> Mapping[str, tuple[float, ...]]:
    if not isinstance(series, Mapping):
        raise DomainValidationError(f"{label} must be a mapping.")
    if not allow_empty and not series:
        raise DomainValidationError(f"{label} must contain at least one series.")

    normalized: dict[str, tuple[float, ...]] = {}
    for key, values in series.items():
        _validate_non_empty(key, f"{label} key")
        try:
            entries = tuple(values)
        except TypeError as exc:
            raise DomainValidationError(
                f"{label} for {key!r} must be a numeric sequence."
            ) from exc
        if len(entries) != expected_length:
            raise DomainValidationError(
                f"{label} for {key!r} has {len(entries)} values; "
                f"expected {expected_length}."
            )
        converted = []
        for value in entries:
            if not isinstance(value, Real) or isinstance(value, bool):
                raise DomainValidationError(
                    f"{label} for {key!r} must contain numeric values."
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise DomainValidationError(
                    f"{label} for {key!r} must contain finite values."
                )
            if lower_bound is not None and numeric_value <= lower_bound:
                raise DomainValidationError(
                    f"{label} for {key!r} must be greater than {lower_bound}."
                )
            converted.append(numeric_value)
        normalized[key] = tuple(converted)
    return MappingProxyType(normalized)


def _readonly_array(
    values: object,
    label: str,
    dimensions: int,
    expected_shape: tuple[int, ...] | None = None,
    nonnegative: bool = False,
) -> np.ndarray:
    try:
        raw = np.asarray(values)
        if np.issubdtype(raw.dtype, np.bool_):
            raise DomainValidationError(f"{label} cannot contain boolean values.")
        array = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise DomainValidationError(f"{label} must contain numeric values.") from exc
    if array.ndim != dimensions:
        raise DomainValidationError(
            f"{label} must have {dimensions} dimensions; received {array.ndim}."
        )
    if expected_shape is not None and array.shape != expected_shape:
        raise DomainValidationError(
            f"{label} has shape {array.shape}; expected {expected_shape}."
        )
    if not np.all(np.isfinite(array)):
        raise DomainValidationError(f"{label} must contain only finite values.")
    if nonnegative and np.any(array < 0.0):
        raise DomainValidationError(f"{label} must be nonnegative.")
    array.setflags(write=False)
    return array


def _normalize_path_mapping(
    paths: Mapping[str, np.ndarray],
    label: str,
    expected_shape: tuple[int, int],
    nonnegative: bool = False,
) -> Mapping[str, np.ndarray]:
    if not isinstance(paths, Mapping):
        raise DomainValidationError(f"{label} must be a mapping.")
    normalized: dict[str, np.ndarray] = {}
    for key, values in paths.items():
        _validate_non_empty(key, f"{label} key")
        normalized[key] = _readonly_array(
            values,
            label=f"{label} for {key!r}",
            dimensions=2,
            expected_shape=expected_shape,
            nonnegative=nonnegative,
        )
    return MappingProxyType(normalized)


def _normalize_account_categories(
    categories: Mapping[str, TaxCategory],
    expected_account_ids: set[str],
) -> Mapping[str, TaxCategory]:
    if not isinstance(categories, Mapping):
        raise DomainValidationError("Household account tax categories must be a mapping.")
    if set(categories) != expected_account_ids:
        raise DomainValidationError(
            "Household account balances and tax categories must have identical IDs."
        )
    for account_id, tax_category in categories.items():
        _validate_non_empty(account_id, "Household account ID")
        if not isinstance(tax_category, TaxCategory):
            raise DomainValidationError(
                f"Tax category for account {account_id!r} must be a TaxCategory value."
            )
    return MappingProxyType(dict(categories))
