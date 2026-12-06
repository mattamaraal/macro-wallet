"""Side-by-side deterministic scenario projections and break-even analysis."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.models import Portfolio
from macro_wallet.engine.deterministic import DeterministicEngine, MonthlySnapshot


@dataclass(frozen=True)
class ScenarioDefinition:
    """Inputs for one deterministic financial scenario."""

    name: str
    portfolio: Portfolio
    start_date: date
    horizon_months: int
    allow_negative_cash: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise DomainValidationError("Scenario name cannot be empty.")
        if self.horizon_months <= 0:
            raise DomainValidationError("Scenario horizon must be greater than zero.")


@dataclass(frozen=True)
class ScenarioTrace:
    """Projection snapshots for a single scenario."""

    name: str
    start_date: date
    snapshots: Tuple[MonthlySnapshot, ...]

    @property
    def final_balance(self) -> float:
        return self.snapshots[-1].ending_balance

    @property
    def balances(self) -> Tuple[float, ...]:
        return tuple(snapshot.ending_balance for snapshot in self.snapshots)


@dataclass(frozen=True)
class ScenarioDelta:
    """Month-aligned difference between one alternative and a baseline."""

    scenario_name: str
    dates: Tuple[date, ...]
    baseline_balances: Tuple[float, ...]
    scenario_balances: Tuple[float, ...]
    balance_deltas: Tuple[float, ...]
    percentage_deltas: Tuple[float, ...]
    break_even_step: Optional[int]
    break_even_date: Optional[date]

    @property
    def final_balance_delta(self) -> float:
        return self.balance_deltas[-1]

    @property
    def final_percentage_delta(self) -> float:
        return self.percentage_deltas[-1]


@dataclass(frozen=True)
class ScenarioComparison:
    """Baseline projection and its computed alternatives."""

    baseline: ScenarioTrace
    alternatives: Tuple[ScenarioDelta, ...]

    def alternative(self, name: str) -> ScenarioDelta:
        """Return one alternative by name or raise a clear lookup error."""
        for result in self.alternatives:
            if result.scenario_name == name:
                return result
        raise KeyError(f"No alternative scenario named {name!r}.")

    def final_balance_ranking(self) -> Tuple[Tuple[str, float], ...]:
        """Return scenario names and final balances in descending order."""
        balances = [(self.baseline.name, self.baseline.final_balance)]
        balances.extend(
            (result.scenario_name, result.scenario_balances[-1])
            for result in self.alternatives
        )
        return tuple(sorted(balances, key=lambda item: item[1], reverse=True))


class ScenarioComparisonEngine:
    """Runs and compares deterministic projections without mutating input portfolios."""

    def compare(
        self,
        baseline: ScenarioDefinition,
        alternatives: Sequence[ScenarioDefinition],
    ) -> ScenarioComparison:
        """Project all scenarios and calculate balance deltas and break-even dates."""
        if not alternatives:
            raise DomainValidationError(
                "At least one alternative scenario is required for comparison."
            )

        definitions = (baseline, *alternatives)
        names = [definition.name for definition in definitions]
        if len(set(names)) != len(names):
            raise DomainValidationError("Scenario names must be unique.")

        for definition in alternatives:
            if definition.start_date != baseline.start_date:
                raise DomainValidationError(
                    "All scenarios must use the same start date."
                )
            if definition.horizon_months != baseline.horizon_months:
                raise DomainValidationError(
                    "All scenarios must use the same projection horizon."
                )

        baseline_trace = self._run(baseline)
        alternative_traces = [
            self._run(definition) for definition in alternatives
        ]
        deltas = tuple(
            self._calculate_delta(baseline_trace, trace)
            for trace in alternative_traces
        )
        return ScenarioComparison(baseline_trace, deltas)

    @staticmethod
    def _run(definition: ScenarioDefinition) -> ScenarioTrace:
        portfolio = deepcopy(definition.portfolio)
        snapshots = DeterministicEngine(
            portfolio,
            allow_negative_cash=definition.allow_negative_cash,
        ).run_projection(
            start_date=definition.start_date,
            months=definition.horizon_months,
        )
        return ScenarioTrace(
            name=definition.name,
            start_date=definition.start_date,
            snapshots=tuple(snapshots),
        )

    @staticmethod
    def _calculate_delta(
        baseline: ScenarioTrace,
        alternative: ScenarioTrace,
    ) -> ScenarioDelta:
        if len(baseline.snapshots) != len(alternative.snapshots):
            raise DomainValidationError(
                "Scenario traces must have equal lengths for comparison."
            )

        dates: List[date] = []
        baseline_balances: List[float] = []
        alternative_balances: List[float] = []
        balance_deltas: List[float] = []
        percentage_deltas: List[float] = []
        break_even_step: Optional[int] = None

        for baseline_snapshot, alternative_snapshot in zip(
            baseline.snapshots, alternative.snapshots
        ):
            baseline_balance = baseline_snapshot.ending_balance
            alternative_balance = alternative_snapshot.ending_balance
            delta = alternative_balance - baseline_balance

            dates.append(baseline_snapshot.current_date)
            baseline_balances.append(baseline_balance)
            alternative_balances.append(alternative_balance)
            balance_deltas.append(delta)
            percentage_deltas.append(
                delta / abs(baseline_balance) if baseline_balance != 0.0 else 0.0
            )

            if break_even_step is None and alternative_balance >= baseline_balance:
                break_even_step = baseline_snapshot.step_index

        break_even_date = (
            dates[break_even_step] if break_even_step is not None else None
        )
        return ScenarioDelta(
            scenario_name=alternative.name,
            dates=tuple(dates),
            baseline_balances=tuple(baseline_balances),
            scenario_balances=tuple(alternative_balances),
            balance_deltas=tuple(balance_deltas),
            percentage_deltas=tuple(percentage_deltas),
            break_even_step=break_even_step,
            break_even_date=break_even_date,
        )
