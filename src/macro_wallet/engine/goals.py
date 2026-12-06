"""Financial goal savings projections and prioritized monthly budget allocation."""

from dataclasses import dataclass
import math
from typing import Sequence, Tuple

from macro_wallet.core.exceptions import DomainValidationError


@dataclass(frozen=True)
class FinancialGoal:
    """A target balance, deadline, and savings assumptions for one financial goal."""

    name: str
    target_amount: float
    months_to_goal: int
    current_savings: float = 0.0
    expected_annual_return: float = 0.0
    inflation_annual_rate: float = 0.0
    priority: int = 3
    target_is_today_dollars: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise DomainValidationError("Financial goal name cannot be empty.")
        _validate_finite_nonnegative(self.target_amount, "Goal target")
        if self.target_amount == 0.0:
            raise DomainValidationError("Goal target must be greater than zero.")
        if (
            not isinstance(self.months_to_goal, int)
            or isinstance(self.months_to_goal, bool)
            or self.months_to_goal <= 0
        ):
            raise DomainValidationError("Goal deadline must be at least one month away.")
        _validate_finite_nonnegative(self.current_savings, "Current savings")
        _validate_annual_rate(
            self.expected_annual_return,
            "Expected annual return",
        )
        _validate_annual_rate(
            self.inflation_annual_rate,
            "Inflation rate",
        )
        if (
            not isinstance(self.priority, int)
            or isinstance(self.priority, bool)
            or self.priority < 1
            or self.priority > 5
        ):
            raise DomainValidationError("Goal priority must be between 1 and 5.")


@dataclass(frozen=True)
class GoalFundingPlan:
    """Required savings pace and projected value for a single goal."""

    goal_name: str
    months_to_goal: int
    target_at_deadline: float
    current_savings_future_value: float
    required_monthly_contribution: float
    planned_monthly_contribution: float
    projected_value: float
    shortfall: float
    funded: bool
    monthly_balances: Tuple[float, ...]


@dataclass(frozen=True)
class MultiGoalFundingPlan:
    """Priority-ordered plans constrained by one monthly savings budget."""

    plans: Tuple[GoalFundingPlan, ...]
    monthly_budget: float
    unallocated_monthly_budget: float


class GoalFundingPlanner:
    """Calculate target savings pace and allocate budgets across financial goals."""

    def plan(
        self,
        goal: FinancialGoal,
        monthly_budget: float | None = None,
    ) -> GoalFundingPlan:
        """Project one goal using end-of-month contributions and monthly compounding."""
        if monthly_budget is not None:
            _validate_finite_nonnegative(monthly_budget, "Monthly budget")

        months = goal.months_to_goal
        monthly_return = (1.0 + goal.expected_annual_return) ** (1.0 / 12.0) - 1.0
        monthly_inflation = (1.0 + goal.inflation_annual_rate) ** (1.0 / 12.0) - 1.0
        target = (
            goal.target_amount * (1.0 + monthly_inflation) ** months
            if goal.target_is_today_dollars
            else goal.target_amount
        )
        current_future_value = goal.current_savings * (1.0 + monthly_return) ** months
        remaining_target = max(0.0, target - current_future_value)

        if remaining_target == 0.0:
            required_contribution = 0.0
        elif abs(monthly_return) < 1e-12:
            required_contribution = remaining_target / months
        else:
            growth_factor = (1.0 + monthly_return) ** months
            required_contribution = (
                remaining_target
                * monthly_return
                / (growth_factor - 1.0)
            )

        planned_contribution = (
            required_contribution
            if monthly_budget is None
            else min(required_contribution, monthly_budget)
        )
        balances = []
        balance = goal.current_savings
        for _ in range(months):
            balance = balance * (1.0 + monthly_return) + planned_contribution
            balances.append(balance)

        projected_value = balances[-1]
        shortfall = max(0.0, target - projected_value)
        return GoalFundingPlan(
            goal_name=goal.name,
            months_to_goal=months,
            target_at_deadline=target,
            current_savings_future_value=current_future_value,
            required_monthly_contribution=required_contribution,
            planned_monthly_contribution=planned_contribution,
            projected_value=projected_value,
            shortfall=shortfall,
            funded=shortfall <= max(1e-8, target * 1e-10),
            monthly_balances=tuple(balances),
        )

    def plan_many(
        self,
        goals: Sequence[FinancialGoal],
        monthly_budget: float,
    ) -> MultiGoalFundingPlan:
        """Allocate a fixed monthly budget in ascending priority order."""
        _validate_finite_nonnegative(monthly_budget, "Monthly budget")
        if not goals:
            raise DomainValidationError("At least one financial goal is required.")
        names = [goal.name for goal in goals]
        if len(set(names)) != len(names):
            raise DomainValidationError("Financial goal names must be unique.")

        remaining_budget = monthly_budget
        plans = []
        for goal in sorted(enumerate(goals), key=lambda item: (item[1].priority, item[0])):
            item = goal[1]
            plan = self.plan(item, monthly_budget=remaining_budget)
            plans.append(plan)
            remaining_budget -= plan.planned_monthly_contribution

        return MultiGoalFundingPlan(
            plans=tuple(plans),
            monthly_budget=monthly_budget,
            unallocated_monthly_budget=max(0.0, remaining_budget),
        )


def _validate_finite_nonnegative(value: float, label: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise DomainValidationError(
            f"{label} must be a finite nonnegative number."
        )


def _validate_annual_rate(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= -1.0:
        raise DomainValidationError(
            f"{label} must be finite and greater than -100%."
        )
