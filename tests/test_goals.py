import pytest

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.engine.goals import FinancialGoal, GoalFundingPlanner


def test_zero_return_goal_calculates_equal_monthly_contribution():
    plan = GoalFundingPlanner().plan(
        FinancialGoal(
            name="Emergency fund",
            target_amount=12_000.0,
            months_to_goal=12,
            current_savings=2_000.0,
        )
    )

    assert plan.required_monthly_contribution == pytest.approx(833.333333)
    assert plan.projected_value == pytest.approx(12_000.0)
    assert plan.funded
    assert len(plan.monthly_balances) == 12


def test_goal_target_can_be_inflation_adjusted_or_nominal():
    planner = GoalFundingPlanner()
    goal = FinancialGoal(
        name="Education",
        target_amount=10_000.0,
        months_to_goal=24,
        inflation_annual_rate=0.03,
        target_is_today_dollars=True,
    )

    adjusted = planner.plan(goal)
    nominal = planner.plan(
        FinancialGoal(
            name="Education",
            target_amount=10_000.0,
            months_to_goal=24,
            inflation_annual_rate=0.03,
            target_is_today_dollars=False,
        )
    )

    assert adjusted.target_at_deadline > 10_000.0
    assert nominal.target_at_deadline == 10_000.0
    assert adjusted.required_monthly_contribution > nominal.required_monthly_contribution


def test_current_savings_can_fully_fund_a_goal():
    plan = GoalFundingPlanner().plan(
        FinancialGoal(
            name="Trip",
            target_amount=5_000.0,
            months_to_goal=12,
            current_savings=6_000.0,
        )
    )

    assert plan.required_monthly_contribution == 0.0
    assert plan.planned_monthly_contribution == 0.0
    assert plan.funded


def test_monthly_budget_reports_goal_shortfall():
    plan = GoalFundingPlanner().plan(
        FinancialGoal(
            name="House deposit",
            target_amount=100_000.0,
            months_to_goal=60,
            expected_annual_return=0.04,
        ),
        monthly_budget=500.0,
    )

    assert plan.planned_monthly_contribution == 500.0
    assert plan.shortfall > 0.0
    assert not plan.funded


def test_multi_goal_budget_is_allocated_by_priority():
    planner = GoalFundingPlanner()
    plan = planner.plan_many(
        [
            FinancialGoal(
                name="Retirement",
                target_amount=1_000_000.0,
                months_to_goal=240,
                priority=3,
            ),
            FinancialGoal(
                name="Emergency reserve",
                target_amount=10_000.0,
                months_to_goal=10,
                priority=1,
            ),
            FinancialGoal(
                name="Vacation",
                target_amount=5_000.0,
                months_to_goal=12,
                priority=5,
            ),
        ],
        monthly_budget=2_000.0,
    )

    assert [item.goal_name for item in plan.plans] == [
        "Emergency reserve",
        "Retirement",
        "Vacation",
    ]
    assert plan.plans[0].planned_monthly_contribution == 1_000.0
    assert sum(item.planned_monthly_contribution for item in plan.plans) <= 2_000.0
    assert plan.unallocated_monthly_budget >= 0.0


def test_multi_goal_budget_rejects_empty_or_duplicate_goal_sets():
    planner = GoalFundingPlanner()

    with pytest.raises(DomainValidationError, match="At least one"):
        planner.plan_many([], 100.0)
    goal = FinancialGoal("Duplicate", 100.0, 10)
    with pytest.raises(DomainValidationError, match="unique"):
        planner.plan_many([goal, goal], 100.0)


@pytest.mark.parametrize(
    "values",
    [
        {"name": "", "target_amount": 100.0, "months_to_goal": 2},
        {"name": "Bad", "target_amount": 0.0, "months_to_goal": 2},
        {"name": "Bad", "target_amount": 100.0, "months_to_goal": 0},
        {"name": "Bad", "target_amount": 100.0, "months_to_goal": 2, "expected_annual_return": -1.0},
        {"name": "Bad", "target_amount": 100.0, "months_to_goal": 2, "priority": 6},
    ],
)
def test_invalid_goal_assumptions_are_rejected(values):
    with pytest.raises(DomainValidationError):
        FinancialGoal(**values)
