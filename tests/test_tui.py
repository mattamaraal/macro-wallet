from io import StringIO

import pytest

from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.reporting.tui import render_dashboard


def test_dashboard_renders_results_allocation_and_percentile_chart():
    output = StringIO()

    render_dashboard(
        starting_funds=50_000.0,
        months=12,
        simulations=20,
        seed=7,
        output=output,
    )

    rendered = output.getvalue()
    assert "Macro-wallet Portfolio Dashboard" in rendered
    assert "Projected Portfolio Results" in rendered
    assert "Starting Asset Allocation" in rendered
    assert "Percentile Trajectories" in rendered
    assert "Median ending balance" in rendered
    assert "Global Equity" in rendered


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"starting_funds": 0.0}, "Starting funds"),
        ({"months": 0}, "Months"),
        ({"months": 1201}, "Months"),
        ({"simulations": 0}, "Simulations"),
    ],
)
def test_dashboard_rejects_invalid_simulation_configuration(kwargs, message):
    with pytest.raises(DomainValidationError, match=message):
        render_dashboard(**kwargs)
