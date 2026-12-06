from io import BytesIO

import pandas as pd
from fastapi.testclient import TestClient

from macro_wallet.api import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_monte_carlo_endpoint_returns_summary_and_percentile_paths():
    response = client.post(
        "/simulations/monte-carlo",
        json={
            "starting_funds": 25_000,
            "months": 6,
            "simulations": 20,
            "start_date": "2026-01-01",
            "seed": 12,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["start_date"] == "2026-01-01"
    assert payload["summary"]["median_final_value"] > 0
    assert len(payload["percentiles"]["p50"]) == 7


def test_monte_carlo_endpoint_validates_invalid_parameters():
    response = client.post(
        "/simulations/monte-carlo",
        json={"starting_funds": -1, "months": 6, "simulations": 20},
    )

    assert response.status_code == 422


def test_monte_carlo_endpoint_accepts_custom_assets_and_cash_flows():
    response = client.post(
        "/simulations/monte-carlo",
        json={
            "months": 3,
            "simulations": 10,
            "seed": 3,
            "start_date": "2026-01-01",
            "portfolio": {
                "name": "Custom portfolio",
                "base_currency": "USD",
                "assets": [
                    {
                        "name": "Index fund",
                        "asset_class": "global_equity",
                        "balance": 40_000,
                        "expected_annual_return": 0.07,
                        "annual_volatility": 0.14,
                    },
                    {
                        "name": "Savings",
                        "asset_class": "cash",
                        "balance": 10_000,
                        "expected_annual_return": 0.02,
                        "annual_volatility": 0.0,
                    },
                ],
                "transactions": [
                    {
                        "name": "Monthly contribution",
                        "amount": 500,
                        "frequency": "monthly",
                        "start_date": "2026-01-01",
                    }
                ],
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["starting_funds"] == 50_000
    assert len(payload["percentiles"]["p50"]) == 4


def test_custom_portfolio_domain_errors_return_validation_response():
    response = client.post(
        "/simulations/monte-carlo",
        json={
            "months": 3,
            "simulations": 10,
            "portfolio": {
                "assets": [
                    {
                        "name": "Invalid negative equity",
                        "asset_class": "global_equity",
                        "balance": -100,
                        "expected_annual_return": 0.07,
                        "annual_volatility": 0.14,
                    }
                ]
            },
        },
    )

    assert response.status_code == 422
    assert "negative balance" in response.json()["detail"]


def test_monte_carlo_csv_export_has_month_and_percentile_columns():
    response = client.post(
        "/simulations/monte-carlo/export?format=csv",
        json={"months": 2, "simulations": 5, "seed": 2},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "month,date,p10,p25,p50,p75,p90" in response.text
    assert len(response.text.strip().splitlines()) == 4


def test_deterministic_json_export_includes_projection_date_and_balances():
    response = client.post(
        "/simulations/deterministic/export?format=json",
        json={
            "starting_funds": 30_000,
            "months": 2,
            "start_date": "2026-01-31",
        },
    )

    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 2
    assert rows[0]["date"] == "2026-01-31"
    assert "ending_balance" in rows[0]


def test_monte_carlo_parquet_export_is_readable():
    response = client.post(
        "/simulations/monte-carlo/export?format=parquet",
        json={"months": 2, "simulations": 5, "seed": 2},
    )

    assert response.status_code == 200
    frame = pd.read_parquet(BytesIO(response.content))
    assert list(frame.columns) == ["month", "date", "p10", "p25", "p50", "p75", "p90"]
    assert len(frame) == 3
