"""FastAPI endpoints for portfolio simulations and trace exports."""

import argparse
from datetime import date
from io import BytesIO
from typing import Dict, Literal, Sequence, Tuple
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from macro_wallet.cli import build_sample_portfolio
from macro_wallet.core.exceptions import DomainValidationError
from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import (
    AssetClass,
    Currency,
    Frequency,
    SimulationConfig,
    TaxCategory,
)
from macro_wallet.engine.deterministic import DeterministicEngine
from macro_wallet.engine.monte_carlo import MonteCarloEngine


class AssetRequest(BaseModel):
    """Asset parameters accepted by the HTTP API."""

    name: str = Field(min_length=1, max_length=200)
    asset_class: AssetClass
    balance: float = Field(allow_inf_nan=False)
    expected_annual_return: float = Field(ge=-1.0, le=10.0, allow_inf_nan=False)
    annual_volatility: float = Field(ge=0.0, le=5.0, allow_inf_nan=False)
    currency: Currency = Currency.USD
    tax_category: TaxCategory = TaxCategory.TAXABLE
    asset_id: str | None = None


class TransactionRequest(BaseModel):
    """Recurring cash flow parameters accepted by the HTTP API."""

    name: str = Field(min_length=1, max_length=200)
    amount: float = Field(allow_inf_nan=False)
    frequency: Frequency
    start_date: date
    end_date: date | None = None
    category: str = "general"
    tax_deductible: bool = False


class PortfolioRequest(BaseModel):
    """Optional custom portfolio description for a simulation request."""

    name: str = Field(default="API Portfolio", min_length=1, max_length=200)
    base_currency: Currency = Currency.USD
    assets: list[AssetRequest] = Field(min_length=1)
    transactions: list[TransactionRequest] = Field(default_factory=list)


class SimulationRequest(BaseModel):
    """Validated settings and portfolio shared by simulation endpoints."""

    starting_funds: float = Field(default=100_000.0, gt=0, allow_inf_nan=False)
    portfolio: PortfolioRequest | None = None
    months: int = Field(default=240, ge=1, le=1200)
    simulations: int = Field(default=1000, ge=1, le=100_000)
    inflation_rate: float = Field(default=0.02, ge=-0.20, le=1.0, allow_inf_nan=False)
    seed: int | None = 42
    start_date: date = Field(default_factory=date.today)


class MonteCarloResponse(BaseModel):
    """Summary metrics and percentile trajectories for a simulation run."""

    starting_funds: float
    start_date: date
    horizon_months: int
    simulations: int
    summary: Dict[str, float]
    percentiles: Dict[str, list[float]]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Macro-wallet API",
        description="Portfolio simulation endpoints with JSON, CSV, and Parquet exports.",
        version="0.1.0",
    )

    @app.exception_handler(DomainValidationError)
    def domain_validation_error_handler(_, exc: DomainValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": exc.message})

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.post("/simulations/monte-carlo", response_model=MonteCarloResponse)
    def monte_carlo(request: SimulationRequest) -> MonteCarloResponse:
        portfolio, result, metrics = _run_monte_carlo(request)
        return MonteCarloResponse(
            starting_funds=portfolio.total_value,
            start_date=request.start_date,
            horizon_months=request.months,
            simulations=request.simulations,
            summary={key: float(value) for key, value in metrics._asdict().items()},
            percentiles={
                key: values.tolist() for key, values in result["percentiles"].items()
            },
        )

    @app.post("/simulations/monte-carlo/export")
    def export_monte_carlo(
        request: SimulationRequest,
        output_format: Literal["json", "csv", "parquet"] = Query("json", alias="format"),
    ) -> Response:
        _, result, _ = _run_monte_carlo(request)
        dates = _projection_dates(request.start_date, request.months)
        rows: Dict[str, object] = {"month": list(range(request.months + 1))}
        rows["date"] = [value.isoformat() for value in dates]
        rows.update(
            {key: values.tolist() for key, values in result["percentiles"].items()}
        )
        return _serialize_dataframe(pd.DataFrame(rows), output_format, "monte-carlo")

    @app.post("/simulations/deterministic/export")
    def export_deterministic(
        request: SimulationRequest,
        output_format: Literal["json", "csv", "parquet"] = Query("json", alias="format"),
    ) -> Response:
        portfolio = _build_portfolio(request)
        snapshots = DeterministicEngine(portfolio).run_projection(
            start_date=request.start_date,
            months=request.months,
        )
        rows = [
            {
                "step": snapshot.step_index,
                "date": snapshot.current_date.isoformat(),
                "starting_balance": snapshot.starting_balance,
                "inflow": snapshot.total_inflow,
                "outflow": snapshot.total_outflow,
                "net_cash_flow": snapshot.net_cash_flow,
                "investment_growth": snapshot.investment_growth,
                "ending_balance": snapshot.ending_balance,
                "asset_balances": snapshot.asset_balances,
            }
            for snapshot in snapshots
        ]
        return _serialize_dataframe(pd.DataFrame(rows), output_format, "deterministic")

    return app


def _build_portfolio(request: SimulationRequest) -> Portfolio:
    if request.portfolio is None:
        return build_sample_portfolio(request.starting_funds)

    portfolio_request = request.portfolio
    assets = [
        Asset(
            asset_id=asset.asset_id or str(uuid.uuid4()),
            name=asset.name,
            asset_class=asset.asset_class,
            balance=asset.balance,
            expected_annual_return=asset.expected_annual_return,
            annual_volatility=asset.annual_volatility,
            currency=asset.currency,
            tax_category=asset.tax_category,
        )
        for asset in portfolio_request.assets
    ]
    transactions = [
        Transaction(
            name=transaction.name,
            amount=transaction.amount,
            frequency=transaction.frequency,
            start_date=transaction.start_date,
            end_date=transaction.end_date,
            category=transaction.category,
            tax_deductible=transaction.tax_deductible,
        )
        for transaction in portfolio_request.transactions
    ]
    return Portfolio(
        name=portfolio_request.name,
        base_currency=portfolio_request.base_currency,
        assets=assets,
        transactions=transactions,
    )


def _run_monte_carlo(request: SimulationRequest):
    portfolio = _build_portfolio(request)
    config = SimulationConfig(
        start_date=request.start_date,
        horizon_months=request.months,
        num_paths=request.simulations,
        base_currency=portfolio.base_currency,
        inflation_annual_rate=request.inflation_rate,
        seed=request.seed,
    )
    engine = MonteCarloEngine(portfolio, config)
    result = engine.run_simulation()
    metrics = engine.compute_summary_metrics(result)
    return portfolio, result, metrics


def _projection_dates(start_date: date, months: int) -> Tuple[date, ...]:
    from dateutil.relativedelta import relativedelta

    return tuple(start_date + relativedelta(months=step) for step in range(months + 1))


def _serialize_dataframe(
    frame: pd.DataFrame,
    output_format: Literal["json", "csv", "parquet"],
    filename: str,
) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{filename}.{output_format}"'}
    if output_format == "json":
        return Response(
            content=frame.to_json(orient="records", date_format="iso"),
            media_type="application/json",
            headers=headers,
        )
    if output_format == "csv":
        return Response(
            content=frame.to_csv(index=False),
            media_type="text/csv",
            headers=headers,
        )

    buffer = BytesIO()
    try:
        frame.to_parquet(buffer, index=False)
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="Parquet export requires the API extra: install macro-wallet[api].",
        ) from exc
    return Response(
        content=buffer.getvalue(),
        media_type="application/vnd.apache.parquet",
        headers=headers,
    )


app = create_app()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Macro-wallet API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0
