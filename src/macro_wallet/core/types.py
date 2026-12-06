"""
Type definitions, enumerations, structured types, and value objects for macro-wallet.

This module houses foundational types, currency conversions, asset classifications,
and simulation state data containers used across the engine and storage layers.
"""

from enum import Enum, auto
from typing import Dict, List, NamedTuple, Optional, Union
from datetime import date, datetime


class AccountType(str, Enum):
    """Classification of financial accounts based on liquidity and regulatory behavior."""
    CHECKING = "checking"
    SAVINGS = "savings"
    INVESTMENT = "investment"
    TAX_DEFERRED = "tax_deferred"
    TAX_EXEMPT = "tax_exempt"
    DEBT = "debt"
    REAL_ESTATE = "real_estate"
    COMMODITY = "commodity"
    ESCROW = "escrow"


class AssetClass(str, Enum):
    """Asset class categories for portfolio allocation and risk/return covariance modeling."""
    CASH = "cash"
    DOMESTIC_EQUITY = "domestic_equity"
    GLOBAL_EQUITY = "global_equity"
    EMERGING_MARKETS = "emerging_markets"
    FIXED_INCOME_GOVT = "fixed_income_govt"
    FIXED_INCOME_CORP = "fixed_income_corp"
    REAL_ESTATE = "real_estate"
    COMMODITIES = "commodities"
    CRYPTOASSETS = "cryptoassets"
    DEBT = "debt"


class Frequency(str, Enum):
    """Recurrence schedules for recurring cash flows, dividends, and scheduled rebalancing."""
    ONCE = "once"
    DAILY = "daily"
    WEEKLY = "weekly"
    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    SEMI_ANNUALLY = "semi_annually"
    ANNUALLY = "annually"


class Currency(str, Enum):
    """Supported ISO 4217 currency codes with formatting defaults."""
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    BRL = "BRL"
    CAD = "CAD"
    AUD = "AUD"
    JPY = "JPY"
    CHF = "CHF"


class TaxCategory(str, Enum):
    """Tax treatment categories for assets and transaction flows."""
    TAXABLE = "taxable"
    TAX_DEFERRED_529 = "tax_deferred_529"
    TAX_DEFERRED_401K = "tax_deferred_401k"
    TAX_DEFERRED_IRA = "tax_deferred_ira"
    ROTH_IRA = "roth_ira"
    TAX_EXEMPT_MUNI = "tax_exempt_muni"


class SimulationEngineMode(str, Enum):
    """Execution modes for simulation runs."""
    DETERMINISTIC_COMPOUND = "deterministic_compound"
    DETERMINISTIC_SIMPLE = "deterministic_simple"
    STOCHASTIC_GBM = "stochastic_gbm"
    STOCHASTIC_JUMP_DIFFUSION = "stochastic_jump_diffusion"
    HISTORICAL_BOOTSTRAP = "historical_bootstrap"


class CurrencyPair(NamedTuple):
    """Represents a FX trading or conversion pair."""
    base: Currency
    quote: Currency


class ExchangeRate(NamedTuple):
    """Represents a exchange rate snapshot with timestamp."""
    pair: CurrencyPair
    rate: float
    timestamp: datetime


class SimulationConfig(NamedTuple):
    """Global parameters governing a simulation execution run."""
    start_date: date
    horizon_months: int
    num_paths: int
    base_currency: Currency
    inflation_annual_rate: float
    seed: Optional[int] = None
    confidence_interval_lower: float = 0.10
    confidence_interval_upper: float = 0.90


class SimulationMetrics(NamedTuple):
    """Statistical summary metrics derived from Monte Carlo trajectories."""
    mean_final_value: float
    median_final_value: float
    std_dev_final_value: float
    percentile_10: float
    percentile_25: float
    percentile_75: float
    percentile_90: float
    max_drawdown_p50: float
    probability_of_depletion: float