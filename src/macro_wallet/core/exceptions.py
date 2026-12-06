"""
Core Domain Exception Hierarchy for macro-wallet.

Provides structured, domain-specific exception handling for portfolio balance validation,
stochastic engine bounds, persistence errors, math convergence failures, and state invalidations.
"""

from typing import Any, Dict, Optional


class MacroWalletError(Exception):
    """Base exception class for all errors raised within macro-wallet."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Serializes error message and context metadata to dictionary."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class DomainValidationError(MacroWalletError):
    """Raised when an entity violates core financial business constraints."""
    pass


class InvalidAssetBalanceError(DomainValidationError):
    """Raised when an asset balance is set to an illegal value or violates currency bounds."""

    def __init__(self, asset_name: str, balance: float, reason: str) -> None:
        message = f"Invalid balance '{balance}' for asset '{asset_name}': {reason}"
        super().__init__(
            message,
            details={"asset_name": asset_name, "balance": balance, "reason": reason},
        )


class InvalidVolatilityError(DomainValidationError):
    """Raised when asset volatility is negative or exceeds realistic limits."""

    def __init__(self, asset_name: str, volatility: float) -> None:
        message = f"Invalid annual volatility '{volatility}' for asset '{asset_name}'. Volatility must be non-negative."
        super().__init__(message, details={"asset_name": asset_name, "volatility": volatility})


class NegativeCashFlowError(DomainValidationError):
    """Raised when a scheduled transaction results in illegal negative net cash state."""

    def __init__(self, date_str: str, cash_flow: float, current_liquid: float) -> None:
        message = f"Cash flow on {date_str} of {cash_flow} exceeds available liquid capital of {current_liquid}."
        super().__init__(
            message,
            details={"date": date_str, "cash_flow": cash_flow, "current_liquid": current_liquid},
        )


class SimulationError(MacroWalletError):
    """Base exception for computational failures in simulation engines."""
    pass


class ConvergenceError(SimulationError):
    """Raised when Monte Carlo variance reduction or stochastic iterations fail to converge."""

    def __init__(self, iterations: int, variance: float, target_variance: float) -> None:
        message = (
            f"Simulation failed to converge after {iterations} iterations. "
            f"Final variance: {variance:.6f} (Target: {target_variance:.6f})"
        )
        super().__init__(
            message,
            details={
                "iterations": iterations,
                "variance": variance,
                "target_variance": target_variance,
            },
        )


class CovarianceMatrixError(SimulationError):
    """Raised when portfolio covariance matrix is non-positive semidefinite."""

    def __init__(self, reason: str) -> None:
        message = f"Invalid covariance matrix structure: {reason}"
        super().__init__(message, details={"reason": reason})


class InsufficientHistoricalDataError(SimulationError):
    """Raised when asset volatility estimation lacks required time-series data."""

    def __init__(self, asset_name: str, required_points: int, available_points: int) -> None:
        message = (
            f"Asset '{asset_name}' requires {required_points} historical points, "
            f"but only {available_points} were provided."
        )
        super().__init__(
            message,
            details={
                "asset_name": asset_name,
                "required_points": required_points,
                "available_points": available_points,
            },
        )


class StorageError(MacroWalletError):
    """Base exception for SQLite persistence operations."""
    pass


class EntityNotFoundError(StorageError):
    """Raised when a queried portfolio, asset, or snapshot record does not exist."""

    def __init__(self, entity_type: str, entity_id: Any) -> None:
        message = f"Entity '{entity_type}' with identifier '{entity_id}' was not found."
        super().__init__(message, details={"entity_type": entity_type, "entity_id": entity_id})


class DuplicateEntityError(StorageError):
    """Raised when attempting to insert a duplicate record violating unique constraints."""

    def __init__(self, entity_type: str, key_name: str, value: Any) -> None:
        message = f"Entity '{entity_type}' with {key_name}='{value}' already exists."
        super().__init__(
            message,
            details={"entity_type": entity_type, "key_name": key_name, "value": value},
        )


class DatabaseMigrationError(StorageError):
    """Raised when schema initialization or DDL migrations fail."""

    def __init__(self, version: int, reason: str) -> None:
        message = f"Database migration to version {version} failed: {reason}"
        super().__init__(message, details={"version": version, "reason": reason})