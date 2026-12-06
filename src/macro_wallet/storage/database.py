"""
SQLite Persistence Connection Pool and Database Context Manager.

Provides thread-safe SQLite connection handling, foreign key enforcement,
and transaction context execution.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from macro_wallet.core.exceptions import StorageError
from macro_wallet.storage.schema import SchemaManager


class DatabaseManager:
    """Connection manager providing transaction safety and connection lifecycle hooks."""

    def __init__(self, db_path: str = "macro_wallet.db") -> None:
        self.db_path = Path(db_path)
        self._ensure_directory_exists()
        self._initialize_database()

    def _ensure_directory_exists(self) -> None:
        """Creates parent directory if db path references a non-existent directory."""
        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """
        Creates and returns a configured SQLite database connection.
        Enforces SQLite foreign keys and dictionary row factory.
        """
        try:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            return conn
        except sqlite3.Error as e:
            raise StorageError(f"Failed to connect to SQLite database at {self.db_path}: {e}")

    def _initialize_database(self) -> None:
        """Executes schema initialization upon database manager instantiation."""
        conn = self.get_connection()
        try:
            schema = SchemaManager(conn)
            schema.initialize_schema()
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager wrapping database operations in an atomic transaction.
        Automatically commits on exit or rolls back on exception.
        """
        conn = self.get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise StorageError(f"Transaction failed and was rolled back: {e}") from e
        finally:
            conn.close()

    def save_portfolio(self, portfolio_dict: dict) -> None:
        """Persists portfolio domain model dictionary to SQLite database."""
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO portfolios (portfolio_id, name, base_currency)
                VALUES (?, ?, ?)
                ON CONFLICT(portfolio_id) DO UPDATE SET
                    name=excluded.name,
                    base_currency=excluded.base_currency;
                """,
                (
                    portfolio_dict["portfolio_id"],
                    portfolio_dict["name"],
                    portfolio_dict["base_currency"],
                ),
            )

            # Insert or update assets
            for a in portfolio_dict.get("assets", []):
                conn.execute(
                    """
                    INSERT INTO assets (
                        asset_id, portfolio_id, name, asset_class, balance,
                        expected_annual_return, annual_volatility, currency, tax_category
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(asset_id) DO UPDATE SET
                        balance=excluded.balance,
                        expected_annual_return=excluded.expected_annual_return,
                        annual_volatility=excluded.annual_volatility,
                        updated_at=CURRENT_TIMESTAMP;
                    """,
                    (
                        a["asset_id"],
                        portfolio_dict["portfolio_id"],
                        a["name"],
                        a["asset_class"],
                        a["balance"],
                        a["expected_annual_return"],
                        a["annual_volatility"],
                        a["currency"],
                        a["tax_category"],
                    ),
                )

            # Insert or update transactions
            for t in portfolio_dict.get("transactions", []):
                conn.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id, portfolio_id, name, amount, frequency,
                        start_date, end_date, category, tax_deductible
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(transaction_id) DO UPDATE SET
                        amount=excluded.amount,
                        frequency=excluded.frequency,
                        end_date=excluded.end_date;
                    """,
                    (
                        t["transaction_id"],
                        portfolio_dict["portfolio_id"],
                        t["name"],
                        t["amount"],
                        t["frequency"],
                        t["start_date"],
                        t.get("end_date"),
                        t.get("category", "general"),
                        1 if t.get("tax_deductible") else 0,
                    ),
                )