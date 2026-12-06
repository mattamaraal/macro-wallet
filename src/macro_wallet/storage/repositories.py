"""
Repository Layer for SQLite Entity Persistence in macro-wallet.

Provides full CRUD (Create, Read, Update, Delete) operations, relational mapping,
batch transaction handlers, and search query filters for Portfolios, Assets,
Transactions, and Simulation Runs.
"""

import json
import sqlite3
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from macro_wallet.core.exceptions import (
    DuplicateEntityError,
    EntityNotFoundError,
    StorageError,
)
from macro_wallet.core.models import Asset, Portfolio, Transaction
from macro_wallet.core.types import (
    AssetClass,
    Currency,
    Frequency,
    TaxCategory,
)
from macro_wallet.storage.database import DatabaseManager


class PortfolioRepository:
    """Repository handling database persistence and retrieval for Portfolio entities."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def create(self, portfolio: Portfolio) -> Portfolio:
        """
        Inserts a new portfolio entity along with its constituent assets and transactions.
        Raises DuplicateEntityError if portfolio_id or name already exists.
        """
        portfolio_dict = portfolio.to_dict()

        try:
            with self.db_manager.transaction() as conn:
                # Check for existing duplicate name
                cursor = conn.execute(
                    "SELECT portfolio_id FROM portfolios WHERE name = ?;",
                    (portfolio.name,),
                )
                if cursor.fetchone() is not None:
                    raise DuplicateEntityError("Portfolio", "name", portfolio.name)

                conn.execute(
                    """
                    INSERT INTO portfolios (portfolio_id, name, base_currency, created_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (
                        portfolio.portfolio_id,
                        portfolio.name,
                        portfolio.base_currency.value,
                        portfolio.created_at.isoformat(),
                    ),
                )

                # Persist attached assets
                asset_repo = AssetRepository(self.db_manager)
                for asset in portfolio.assets:
                    asset_repo._create_with_connection(conn, portfolio.portfolio_id, asset)

                # Persist attached transactions
                tx_repo = TransactionRepository(self.db_manager)
                for tx in portfolio.transactions:
                    tx_repo._create_with_connection(conn, portfolio.portfolio_id, tx)

            return portfolio
        except sqlite3.IntegrityError as e:
            raise DuplicateEntityError("Portfolio", "portfolio_id", portfolio.portfolio_id) from e

    def get_by_id(self, portfolio_id: str) -> Portfolio:
        """
        Retrieves a complete portfolio by its unique ID, loading all child assets and transactions.
        Raises EntityNotFoundError if no record exists.
        """
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT portfolio_id, name, base_currency, created_at
                FROM portfolios
                WHERE portfolio_id = ?;
                """,
                (portfolio_id,),
            )
            row = cursor.fetchone()
            if not row:
                raise EntityNotFoundError("Portfolio", portfolio_id)

            portfolio = Portfolio(
                portfolio_id=row["portfolio_id"],
                name=row["name"],
                base_currency=Currency(row["base_currency"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )

            # Load child assets
            asset_repo = AssetRepository(self.db_manager)
            portfolio.assets = asset_repo.get_by_portfolio_id(portfolio_id, conn=conn)

            # Load child transactions
            tx_repo = TransactionRepository(self.db_manager)
            portfolio.transactions = tx_repo.get_by_portfolio_id(portfolio_id, conn=conn)

            return portfolio
        finally:
            conn.close()

    def get_by_name(self, name: str) -> Portfolio:
        """Retrieves portfolio by unique name tag."""
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                "SELECT portfolio_id FROM portfolios WHERE name = ?;", (name,)
            )
            row = cursor.fetchone()
            if not row:
                raise EntityNotFoundError("Portfolio", name)
            return self.get_by_id(row["portfolio_id"])
        finally:
            conn.close()

    def list_all(self, limit: int = 100, offset: int = 0) -> List[Portfolio]:
        """Lists stored portfolio records with pagination."""
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT portfolio_id FROM portfolios
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?;
                """,
                (limit, offset),
            )
            rows = cursor.fetchall()
            return [self.get_by_id(row["portfolio_id"]) for row in rows]
        finally:
            conn.close()

    def update(self, portfolio: Portfolio) -> Portfolio:
        """Updates portfolio metadata and synchronizes child asset/transaction states."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE portfolios
                SET name = ?, base_currency = ?
                WHERE portfolio_id = ?;
                """,
                (portfolio.name, portfolio.base_currency.value, portfolio.portfolio_id),
            )
            if cursor.rowcount == 0:
                raise EntityNotFoundError("Portfolio", portfolio.portfolio_id)

            # Sync assets and transactions
            asset_repo = AssetRepository(self.db_manager)
            tx_repo = TransactionRepository(self.db_manager)

            asset_repo._sync_portfolio_assets(conn, portfolio.portfolio_id, portfolio.assets)
            tx_repo._sync_portfolio_transactions(conn, portfolio.portfolio_id, portfolio.transactions)

        return portfolio

    def delete(self, portfolio_id: str) -> bool:
        """Deletes a portfolio and cascades deletion to all child assets and transactions."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM portfolios WHERE portfolio_id = ?;", (portfolio_id,)
            )
            if cursor.rowcount == 0:
                raise EntityNotFoundError("Portfolio", portfolio_id)
            return True


class AssetRepository:
    """Repository handling database operations for individual Asset holdings."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def _create_with_connection(self, conn: sqlite3.Connection, portfolio_id: str, asset: Asset) -> None:
        conn.execute(
            """
            INSERT INTO assets (
                asset_id, portfolio_id, name, asset_class, balance,
                expected_annual_return, annual_volatility, currency, tax_category,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                asset.asset_id,
                portfolio_id,
                asset.name,
                asset.asset_class.value,
                asset.balance,
                asset.expected_annual_return,
                asset.annual_volatility,
                asset.currency.value,
                asset.tax_category.value,
                asset.created_at.isoformat(),
                asset.updated_at.isoformat(),
            ),
        )

    def create(self, portfolio_id: str, asset: Asset) -> Asset:
        """Adds a new asset record to an existing portfolio."""
        with self.db_manager.transaction() as conn:
            self._create_with_connection(conn, portfolio_id, asset)
        return asset

    def get_by_id(self, asset_id: str) -> Asset:
        """Fetches a single asset record by asset_id."""
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                "SELECT * FROM assets WHERE asset_id = ?;", (asset_id,)
            )
            row = cursor.fetchone()
            if not row:
                raise EntityNotFoundError("Asset", asset_id)

            return Asset(
                asset_id=row["asset_id"],
                name=row["name"],
                asset_class=AssetClass(row["asset_class"]),
                balance=row["balance"],
                expected_annual_return=row["expected_annual_return"],
                annual_volatility=row["annual_volatility"],
                currency=Currency(row["currency"]),
                tax_category=TaxCategory(row["tax_category"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
        finally:
            conn.close()

    def get_by_portfolio_id(
        self, portfolio_id: str, conn: Optional[sqlite3.Connection] = None
    ) -> List[Asset]:
        """Fetches all assets assigned to a given portfolio."""
        should_close = False
        if conn is None:
            conn = self.db_manager.get_connection()
            should_close = True

        try:
            cursor = conn.execute(
                "SELECT * FROM assets WHERE portfolio_id = ? ORDER BY balance DESC;",
                (portfolio_id,),
            )
            rows = cursor.fetchall()
            return [
                Asset(
                    asset_id=row["asset_id"],
                    name=row["name"],
                    asset_class=AssetClass(row["asset_class"]),
                    balance=row["balance"],
                    expected_annual_return=row["expected_annual_return"],
                    annual_volatility=row["annual_volatility"],
                    currency=Currency(row["currency"]),
                    tax_category=TaxCategory(row["tax_category"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                )
                for row in rows
            ]
        finally:
            if should_close:
                conn.close()

    def update_balance(self, asset_id: str, new_balance: float) -> bool:
        """Updates asset balance and updates the updated_at timestamp."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE assets
                SET balance = ?, updated_at = CURRENT_TIMESTAMP
                WHERE asset_id = ?;
                """,
                (new_balance, asset_id),
            )
            if cursor.rowcount == 0:
                raise EntityNotFoundError("Asset", asset_id)
            return True

    def delete(self, asset_id: str) -> bool:
        """Deletes an asset record."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute("DELETE FROM assets WHERE asset_id = ?;", (asset_id,))
            if cursor.rowcount == 0:
                raise EntityNotFoundError("Asset", asset_id)
            return True

    def _sync_portfolio_assets(
        self, conn: sqlite3.Connection, portfolio_id: str, current_assets: List[Asset]
    ) -> None:
        """Synchronizes in-memory assets with database state (insert, update, delete)."""
        existing_assets = self.get_by_portfolio_id(portfolio_id, conn=conn)
        existing_ids = {a.asset_id for a in existing_assets}
        current_ids = {a.asset_id for a in current_assets}

        # Delete removed assets
        for asset_id in existing_ids - current_ids:
            conn.execute("DELETE FROM assets WHERE asset_id = ?;", (asset_id,))

        # Update or Insert active assets
        for asset in current_assets:
            if asset.asset_id in existing_ids:
                conn.execute(
                    """
                    UPDATE assets
                    SET name = ?, asset_class = ?, balance = ?,
                        expected_annual_return = ?, annual_volatility = ?,
                        currency = ?, tax_category = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE asset_id = ?;
                    """,
                    (
                        asset.name,
                        asset.asset_class.value,
                        asset.balance,
                        asset.expected_annual_return,
                        asset.annual_volatility,
                        asset.currency.value,
                        asset.tax_category.value,
                        asset.asset_id,
                    ),
                )
            else:
                self._create_with_connection(conn, portfolio_id, asset)


class TransactionRepository:
    """Repository handling database operations for scheduled Transactions."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def _create_with_connection(
        self, conn: sqlite3.Connection, portfolio_id: str, tx: Transaction
    ) -> None:
        conn.execute(
            """
            INSERT INTO transactions (
                transaction_id, portfolio_id, name, amount, frequency,
                start_date, end_date, category, tax_deductible, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                tx.transaction_id,
                portfolio_id,
                tx.name,
                tx.amount,
                tx.frequency.value,
                tx.start_date.isoformat(),
                tx.end_date.isoformat() if tx.end_date else None,
                tx.category,
                1 if tx.tax_deductible else 0,
                tx.created_at.isoformat(),
            ),
        )

    def create(self, portfolio_id: str, tx: Transaction) -> Transaction:
        """Adds a transaction record to an existing portfolio."""
        with self.db_manager.transaction() as conn:
            self._create_with_connection(conn, portfolio_id, tx)
        return tx

    def get_by_portfolio_id(
        self, portfolio_id: str, conn: Optional[sqlite3.Connection] = None
    ) -> List[Transaction]:
        """Fetches all scheduled cash flows assigned to a portfolio."""
        should_close = False
        if conn is None:
            conn = self.db_manager.get_connection()
            should_close = True

        try:
            cursor = conn.execute(
                "SELECT * FROM transactions WHERE portfolio_id = ? ORDER BY start_date ASC;",
                (portfolio_id,),
            )
            rows = cursor.fetchall()
            return [
                Transaction(
                    transaction_id=row["transaction_id"],
                    name=row["name"],
                    amount=row["amount"],
                    frequency=Frequency(row["frequency"]),
                    start_date=date.fromisoformat(row["start_date"]),
                    end_date=date.fromisoformat(row["end_date"]) if row["end_date"] else None,
                    category=row["category"],
                    tax_deductible=bool(row["tax_deductible"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                )
                for row in rows
            ]
        finally:
            if should_close:
                conn.close()

    def delete(self, transaction_id: str) -> bool:
        """Deletes a transaction record."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM transactions WHERE transaction_id = ?;", (transaction_id,)
            )
            if cursor.rowcount == 0:
                raise EntityNotFoundError("Transaction", transaction_id)
            return True

    def _sync_portfolio_transactions(
        self, conn: sqlite3.Connection, portfolio_id: str, current_txs: List[Transaction]
    ) -> None:
        """Synchronizes in-memory transactions with database state."""
        existing_txs = self.get_by_portfolio_id(portfolio_id, conn=conn)
        existing_ids = {t.transaction_id for t in existing_txs}
        current_ids = {t.transaction_id for t in current_txs}

        # Delete removed transactions
        for tx_id in existing_ids - current_ids:
            conn.execute("DELETE FROM transactions WHERE transaction_id = ?;", (tx_id,))

        # Update or Insert active transactions
        for tx in current_txs:
            if tx.transaction_id in existing_ids:
                conn.execute(
                    """
                    UPDATE transactions
                    SET name = ?, amount = ?, frequency = ?, start_date = ?,
                        end_date = ?, category = ?, tax_deductible = ?
                    WHERE transaction_id = ?;
                    """,
                    (
                        tx.name,
                        tx.amount,
                        tx.frequency.value,
                        tx.start_date.isoformat(),
                        tx.end_date.isoformat() if tx.end_date else None,
                        tx.category,
                        1 if tx.tax_deductible else 0,
                        tx.transaction_id,
                    ),
                )
            else:
                self._create_with_connection(conn, portfolio_id, tx)


class SimulationRunRepository:
    """Repository handling persistence and querying of completed Simulation execution snapshots."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def save_run(
        self,
        portfolio_id: str,
        horizon_months: int,
        num_paths: int,
        mean_final: float,
        median_final: float,
        p10_final: float,
        p90_final: float,
    ) -> int:
        """Saves a summary snapshot of a simulation run execution. Returns the database row ID."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO simulation_runs (
                    portfolio_id, horizon_months, num_paths,
                    mean_final_value, median_final_value, p10_final_value, p90_final_value
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    portfolio_id,
                    horizon_months,
                    num_paths,
                    mean_final,
                    median_final,
                    p10_final,
                    p90_final,
                ),
            )
            return cursor.lastrowid

    def list_by_portfolio_id(
        self, portfolio_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Queries historical simulation runs associated with a portfolio."""
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT * FROM simulation_runs
                WHERE portfolio_id = ?
                ORDER BY executed_at DESC
                LIMIT ?;
                """,
                (portfolio_id, limit),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def delete_run(self, run_id: int) -> bool:
        """Deletes a simulation run snapshot record."""
        with self.db_manager.transaction() as conn:
            cursor = conn.execute("DELETE FROM simulation_runs WHERE run_id = ?;", (run_id,))
            if cursor.rowcount == 0:
                raise EntityNotFoundError("SimulationRun", run_id)
            return True