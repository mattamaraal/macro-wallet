"""
Database Schema DDL and Migration Management for SQLite storage.

Defines database schemas, indexes, foreign keys, and versioned migration tracking.
"""

import sqlite3
from typing import List
from macro_wallet.core.exceptions import DatabaseMigrationError


SCHEMA_VERSION = 1


CREATE_SCHEMA_V1: List[str] = [
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolios (
        portfolio_id TEXT PRIMARY KEY,
        name TEXT UNIQUE NOT NULL,
        base_currency TEXT NOT NULL DEFAULT 'USD',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS assets (
        asset_id TEXT PRIMARY KEY,
        portfolio_id TEXT NOT NULL,
        name TEXT NOT NULL,
        asset_class TEXT NOT NULL,
        balance REAL NOT NULL,
        expected_annual_return REAL NOT NULL,
        annual_volatility REAL NOT NULL,
        currency TEXT NOT NULL DEFAULT 'USD',
        tax_category TEXT NOT NULL DEFAULT 'taxable',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        portfolio_id TEXT NOT NULL,
        name TEXT NOT NULL,
        amount REAL NOT NULL,
        frequency TEXT NOT NULL,
        start_date DATE NOT NULL,
        end_date DATE,
        category TEXT NOT NULL DEFAULT 'general',
        tax_deductible INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS simulation_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        portfolio_id TEXT NOT NULL,
        horizon_months INTEGER NOT NULL,
        num_paths INTEGER NOT NULL,
        mean_final_value REAL NOT NULL,
        median_final_value REAL NOT NULL,
        p10_final_value REAL NOT NULL,
        p90_final_value REAL NOT NULL,
        executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_assets_portfolio ON assets(portfolio_id);",
    "CREATE INDEX IF NOT EXISTS idx_transactions_portfolio ON transactions(portfolio_id);",
    "CREATE INDEX IF NOT EXISTS idx_sim_runs_portfolio ON simulation_runs(portfolio_id);",
]


class SchemaManager:
    """Manages SQLite schema initialization and migration execution."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_current_version(self) -> int:
        """Queries database schema version, returning 0 if uninitialized."""
        try:
            cursor = self.conn.execute("SELECT MAX(version) FROM schema_migrations;")
            row = cursor.fetchone()
            return row[0] if row and row[0] is not None else 0
        except sqlite3.OperationalError:
            return 0

    def initialize_schema(self) -> None:
        """Executes DDL statements to create database schema up to current version."""
        current_ver = self.get_current_version()
        if current_ver >= SCHEMA_VERSION:
            return

        try:
            with self.conn:
                for statement in CREATE_SCHEMA_V1:
                    self.conn.execute(statement)
                self.conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (?);", (SCHEMA_VERSION,)
                )
        except sqlite3.Error as e:
            raise DatabaseMigrationError(SCHEMA_VERSION, str(e))