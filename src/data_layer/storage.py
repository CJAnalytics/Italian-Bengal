"""
Storage abstraction for the data layer.

Defines a StorageBackend ABC so the SQLite implementation can be swapped
for BigQuery (or another warehouse) without changing upstream code.

Each "layer" (raw, conformed, published) maps to an independent store —
in SQLite that means a separate .db file; in BigQuery it would be a dataset.
"""

from __future__ import annotations

import logging
import sqlite3
from abc import ABC, abstractmethod
from typing import List, Optional

import pandas as pd

from src.data_layer.models import DataLayerConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class StorageBackend(ABC):
    """Abstract interface for data-layer storage.

    All data operations go through this interface so the backing store
    (SQLite today, BigQuery tomorrow) can be swapped transparently.
    """

    @abstractmethod
    def write_table(
        self,
        layer: str,
        table_name: str,
        df: pd.DataFrame,
        if_exists: str = "replace",
    ) -> None:
        """Write a DataFrame as a table in the specified layer."""

    @abstractmethod
    def read_table(self, layer: str, table_name: str) -> pd.DataFrame:
        """Read an entire table from the specified layer."""

    @abstractmethod
    def execute_query(self, layer: str, query: str) -> pd.DataFrame:
        """Execute arbitrary SQL against a layer and return results."""

    @abstractmethod
    def create_view(self, layer: str, view_name: str, query: str) -> None:
        """Create or replace a SQL view in the specified layer."""

    @abstractmethod
    def table_exists(self, layer: str, table_name: str) -> bool:
        """Check whether a table exists in the specified layer."""

    @abstractmethod
    def list_tables(self, layer: str) -> List[str]:
        """Return names of all tables in a layer."""

    @abstractmethod
    def drop_table(self, layer: str, table_name: str) -> None:
        """Drop a table from the specified layer."""

    @abstractmethod
    def close(self) -> None:
        """Release all resources held by the backend."""


# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------


class SQLiteBackend(StorageBackend):
    """SQLite-backed storage — one .db file per layer."""

    def __init__(self, config: Optional[DataLayerConfig] = None) -> None:
        self._config = config or DataLayerConfig()
        self._config.storage_dir.mkdir(parents=True, exist_ok=True)
        self._connections: dict[str, sqlite3.Connection] = {}

    # -- connection pool (one per layer) --------------------------------------

    def _conn(self, layer: str) -> sqlite3.Connection:
        if layer not in self._connections:
            db_path = self._config.layer_db_path(layer)
            self._connections[layer] = sqlite3.connect(str(db_path))
            logger.debug(
                "Opened SQLite connection: layer=%s path=%s", layer, db_path
            )
        return self._connections[layer]

    # -- StorageBackend implementation ----------------------------------------

    def write_table(
        self,
        layer: str,
        table_name: str,
        df: pd.DataFrame,
        if_exists: str = "replace",
    ) -> None:
        conn = self._conn(layer)
        df.to_sql(table_name, conn, if_exists=if_exists, index=False)
        conn.commit()
        logger.info(
            "Table written: layer=%s table=%s rows=%d", layer, table_name, len(df)
        )

    def read_table(self, layer: str, table_name: str) -> pd.DataFrame:
        conn = self._conn(layer)
        return pd.read_sql(f"SELECT * FROM [{table_name}]", conn)

    def execute_query(self, layer: str, query: str) -> pd.DataFrame:
        conn = self._conn(layer)
        return pd.read_sql(query, conn)

    def create_view(self, layer: str, view_name: str, query: str) -> None:
        conn = self._conn(layer)
        conn.execute(f"DROP VIEW IF EXISTS [{view_name}]")
        conn.execute(f"CREATE VIEW [{view_name}] AS {query}")
        conn.commit()
        logger.info("View created: layer=%s view=%s", layer, view_name)

    def table_exists(self, layer: str, table_name: str) -> bool:
        conn = self._conn(layer)
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        )
        return cur.fetchone() is not None

    def list_tables(self, layer: str) -> List[str]:
        conn = self._conn(layer)
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        return [row[0] for row in cur.fetchall()]

    def drop_table(self, layer: str, table_name: str) -> None:
        conn = self._conn(layer)
        conn.execute(f"DROP TABLE IF EXISTS [{table_name}]")
        conn.commit()
        logger.info("Table dropped: layer=%s table=%s", layer, table_name)

    def close(self) -> None:
        for layer, conn in self._connections.items():
            conn.close()
            logger.debug("Closed SQLite connection: layer=%s", layer)
        self._connections.clear()
