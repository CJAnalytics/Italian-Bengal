"""
Metadata Catalog — central registry for tables, columns, and relationships.

The catalog tracks every table produced by the pipeline, its columns,
detected grain/structure, semantic roles, and inter-table relationships.
Consumers (analytics platform, modeling engine) query the catalog to
discover available data and resolve semantic roles to physical columns.

Storage: separate catalog.db (SQLite) distinct from the layer databases.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import List, Optional

import pandas as pd

from src.data_layer.models import (
    CatalogColumn,
    CatalogRelationship,
    CatalogTable,
    DataLayerConfig,
    TableStatus,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_SCHEMA_DDL = """\
CREATE TABLE IF NOT EXISTS catalog_tables (
    id                  TEXT PRIMARY KEY,
    source_file         TEXT NOT NULL DEFAULT '',
    source_sheet        TEXT NOT NULL DEFAULT '',
    region_index        INTEGER NOT NULL DEFAULT 0,
    import_timestamp    TEXT NOT NULL,
    table_name          TEXT NOT NULL,
    row_count           INTEGER NOT NULL DEFAULT 0,
    col_count           INTEGER NOT NULL DEFAULT 0,
    status              TEXT NOT NULL DEFAULT 'pending_classification',
    grain               TEXT,
    grain_confidence    REAL NOT NULL DEFAULT 0.0,
    structure_type      TEXT,
    structure_confidence REAL NOT NULL DEFAULT 0.0,
    refresh_cadence     TEXT,
    last_refresh        TEXT,
    prior_settings_json TEXT
);

CREATE TABLE IF NOT EXISTS catalog_columns (
    id               TEXT PRIMARY KEY,
    table_id         TEXT NOT NULL REFERENCES catalog_tables(id),
    column_name      TEXT NOT NULL,
    data_type        TEXT NOT NULL DEFAULT 'unknown',
    semantic_role    TEXT,
    role_confidence  REAL NOT NULL DEFAULT 0.0,
    null_pct         REAL NOT NULL DEFAULT 0.0,
    unique_count     INTEGER NOT NULL DEFAULT 0,
    unique_ratio     REAL NOT NULL DEFAULT 0.0,
    sample_values    TEXT NOT NULL DEFAULT '[]',
    is_key_candidate INTEGER NOT NULL DEFAULT 0,
    key_confidence   REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS catalog_relationships (
    id               TEXT PRIMARY KEY,
    left_table_id    TEXT NOT NULL REFERENCES catalog_tables(id),
    right_table_id   TEXT NOT NULL REFERENCES catalog_tables(id),
    left_column      TEXT NOT NULL,
    right_column     TEXT NOT NULL,
    join_type        TEXT NOT NULL DEFAULT '1:many',
    match_rate       REAL NOT NULL DEFAULT 0.0,
    confirmed_by_user INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL
);

-- Tracks tables explicitly published to the published layer with a data category tag.
-- category: premium | claims | ratebook | quote | external_quote
-- grain: the lowest detected grain string for that table (e.g. policy, coverage, claim, transaction)
CREATE TABLE IF NOT EXISTS published_tables (
    id               TEXT PRIMARY KEY,
    table_id         TEXT NOT NULL REFERENCES catalog_tables(id),
    category         TEXT NOT NULL,
    grain            TEXT,
    published_at     TEXT NOT NULL,
    published_by     TEXT,
    source_file      TEXT,
    row_count        INTEGER NOT NULL DEFAULT 0,
    col_count        INTEGER NOT NULL DEFAULT 0,
    columns_json     TEXT NOT NULL DEFAULT '[]',
    notes            TEXT,
    is_active        INTEGER NOT NULL DEFAULT 1
);

-- Stores uploaded external quote files (industry data).
CREATE TABLE IF NOT EXISTS external_quote_imports (
    id               TEXT PRIMARY KEY,
    filename         TEXT NOT NULL,
    upload_timestamp TEXT NOT NULL,
    uploaded_by      TEXT,
    row_count        INTEGER NOT NULL DEFAULT 0,
    col_count        INTEGER NOT NULL DEFAULT 0,
    source_org       TEXT,
    notes            TEXT,
    table_name       TEXT,
    is_active        INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_columns_table_id
    ON catalog_columns(table_id);
CREATE INDEX IF NOT EXISTS idx_rel_left
    ON catalog_relationships(left_table_id);
CREATE INDEX IF NOT EXISTS idx_rel_right
    ON catalog_relationships(right_table_id);
CREATE INDEX IF NOT EXISTS idx_published_tables_category
    ON published_tables(category);
CREATE INDEX IF NOT EXISTS idx_published_tables_table_id
    ON published_tables(table_id);
"""

# Grain hierarchy: lower index = finer grain (more rows per entity)
_GRAIN_HIERARCHY = [
    "transaction",
    "claim",
    "coverage",
    "policy",
    "object",
    "aggregate",
]


class MetadataCatalog:
    """CRUD interface over the catalog metadata store.

    Methods
    -------
    register_table   — ingest a new DataFrame, compute column stats, persist
    get_table        — fetch a CatalogTable (with columns) by id
    get_table_by_name — fetch by table_name (most recent import)
    list_tables      — all tables, optionally filtered by status
    update_*         — point updates for grain, structure, role, key, status
    add_relationship — record a detected/confirmed join
    get_relationships — query relationships by table and/or confirmation state
    """

    def __init__(self, config: Optional[DataLayerConfig] = None) -> None:
        self._config = config or DataLayerConfig()
        self._config.storage_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._config.catalog_db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.executescript(_SCHEMA_DDL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_table(
        self,
        df: pd.DataFrame,
        *,
        table_name: str,
        source_file: str = "",
        source_sheet: str = "",
        region_index: int = 0,
    ) -> CatalogTable:
        """Register a new table and compute basic column statistics.

        Parameters
        ----------
        df : pd.DataFrame
            The raw data (used to derive column-level stats).
        table_name : str
            Logical name for this table inside the catalog.
        source_file, source_sheet, region_index :
            Provenance metadata carried from the pipeline.

        Returns
        -------
        CatalogTable with populated ``columns`` list.
        """
        table = CatalogTable(
            table_name=table_name,
            source_file=source_file,
            source_sheet=source_sheet,
            region_index=region_index,
            row_count=len(df),
            col_count=len(df.columns),
        )

        self._conn.execute(
            """
            INSERT INTO catalog_tables
                (id, source_file, source_sheet, region_index, import_timestamp,
                 table_name, row_count, col_count, status,
                 grain, grain_confidence, structure_type, structure_confidence,
                 refresh_cadence, last_refresh, prior_settings_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                table.id,
                table.source_file,
                table.source_sheet,
                table.region_index,
                table.import_timestamp,
                table.table_name,
                table.row_count,
                table.col_count,
                table.status.value,
                table.grain,
                table.grain_confidence,
                table.structure_type,
                table.structure_confidence,
                table.refresh_cadence,
                table.last_refresh,
                json.dumps(table.prior_settings_json)
                if table.prior_settings_json
                else None,
            ),
        )

        columns = self._compute_columns(df, table.id)
        for col in columns:
            self._insert_column(col)

        self._conn.commit()
        table.columns = columns

        logger.info(
            "Table registered: id=%s name=%s cols=%d rows=%d",
            table.id,
            table_name,
            len(columns),
            len(df),
        )
        return table

    # ------------------------------------------------------------------
    # Column statistics
    # ------------------------------------------------------------------

    def _compute_columns(
        self, df: pd.DataFrame, table_id: str
    ) -> List[CatalogColumn]:
        limit = self._config.sample_values_limit
        row_count = len(df)
        columns: List[CatalogColumn] = []

        for col_name in df.columns:
            series = df[col_name]
            unique_ct = int(series.nunique())
            null_pct = (
                round(float(series.isna().mean()), 4) if row_count > 0 else 0.0
            )
            unique_ratio = (
                round(unique_ct / row_count, 4) if row_count > 0 else 0.0
            )
            samples = [
                str(v) for v in series.dropna().head(limit).tolist()
            ]

            columns.append(
                CatalogColumn(
                    table_id=table_id,
                    column_name=str(col_name),
                    data_type=str(series.dtype),
                    null_pct=null_pct,
                    unique_count=unique_ct,
                    unique_ratio=min(unique_ratio, 1.0),
                    sample_values=samples,
                )
            )

        return columns

    def _insert_column(self, col: CatalogColumn) -> None:
        self._conn.execute(
            """
            INSERT INTO catalog_columns
                (id, table_id, column_name, data_type, semantic_role,
                 role_confidence, null_pct, unique_count, unique_ratio,
                 sample_values, is_key_candidate, key_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                col.id,
                col.table_id,
                col.column_name,
                col.data_type,
                col.semantic_role,
                col.role_confidence,
                col.null_pct,
                col.unique_count,
                col.unique_ratio,
                json.dumps(col.sample_values),
                int(col.is_key_candidate),
                col.key_confidence,
            ),
        )

    # ------------------------------------------------------------------
    # Read — tables
    # ------------------------------------------------------------------

    def get_table(self, table_id: str) -> Optional[CatalogTable]:
        """Fetch a single table with its columns."""
        row = self._conn.execute(
            "SELECT * FROM catalog_tables WHERE id = ?", (table_id,)
        ).fetchone()
        if row is None:
            return None

        table = self._row_to_table(row)
        table.columns = self._get_columns(table_id)
        return table

    def get_table_by_name(self, table_name: str) -> Optional[CatalogTable]:
        """Fetch a table by its name (returns most recent import)."""
        row = self._conn.execute(
            "SELECT * FROM catalog_tables "
            "WHERE table_name = ? "
            "ORDER BY import_timestamp DESC LIMIT 1",
            (table_name,),
        ).fetchone()
        if row is None:
            return None

        table = self._row_to_table(row)
        table.columns = self._get_columns(table.id)
        return table

    def list_tables(
        self,
        status_filter: Optional[TableStatus] = None,
    ) -> List[CatalogTable]:
        """List all cataloged tables, optionally filtered by status."""
        if status_filter:
            rows = self._conn.execute(
                "SELECT * FROM catalog_tables "
                "WHERE status = ? ORDER BY import_timestamp DESC",
                (status_filter.value,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM catalog_tables ORDER BY import_timestamp DESC"
            ).fetchall()

        tables: List[CatalogTable] = []
        for row in rows:
            table = self._row_to_table(row)
            table.columns = self._get_columns(table.id)
            tables.append(table)
        return tables

    def _get_columns(self, table_id: str) -> List[CatalogColumn]:
        rows = self._conn.execute(
            "SELECT * FROM catalog_columns WHERE table_id = ? ORDER BY rowid",
            (table_id,),
        ).fetchall()
        return [self._row_to_column(r) for r in rows]

    # ------------------------------------------------------------------
    # Update — tables
    # ------------------------------------------------------------------

    def update_table_status(self, table_id: str, status: TableStatus) -> None:
        self._conn.execute(
            "UPDATE catalog_tables SET status = ? WHERE id = ?",
            (status.value, table_id),
        )
        self._conn.commit()

    def update_table_grain(
        self, table_id: str, grain: str, confidence: float
    ) -> None:
        self._conn.execute(
            "UPDATE catalog_tables SET grain = ?, grain_confidence = ? "
            "WHERE id = ?",
            (grain, confidence, table_id),
        )
        self._conn.commit()

    def update_table_structure(
        self, table_id: str, structure_type: str, confidence: float
    ) -> None:
        self._conn.execute(
            "UPDATE catalog_tables SET structure_type = ?, "
            "structure_confidence = ? WHERE id = ?",
            (structure_type, confidence, table_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Update — columns
    # ------------------------------------------------------------------

    def update_column_role(
        self, column_id: str, role: str, confidence: float
    ) -> None:
        self._conn.execute(
            "UPDATE catalog_columns SET semantic_role = ?, "
            "role_confidence = ? WHERE id = ?",
            (role, round(confidence, 4), column_id),
        )
        self._conn.commit()

    def update_column_key(
        self, column_id: str, is_key: bool, confidence: float
    ) -> None:
        self._conn.execute(
            "UPDATE catalog_columns SET is_key_candidate = ?, "
            "key_confidence = ? WHERE id = ?",
            (int(is_key), round(confidence, 4), column_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Relationships
    # ------------------------------------------------------------------

    def add_relationship(
        self,
        left_table_id: str,
        right_table_id: str,
        left_column: str,
        right_column: str,
        join_type: str,
        match_rate: float,
        confirmed_by_user: bool = False,
    ) -> CatalogRelationship:
        """Record a detected or confirmed join between two tables."""
        rel = CatalogRelationship(
            left_table_id=left_table_id,
            right_table_id=right_table_id,
            left_column=left_column,
            right_column=right_column,
            join_type=join_type,
            match_rate=match_rate,
            confirmed_by_user=confirmed_by_user,
        )
        self._conn.execute(
            """
            INSERT INTO catalog_relationships
                (id, left_table_id, right_table_id, left_column, right_column,
                 join_type, match_rate, confirmed_by_user, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rel.id,
                rel.left_table_id,
                rel.right_table_id,
                rel.left_column,
                rel.right_column,
                rel.join_type,
                rel.match_rate,
                int(rel.confirmed_by_user),
                rel.created_at,
            ),
        )
        self._conn.commit()
        logger.info(
            "Relationship added: id=%s left=%s right=%s",
            rel.id,
            left_table_id,
            right_table_id,
        )
        return rel

    def get_relationships(
        self,
        table_id: Optional[str] = None,
        confirmed_only: bool = False,
    ) -> List[CatalogRelationship]:
        """Query relationships, optionally scoped to a table or confirmation state."""
        query = "SELECT * FROM catalog_relationships WHERE 1=1"
        params: list = []
        if table_id:
            query += " AND (left_table_id = ? OR right_table_id = ?)"
            params.extend([table_id, table_id])
        if confirmed_only:
            query += " AND confirmed_by_user = 1"
        query += " ORDER BY created_at DESC"

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_relationship(r) for r in rows]

    def confirm_relationship(self, relationship_id: str) -> None:
        self._conn.execute(
            "UPDATE catalog_relationships SET confirmed_by_user = 1 "
            "WHERE id = ?",
            (relationship_id,),
        )
        self._conn.commit()

    def delete_relationship(self, relationship_id: str) -> None:
        self._conn.execute(
            "DELETE FROM catalog_relationships WHERE id = ?",
            (relationship_id,),
        )
        self._conn.commit()

    def delete_table(self, table_id: str) -> None:
        """Permanently delete a table, its columns, and associated relationships from the catalog."""
        # 1. Delete relationships where this table is involved
        self._conn.execute(
            "DELETE FROM catalog_relationships WHERE left_table_id = ? OR right_table_id = ?",
            (table_id, table_id),
        )
        # 2. Delete columns
        self._conn.execute(
            "DELETE FROM catalog_columns WHERE table_id = ?",
            (table_id,),
        )
        # 3. Delete from published_tables if it exists
        self._conn.execute(
            "DELETE FROM published_tables WHERE table_id = ?",
            (table_id,),
        )
        # 4. Finally delete the table entry
        self._conn.execute(
            "DELETE FROM catalog_tables WHERE id = ?",
            (table_id,),
        )
        self._conn.commit()
        logger.info("Table deleted from catalog: id=%s", table_id)

    # ------------------------------------------------------------------
    # Row → Pydantic mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_table(row: sqlite3.Row) -> CatalogTable:
        settings_raw = row["prior_settings_json"]
        settings = json.loads(settings_raw) if settings_raw else None
        return CatalogTable(
            id=row["id"],
            source_file=row["source_file"],
            source_sheet=row["source_sheet"],
            region_index=row["region_index"],
            import_timestamp=row["import_timestamp"],
            table_name=row["table_name"],
            row_count=row["row_count"],
            col_count=row["col_count"],
            status=TableStatus(row["status"]),
            grain=row["grain"],
            grain_confidence=row["grain_confidence"],
            structure_type=row["structure_type"],
            structure_confidence=row["structure_confidence"],
            refresh_cadence=row["refresh_cadence"],
            last_refresh=row["last_refresh"],
            prior_settings_json=settings,
        )

    @staticmethod
    def _row_to_column(row: sqlite3.Row) -> CatalogColumn:
        return CatalogColumn(
            id=row["id"],
            table_id=row["table_id"],
            column_name=row["column_name"],
            data_type=row["data_type"],
            semantic_role=row["semantic_role"],
            role_confidence=row["role_confidence"],
            null_pct=row["null_pct"],
            unique_count=row["unique_count"],
            unique_ratio=row["unique_ratio"],
            sample_values=json.loads(row["sample_values"]),
            is_key_candidate=bool(row["is_key_candidate"]),
            key_confidence=row["key_confidence"],
        )

    @staticmethod
    def _row_to_relationship(row: sqlite3.Row) -> CatalogRelationship:
        return CatalogRelationship(
            id=row["id"],
            left_table_id=row["left_table_id"],
            right_table_id=row["right_table_id"],
            left_column=row["left_column"],
            right_column=row["right_column"],
            join_type=row["join_type"],
            match_rate=row["match_rate"],
            confirmed_by_user=bool(row["confirmed_by_user"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish_table(
        self,
        table_id: str,
        category: str,
        *,
        published_by: str = "",
        notes: str = "",
    ) -> dict:
        """Mark a cataloged table as published to the published layer.

        Parameters
        ----------
        table_id : str
            ID of an existing catalog_tables entry.
        category : str
            One of: premium, claims, ratebook, quote, external_quote.
        published_by : str
            Username or identifier of the person publishing.
        notes : str
            Optional notes.

        Returns
        -------
        dict  — the created published_tables row as a dict.
        """
        table = self.get_table(table_id)
        if table is None:
            raise ValueError(f"Table {table_id!r} not found in catalog.")

        import uuid as _uuid

        pub_id = str(_uuid.uuid4())
        pub_ts = __import__("datetime").datetime.utcnow().isoformat()
        columns_json = json.dumps(
            [c.column_name for c in table.columns]
        )

        self._conn.execute(
            """
            INSERT INTO published_tables
                (id, table_id, category, grain, published_at, published_by,
                 source_file, row_count, col_count, columns_json, notes, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                pub_id,
                table_id,
                category,
                table.grain,
                pub_ts,
                published_by,
                table.source_file,
                table.row_count,
                table.col_count,
                columns_json,
                notes,
            ),
        )
        # Also mark the catalog_table status as published
        self._conn.execute(
            "UPDATE catalog_tables SET status = 'published' WHERE id = ?",
            (table_id,),
        )
        self._conn.commit()
        logger.info(
            "Table published: id=%s category=%s grain=%s",
            table_id,
            category,
            table.grain,
        )
        return {
            "id": pub_id,
            "table_id": table_id,
            "category": category,
            "grain": table.grain,
            "published_at": pub_ts,
            "published_by": published_by,
            "row_count": table.row_count,
            "col_count": table.col_count,
            "columns": json.loads(columns_json),
            "notes": notes,
        }

    def unpublish_table(self, published_id: str) -> None:
        """Deactivate a published entry (soft delete)."""
        self._conn.execute(
            "UPDATE published_tables SET is_active = 0 WHERE id = ?",
            (published_id,),
        )
        self._conn.commit()

    def list_published(
        self, category: Optional[str] = None, active_only: bool = True
    ) -> List[dict]:
        """Return all published table entries, optionally filtered by category."""
        query = "SELECT * FROM published_tables WHERE 1=1"
        params: list = []
        if active_only:
            query += " AND is_active = 1"
        if category:
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY published_at DESC"
        rows = self._conn.execute(query, params).fetchall()
        result = []
        for r in rows:
            result.append({
                "id": r["id"],
                "table_id": r["table_id"],
                "category": r["category"],
                "grain": r["grain"],
                "published_at": r["published_at"],
                "published_by": r["published_by"],
                "source_file": r["source_file"],
                "row_count": r["row_count"],
                "col_count": r["col_count"],
                "columns": json.loads(r["columns_json"] or "[]"),
                "notes": r["notes"],
                "is_active": bool(r["is_active"]),
            })
        return result

    # ------------------------------------------------------------------
    # Grain analysis helpers (lowest grain across published tables)
    # ------------------------------------------------------------------

    def get_lowest_grain(self, category: str) -> Optional[str]:
        """Return the lowest (finest) grain among all active published tables in a category.

        'Lowest' means the most granular: transaction < claim < coverage < policy < aggregate.
        """
        rows = self._conn.execute(
            "SELECT grain FROM published_tables WHERE category = ? AND is_active = 1",
            (category,),
        ).fetchall()
        grains = [r["grain"] for r in rows if r["grain"]]
        if not grains:
            return None
        # Return the grain with the lowest index in the hierarchy (finest detail)
        ranked = []
        for g in grains:
            try:
                ranked.append((g, _GRAIN_HIERARCHY.index(g)))
            except ValueError:
                ranked.append((g, len(_GRAIN_HIERARCHY)))
        ranked.sort(key=lambda x: x[1])
        return ranked[0][0]

    # ------------------------------------------------------------------
    # External quote imports
    # ------------------------------------------------------------------

    def register_external_quote(
        self,
        filename: str,
        row_count: int,
        col_count: int,
        *,
        table_name: str = "",
        source_org: str = "",
        uploaded_by: str = "",
        notes: str = "",
    ) -> dict:
        """Register an external industry quote file upload."""
        import uuid as _uuid

        eid = str(_uuid.uuid4())
        ts = __import__("datetime").datetime.utcnow().isoformat()
        self._conn.execute(
            """
            INSERT INTO external_quote_imports
                (id, filename, upload_timestamp, uploaded_by, row_count, col_count,
                 source_org, notes, table_name, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (eid, filename, ts, uploaded_by, row_count, col_count,
             source_org, notes, table_name),
        )
        self._conn.commit()
        logger.info("External quote registered: id=%s filename=%s", eid, filename)
        return {
            "id": eid,
            "filename": filename,
            "upload_timestamp": ts,
            "uploaded_by": uploaded_by,
            "row_count": row_count,
            "col_count": col_count,
            "source_org": source_org,
            "notes": notes,
            "table_name": table_name,
        }

    def list_external_quotes(self, active_only: bool = True) -> List[dict]:
        """Return all external quote import entries."""
        query = "SELECT * FROM external_quote_imports"
        if active_only:
            query += " WHERE is_active = 1"
        query += " ORDER BY upload_timestamp DESC"
        rows = self._conn.execute(query).fetchall()
        return [
            {
                "id": r["id"],
                "filename": r["filename"],
                "upload_timestamp": r["upload_timestamp"],
                "uploaded_by": r["uploaded_by"],
                "row_count": r["row_count"],
                "col_count": r["col_count"],
                "source_org": r["source_org"],
                "notes": r["notes"],
                "table_name": r["table_name"],
                "is_active": bool(r["is_active"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
