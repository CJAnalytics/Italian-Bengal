"""
Stage 1 — LOAD (Deterministic)

Factory-pattern loader that reads from CSV, Excel, Snowflake, or Databricks
and writes raw data (zero transformation) to a raw_landing schema.

Assumptions:
- Snowflake / Databricks connection credentials live in environment variables
  (SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, SNOWFLAKE_WAREHOUSE,
   DATABRICKS_SERVER_HOSTNAME, DATABRICKS_HTTP_PATH, DATABRICKS_TOKEN).
- For warehouse sources, the loader reads the table with a full SELECT * and
  writes it back to raw_landing using pandas + connector write_pandas / to_sql.
- For file sources, pandas is the only I/O layer; no warehouse write is
  attempted in unit tests (the _write_to_warehouse method is mockable).
- target_table defaults to the source table/file stem if not provided.
"""

from __future__ import annotations

import os
import re
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import structlog

from src.models.schemas import LoadConfig, LoadResult, SourceType, TableLoadMeta

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseReader(ABC):
    """Reads data from a source and returns DataFrames plus metadata."""

    @abstractmethod
    def read(self, config: LoadConfig) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        """Return (dict_of_dataframes_keyed_by_table_name, metadata_dict)."""


# ---------------------------------------------------------------------------
# Concrete readers
# ---------------------------------------------------------------------------


class CSVReader(BaseReader):
    def read(self, config: LoadConfig) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        path = Path(config.file_path)  # type: ignore[arg-type]
        df = pd.read_csv(path, low_memory=False)
        table_name = re.sub(r"[^a-zA-Z0-9]", "_", path.stem).lower()
        metadata = {
            "file_path": str(path),
            "file_size_bytes": path.stat().st_size if path.exists() else None,
        }
        return {table_name: df}, metadata


class ExcelReader(BaseReader):
    def read(self, config: LoadConfig) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        path = Path(config.file_path)  # type: ignore[arg-type]
        sheet_mode = getattr(config, "sheet_mode", "auto")

        if config.sheet_name:
            # Explicit sheet name always wins
            df = pd.read_excel(path, sheet_name=config.sheet_name, engine="openpyxl")
            tables: Dict[str, pd.DataFrame] = {config.sheet_name: df}
            detected_mode = "single_sheet"
        elif sheet_mode == "single_sheet":
            # Force first sheet only
            all_tables = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            first_name = next(iter(all_tables))
            tables = {first_name: all_tables[first_name]}
            detected_mode = "single_sheet"
        else:
            # auto or multi_sheet: read all sheets
            all_tables = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            if sheet_mode == "auto" and len(all_tables) == 1:
                detected_mode = "single_sheet"
            else:
                detected_mode = "multi_sheet" if len(all_tables) > 1 else "single_sheet"
            tables = dict(all_tables)

        metadata = {
            "file_path": str(path),
            "sheets": list(tables.keys()),
            "sheet_mode": detected_mode,
            "file_size_bytes": path.stat().st_size if path.exists() else None,
        }
        return tables, metadata


class SnowflakeReader(BaseReader):
    def read(self, config: LoadConfig) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        try:
            import snowflake.connector  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "snowflake-connector-python is required for Snowflake sources"
            ) from exc

        conn = snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            user=os.environ["SNOWFLAKE_USER"],
            password=os.environ["SNOWFLAKE_PASSWORD"],
            warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", ""),
            database=config.database,
            schema=config.schema_name,
        )
        query = f'SELECT * FROM "{config.database}"."{config.schema_name}"."{config.table_name}"'
        df = pd.read_sql(query, conn)
        query_id = conn.execute_string(f"SELECT LAST_QUERY_ID()")[0].fetchone()[0]
        conn.close()
        table_name = (config.table_name or "snowflake_table").lower()
        metadata = {
            "database": config.database,
            "schema": config.schema_name,
            "table": config.table_name,
            "snowflake_query_id": query_id,
        }
        return {table_name: df}, metadata


class DatabricksReader(BaseReader):
    def read(self, config: LoadConfig) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        try:
            from databricks import sql as dbsql  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "databricks-sql-connector is required for Databricks sources"
            ) from exc

        conn = dbsql.connect(
            server_hostname=os.environ["DATABRICKS_SERVER_HOSTNAME"],
            http_path=os.environ["DATABRICKS_HTTP_PATH"],
            access_token=os.environ["DATABRICKS_TOKEN"],
        )
        query = f"SELECT * FROM `{config.database}`.`{config.schema_name}`.`{config.table_name}`"
        cursor = conn.cursor()
        cursor.execute(query)
        df = cursor.fetchall_arrow().to_pandas()
        conn.close()
        table_name = (config.table_name or "databricks_table").lower()
        metadata = {
            "database": config.database,
            "schema": config.schema_name,
            "table": config.table_name,
        }
        return {table_name: df}, metadata


# ---------------------------------------------------------------------------
# Reader factory
# ---------------------------------------------------------------------------

_READER_MAP: Dict[SourceType, type[BaseReader]] = {
    SourceType.CSV: CSVReader,
    SourceType.EXCEL: ExcelReader,
    SourceType.SNOWFLAKE: SnowflakeReader,
    SourceType.DATABRICKS: DatabricksReader,
}


def _get_reader(source_type: SourceType) -> BaseReader:
    cls = _READER_MAP.get(source_type)
    if cls is None:
        raise ValueError(f"Unsupported source type: {source_type}")
    return cls()


# ---------------------------------------------------------------------------
# Warehouse writer (Snowflake target only; extendable)
# ---------------------------------------------------------------------------


def _derive_target_table(config: LoadConfig) -> str:
    """Derive a landing table name from the source if not explicitly set."""
    if config.target_table:
        return config.target_table
    if config.file_path:
        stem = Path(config.file_path).stem
        # Sanitize: replace non-alphanumeric with underscores
        return re.sub(r"[^a-zA-Z0-9]", "_", stem).lower()
    if config.table_name:
        return f"raw_{config.table_name}".lower()
    return f"raw_import_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"


def _write_to_warehouse(df: pd.DataFrame, schema: str, table: str) -> None:
    """
    Write DataFrame to the target warehouse raw_landing schema.

    In production this uses the Snowflake write_pandas helper.
    In test/local mode, this is a no-op (patched by tests).
    """
    # Guard: only attempt real write if Snowflake env vars are present.
    if not os.environ.get("SNOWFLAKE_ACCOUNT"):
        logger.info(
            "warehouse_write_skipped",
            reason="SNOWFLAKE_ACCOUNT not set",
            schema=schema,
            table=table,
            rows=len(df),
        )
        return

    try:
        import snowflake.connector  # type: ignore
        from snowflake.connector.pandas_tools import write_pandas  # type: ignore

        conn = snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            user=os.environ["SNOWFLAKE_USER"],
            password=os.environ["SNOWFLAKE_PASSWORD"],
            warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", ""),
        )
        # Ensure schema exists
        conn.cursor().execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        success, chunks, rows, output = write_pandas(
            conn, df, table.upper(), schema=schema.upper(), auto_create_table=True
        )
        conn.close()
        logger.info(
            "warehouse_write_complete",
            schema=schema,
            table=table,
            rows=rows,
            chunks=chunks,
        )
    except Exception as exc:
        logger.error("warehouse_write_failed", error=str(exc), schema=schema, table=table)
        raise


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# Map DatasetType value -> raw schema name
_RAW_SCHEMA_MAP: Dict[str, str] = {
    "premium_listing": "raw_premium",
    "loss_run": "raw_claims",
    "ratebook": "raw_ratebook",
    "quote_listing": "raw_quotes",
    "loss_triangle": "raw_triangles",
    "reinsurance_summary": "raw_reinsurance",
    "bordereaux": "raw_bordereaux",
    "exposure_listing": "raw_exposure",
}


def _resolve_target_schema(config: LoadConfig, source_id: str) -> str:
    """Resolve the raw-landing schema from data_type hint, or use raw_landing as fallback."""
    if config.target_schema and config.target_schema != "raw_landing":
        return config.target_schema
    data_type = getattr(config, "data_type", None)
    if data_type and data_type in _RAW_SCHEMA_MAP:
        return _RAW_SCHEMA_MAP[data_type]
    return "raw_landing"


def load(
    config: LoadConfig, run_id: Optional[str] = None
) -> Tuple[Dict[str, pd.DataFrame], "LoadResult"]:
    """
    Stage 1 entry point.

    Reads data from the configured source, returns per-table DataFrames
    (keyed by table/sheet name) and a LoadResult with per-table metadata.

    v4 additions:
    - Auto-sets allow_skip_modelling=True when only 1 table/sheet is detected
      (unless the caller already set it explicitly in config).
    - Routes to typed raw schema (raw_premium, raw_claims, …) when data_type is set.
    - Adds sheet_mode and table_count to LoadResult.metadata.
    """
    run_id = run_id or str(uuid.uuid4())
    source_id = str(uuid.uuid4())
    target_table = _derive_target_table(config)
    effective_schema = _resolve_target_schema(config, source_id)

    log = logger.bind(
        run_id=run_id,
        source_id=source_id,
        source_type=config.source_type,
        target_schema=effective_schema,
        target_table=target_table,
    )
    log.info("load_started")

    reader = _get_reader(config.source_type)
    tables_dict, metadata = reader.read(config)

    # Auto-detect single-table fast path
    table_count = len(tables_dict)
    if table_count == 1 and not getattr(config, "allow_skip_modelling", False):
        config.allow_skip_modelling = True  # type: ignore[misc]
        log.info("allow_skip_modelling_auto_set", reason="single_table")

    # Expose sheet_mode and table_count in metadata
    sheet_mode_detected = metadata.get("sheet_mode", "single_sheet" if table_count == 1 else "multi_sheet")
    metadata["sheet_mode"] = sheet_mode_detected
    metadata["table_count"] = table_count
    metadata["allow_skip_modelling"] = getattr(config, "allow_skip_modelling", False)

    # Build per-table metadata
    tables_meta: List[TableLoadMeta] = []
    total_rows = 0
    all_columns: List[str] = []
    for tname, tdf in tables_dict.items():
        tables_meta.append(TableLoadMeta(
            table_name=tname,
            sheet_name=tname if config.source_type == SourceType.EXCEL else None,
            row_count=len(tdf),
            col_count=len(tdf.columns),
            column_names=list(tdf.columns),
            dtypes={c: str(tdf[c].dtype) for c in tdf.columns},
        ))
        total_rows += len(tdf)
        for c in tdf.columns:
            if c not in all_columns:
                all_columns.append(c)

    log.info(
        "source_read_complete",
        table_count=table_count,
        total_rows=total_rows,
        target_schema=effective_schema,
    )

    # Write each table to warehouse raw landing
    for tname, tdf in tables_dict.items():
        _write_to_warehouse(tdf, effective_schema, f"{target_table}_{tname}")

    result = LoadResult(
        source_id=source_id,
        run_id=run_id,
        source_type=config.source_type,
        row_count=total_rows,
        col_count=len(all_columns),
        schema_name=effective_schema,
        table_name=target_table,
        column_names=all_columns,
        tables=tables_meta,
        load_timestamp=datetime.utcnow().isoformat(),
        metadata=metadata,
    )
    log.info("load_complete", total_rows=total_rows, table_count=table_count)
    return tables_dict, result
