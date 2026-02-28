"""
Import service: preview cache, cleaning, melting, persistence, and import logs.
"""
from __future__ import annotations

import datetime
import io
import json
import os
import re
import threading
import uuid
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from database import ImportJob, ImportLog, ImportRow


PREVIEW_TTL_SECONDS = int(os.getenv("IMPORT_PREVIEW_TTL_SECONDS", "600"))
PREVIEW_SAMPLE_ROWS = int(os.getenv("IMPORT_PREVIEW_SAMPLE_ROWS", "20"))
PREVIEW_MAX_ROWS = int(os.getenv("IMPORT_PREVIEW_MAX_ROWS", "500000"))
PREVIEW_STORED_RECORDS_MAX = int(os.getenv("IMPORT_PREVIEW_STORED_RECORDS_MAX", "100000"))
MAX_WAREHOUSE_ROWS = int(os.getenv("IMPORT_MAX_WAREHOUSE_ROWS", "500000"))
SUGGEST_PLAN_LIMIT_PER_HOUR = int(os.getenv("IMPORT_SUGGEST_LIMIT_PER_HOUR", "20"))

_preview_cache: Dict[str, Dict[str, Any]] = {}
_preview_lock = threading.Lock()
_suggest_rate: Dict[str, Dict[str, int]] = {}
_suggest_lock = threading.Lock()


# ---------------------------------------------------------------------------
# UploadStore: abstracted temp file storage for large imports
# ---------------------------------------------------------------------------

from import_service.cache import parse_ranges

def _decode_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    # utf-8 first, then latin-1 fallback.
    try:
        return pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")


def _read_excel_range(file_bytes: bytes, sheet_name: Optional[str], range_ref: str) -> pd.DataFrame:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=True)
    try:
        if sheet_name and sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            ws = wb[wb.sheetnames[0]]
        cells = ws[range_ref]
        rows = [[cell.value for cell in row] for row in cells]
        if not rows:
            return pd.DataFrame()
        header = [str(v) if v is not None else "" for v in rows[0]]
        data_rows = rows[1:]
        return pd.DataFrame(data_rows, columns=header)
    finally:
        wb.close()


def read_excel_bytes(
    file_bytes: bytes,
    sheet_name: Optional[str] = None,
    header_row: Optional[int] = None,
    skip_rows_before: int = 0,
    skip_rows_after: int = 0,
    ranges: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    if ranges:
        for idx, range_ref in enumerate(ranges, start=1):
            df = _read_excel_range(file_bytes, sheet_name=sheet_name, range_ref=range_ref)
            if skip_rows_before > 0:
                df = df.iloc[skip_rows_before:]
            if skip_rows_after > 0 and len(df) > skip_rows_after:
                df = df.iloc[: len(df) - skip_rows_after]
            df = df.reset_index(drop=True)
            tables.append({
                "table_key": f"range_{idx}",
                "table_name": f"Range {range_ref}",
                "range_ref": range_ref,
                "df": df,
            })
        return tables

    hdr = 0 if header_row is None else max(0, int(header_row) - 1)
    skiprows = max(0, int(skip_rows_before or 0))
    if sheet_name:
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, header=hdr, skiprows=skiprows)
        if skip_rows_after > 0 and len(df) > skip_rows_after:
            df = df.iloc[: len(df) - skip_rows_after]
        tables.append({
            "table_key": "sheet_1",
            "table_name": sheet_name,
            "range_ref": None,
            "df": df.reset_index(drop=True),
        })
    else:
        _MAX_SHEETS = 20
        all_sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, header=hdr, skiprows=skiprows)
        for idx, (name, df) in enumerate(all_sheets.items()):
            if idx >= _MAX_SHEETS:
                break
            if df.empty or df.dropna(how="all").empty:
                continue
            if skip_rows_after > 0 and len(df) > skip_rows_after:
                df = df.iloc[: len(df) - skip_rows_after]
            tables.append({
                "table_key": f"sheet_{idx + 1}",
                "table_name": str(name),
                "range_ref": None,
                "df": df.reset_index(drop=True),
            })
    return tables


def ingest_tabular_bytes(
    file_bytes: bytes,
    filename: str,
    source_type: Optional[str] = None,
    sheet_name: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    options = options or {}
    source_type = (source_type or "").strip().lower()
    if not source_type:
        lower = (filename or "").lower()
        if lower.endswith(".xlsx") or lower.endswith(".xlsm") or lower.endswith(".xls"):
            source_type = "excel"
        elif lower.endswith(".csv"):
            source_type = "csv"
    if source_type not in ("csv", "excel"):
        raise ValueError("Unsupported source_type. Use csv or excel.")

    if source_type == "csv":
        df = _decode_csv_bytes(file_bytes)
        return [{"table_key": "table_1", "table_name": filename or "CSV", "range_ref": None, "df": df}]

    return read_excel_bytes(
        file_bytes=file_bytes,
        sheet_name=sheet_name,
        header_row=options.get("header_row"),
        skip_rows_before=int(options.get("skip_rows_before", 0) or 0),
        skip_rows_after=int(options.get("skip_rows_after", 0) or 0),
        ranges=parse_ranges(options.get("ranges")),
    )


def _ensure_select_query(query: str) -> str:
    q = (query or "").strip().rstrip(";")
    if not q:
        raise ValueError("query is required")
    # Keep this conservative for v1.
    if not re.match(r"^\s*select\b", q, flags=re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if re.search(r";", q):
        raise ValueError("Only one SELECT statement is allowed.")
    return q


def run_databricks_query(query: str) -> pd.DataFrame:
    q = _ensure_select_query(query)
    try:
        import databricks.sql as databricks_sql
    except Exception as exc:
        raise RuntimeError("databricks-sql-connector is not installed.") from exc

    hostname = os.getenv("DATABRICKS_SERVER_HOSTNAME")
    http_path = os.getenv("DATABRICKS_HTTP_PATH")
    access_token = os.getenv("DATABRICKS_ACCESS_TOKEN")
    if not hostname or not http_path or not access_token:
        raise ValueError("Missing Databricks credentials: DATABRICKS_SERVER_HOSTNAME, DATABRICKS_HTTP_PATH, DATABRICKS_ACCESS_TOKEN")

    with databricks_sql.connect(
        server_hostname=hostname,
        http_path=http_path,
        access_token=access_token,
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute(q)
            rows = cursor.fetchmany(MAX_WAREHOUSE_ROWS + 1)
            if len(rows) > MAX_WAREHOUSE_ROWS:
                raise ValueError(f"Query exceeded row limit ({MAX_WAREHOUSE_ROWS:,}).")
            columns = [c[0] for c in cursor.description]
            return pd.DataFrame(rows, columns=columns)


def run_snowflake_query(query: str) -> pd.DataFrame:
    q = _ensure_select_query(query)
    try:
        import snowflake.connector
    except Exception as exc:
        raise RuntimeError("snowflake-connector-python is not installed.") from exc

    account = os.getenv("SNOWFLAKE_ACCOUNT")
    user = os.getenv("SNOWFLAKE_USER")
    password = os.getenv("SNOWFLAKE_PASSWORD")
    warehouse = os.getenv("SNOWFLAKE_WAREHOUSE")
    database = os.getenv("SNOWFLAKE_DATABASE")
    schema = os.getenv("SNOWFLAKE_SCHEMA")
    if not account or not user or not password:
        raise ValueError("Missing Snowflake credentials: SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD")

    conn = snowflake.connector.connect(
        account=account,
        user=user,
        password=password,
        warehouse=warehouse,
        database=database,
        schema=schema,
    )
    try:
        cursor = conn.cursor()
        try:
            cursor.execute(q)
            rows = cursor.fetchmany(MAX_WAREHOUSE_ROWS + 1)
            if len(rows) > MAX_WAREHOUSE_ROWS:
                raise ValueError(f"Query exceeded row limit ({MAX_WAREHOUSE_ROWS:,}).")
            columns = [c[0] for c in cursor.description]
            return pd.DataFrame(rows, columns=columns)
        finally:
            cursor.close()
    finally:
        conn.close()


