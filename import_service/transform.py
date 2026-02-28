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

from import_service.cache import _utcnow

def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    # Pandas NaN support
    if pd.isna(value):
        return None
    if isinstance(value, (int, float, bool, str)):
        return value
    return str(value)


def _normalize_single_column(name: Any) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    return normalized or "column"


def normalize_columns(columns: Iterable[Any]) -> Dict[str, str]:
    used: Dict[str, int] = {}
    mapping: Dict[str, str] = {}
    for original in columns:
        key = str(original)
        base = _normalize_single_column(original)
        idx = used.get(base, 0)
        used[base] = idx + 1
        mapping[key] = base if idx == 0 else f"{base}_{idx+1}"
    return mapping


def _normalize_plan_column_name(name: str, col_map: Dict[str, str]) -> str:
    if name in col_map:
        return col_map[name]
    # already normalized (or manually edited)
    normalized = _normalize_single_column(name)
    for source, mapped in col_map.items():
        if mapped == name:
            return name
        if _normalize_single_column(source) == normalized:
            return mapped
    return normalized


def clean_dataframe(df: pd.DataFrame, options: Optional[Dict[str, Any]] = None, return_column_map: bool = False):
    options = options or {}
    out = df.copy()

    # Trim whitespace-only values to null before null/duplicate handling.
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]):
            out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            out[col] = out[col].replace(r"^\s*$", pd.NA, regex=True)

    col_map = normalize_columns(out.columns)
    out.columns = [col_map[str(c)] for c in out.columns]

    if options.get("drop_all_null_columns", True):
        out = out.dropna(axis=1, how="all")
    if options.get("drop_all_null_rows", True):
        out = out.dropna(axis=0, how="all")

    if options.get("infer_types", True):
        for col in list(out.columns):
            series = out[col]
            if pd.api.types.is_object_dtype(series):
                numeric = pd.to_numeric(series, errors="coerce")
                num_ratio = float(numeric.notna().mean()) if len(numeric) > 0 else 0.0
                if num_ratio >= 0.8 and numeric.notna().sum() > 0:
                    out[col] = numeric
                    continue
                if options.get("parse_dates", True):
                    dates = pd.to_datetime(series, errors="coerce")
                    date_ratio = float(dates.notna().mean()) if len(dates) > 0 else 0.0
                    if date_ratio >= 0.8 and dates.notna().sum() > 0:
                        out[col] = dates

    if options.get("drop_duplicates", False):
        out = out.drop_duplicates()

    out = out.reset_index(drop=True)
    if return_column_map:
        return out, col_map
    return out


def _coerce_period_value(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (datetime.datetime, datetime.date, pd.Timestamp)):
        return value.isoformat()
    return str(value)


def melt_to_long(
    df: pd.DataFrame,
    id_columns: Optional[List[str]] = None,
    period_column: Optional[str] = None,
    value_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["row_ord", "variable", "value", "period", "entity_id"])

    id_columns = [c for c in (id_columns or []) if c in df.columns]
    period_column = period_column if period_column in df.columns else None

    if not id_columns and len(df.columns) > 0:
        # Sensible default: first column is identifier.
        id_columns = [df.columns[0]]

    excluded = set(id_columns)
    if period_column:
        excluded.add(period_column)

    if value_columns:
        value_columns = [c for c in value_columns if c in df.columns and c not in excluded]
    else:
        value_columns = [c for c in df.columns if c not in excluded]
    if not value_columns:
        raise ValueError("No value columns available to melt.")

    working = df.copy()
    working["__row_ord__"] = range(1, len(working) + 1)

    id_vars = ["__row_ord__"] + id_columns + ([period_column] if period_column else [])
    melted = pd.melt(
        working,
        id_vars=id_vars,
        value_vars=value_columns,
        var_name="variable",
        value_name="value",
    )

    melted = melted[melted["value"].notna()].copy()
    if melted.empty:
        return pd.DataFrame(columns=["row_ord", "variable", "value", "period", "entity_id"])

    if id_columns:
        parts = melted[id_columns].fillna("").astype(str)
        melted["entity_id"] = parts.agg("|".join, axis=1)
        melted.loc[melted["entity_id"].str.strip("|") == "", "entity_id"] = None
    else:
        melted["entity_id"] = None

    if period_column:
        melted["period"] = melted[period_column].map(_coerce_period_value)
    else:
        melted["period"] = None

    melted["row_ord"] = melted["__row_ord__"].astype(int)
    melted["value"] = melted["value"].map(lambda v: _to_jsonable(v))
    melted["value"] = melted["value"].map(lambda v: None if v is None else str(v))
    melted["variable"] = melted["variable"].map(str)

    return melted[["row_ord", "variable", "value", "period", "entity_id"]].reset_index(drop=True)


def dataframe_preview(df: pd.DataFrame, table_key: str, table_name: str) -> Dict[str, Any]:
    rows = min(len(df), PREVIEW_MAX_ROWS)
    if len(df) > PREVIEW_MAX_ROWS:
        raise ValueError(
            f"Table '{table_name}' has {len(df):,} rows; max preview rows is {PREVIEW_MAX_ROWS:,}. "
            "Please reduce the dataset or filter upstream."
        )
    sample = df.head(PREVIEW_SAMPLE_ROWS).to_dict(orient="records")
    sample = [{k: _to_jsonable(v) for k, v in row.items()} for row in sample]
    dtypes = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}
    columns = [str(c) for c in df.columns]
    default_plan = build_default_plan(columns, dtypes=dtypes, sample_rows=sample)
    store_records = len(df) <= PREVIEW_STORED_RECORDS_MAX
    return {
        "table_key": table_key,
        "table_name": table_name,
        "row_count": rows,
        "column_count": len(columns),
        "columns": columns,
        "dtypes": dtypes,
        "sample_rows": sample,
        "default_plan": default_plan,
        "records": [{str(k): _to_jsonable(v) for k, v in r.items()} for r in df.to_dict(orient="records")] if store_records else [],
        "records_capped": not store_records,
    }


def build_default_plan(
    columns: List[str],
    dtypes: Optional[Dict[str, str]] = None,
    sample_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _CLEANING_DEFAULTS = {
        "drop_all_null_rows": True,
        "drop_all_null_columns": True,
        "infer_types": True,
        "parse_dates": True,
        "drop_duplicates": False,
    }
    if not columns:
        return {
            "id_columns": [],
            "period_column": None,
            "value_columns": [],
            "cleaning_options": dict(_CLEANING_DEFAULTS),
        }

    dtypes = dtypes or {}
    numeric_cols: List[str] = []
    datetime_cols: List[str] = []
    text_cols: List[str] = []

    for c in columns:
        dtype_str = dtypes.get(c, "object").lower()
        if any(t in dtype_str for t in ("int", "float", "numeric", "decimal")):
            numeric_cols.append(c)
        elif any(t in dtype_str for t in ("datetime", "timestamp")):
            datetime_cols.append(c)
        else:
            if sample_rows and "object" in dtype_str:
                parseable, total = 0, 0
                for row in sample_rows[:10]:
                    val = row.get(c)
                    if val is None or str(val).strip() == "":
                        continue
                    total += 1
                    try:
                        float(str(val).replace(",", ""))
                        parseable += 1
                    except (ValueError, TypeError):
                        pass
                if total > 0 and parseable / total >= 0.8:
                    numeric_cols.append(c)
                    continue
            text_cols.append(c)

    period_col = None
    if datetime_cols:
        period_col = datetime_cols[0]
    else:
        period_candidates = [c for c in columns if re.search(r"(date|period|month|quarter|year)$", c, flags=re.I)]
        if period_candidates:
            period_col = period_candidates[0]

    id_pattern = re.compile(r"(^id$|_id$|number$|name$|code$|key$)", flags=re.I)
    id_cols = [c for c in text_cols if id_pattern.search(c)]
    if not id_cols and text_cols:
        id_cols = [text_cols[0]]

    assigned = set(id_cols)
    if period_col:
        assigned.add(period_col)
    value_columns = [c for c in numeric_cols if c not in assigned]

    return {
        "id_columns": id_cols,
        "period_column": period_col,
        "value_columns": value_columns,
        "cleaning_options": dict(_CLEANING_DEFAULTS),
    }


