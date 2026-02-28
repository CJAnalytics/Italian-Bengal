"""
Stage 3 — DATA CLEANSE (Hybrid: Code + LLM)

Phase A — Reshape (Deterministic):
  - Melt wide-pivoted tables into standard long-form.
  - Drop 100%-null columns.
  - Drop exact duplicate rows.
  - Normalize whitespace in string columns.
  - Write intermediate table to staging schema.

Phase B — Semantic Map (LLM Agent):
  - Extract distinct attribute values from the staged table.
  - Send them to an LLM (OpenAI first, Anthropic fallback) for canonical mapping.
  - Apply the mapping to the staging table and write to cleansed schema.
  - Log all UNMAPPED attributes for human review.

Assumptions:
- The "staging" and "cleansed" schemas are Snowflake schemas; in test/local mode
  both _write_staging and _write_cleansed are no-ops (patched by tests).
- LLM API key lives in OPENAI_API_KEY (primary) or ANTHROPIC_API_KEY (fallback).
- If NEITHER key is present, Phase B raises a clear error rather than silently skipping.
- Melt: id_vars are the non-temporal columns; value_vars are the temporal columns
  detected by analyzer.py. If temporal_columns is empty, ALL numeric columns are
  treated as value_vars and all string/date columns as id_vars.
- Standard long-form output columns: entity_id, attribute, measure, period.
  entity_id is derived from the first key_column in the AnalysisResult; falls back
  to a generated integer index column named "_row_id".
- The staging table name is f"stg_{source_id[:8]}"; cleansed is f"cln_{source_id[:8]}".
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import structlog

from src.models.prompts import get_system_message, get_user_message
from src.models.schemas import (
    AnalysisResult,
    AttributeMapping,
    CleanseFix,
    CleansePhaseAResult,
    CleanseProposal,
    CleanseResult,
    CleanseTableResult,
    ShapeType,
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Phase A — Reshape helpers
# ---------------------------------------------------------------------------


def _drop_null_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop columns that are 100% null. Return (cleaned_df, dropped_col_names)."""
    null_mask = df.isnull().all()
    null_cols = list(df.columns[null_mask])
    return df.drop(columns=null_cols), null_cols


def _drop_duplicate_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows. Return (deduped_df, n_dropped)."""
    before = len(df)
    df = df.drop_duplicates()
    return df, before - len(df)


def _normalize_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing spaces and collapse internal whitespace in string cols."""
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            # Restore pandas NA for cells that were originally null
            .where(df[col].notna(), other=None)
        )
    return df


def _melt_wide_table(
    df: pd.DataFrame,
    analysis: AnalysisResult,
) -> pd.DataFrame:
    """
    Melt a wide-pivoted DataFrame into standard long-form:
    columns: entity_id, attribute, measure, period

    - id_vars: key columns from analysis + any non-temporal non-numeric columns
    - value_vars: temporal columns (from analysis) OR all numeric columns if
      analysis.temporal_columns is empty
    - period is extracted from the column name (e.g. "jan_premium" → "jan")
    - attribute is the non-period portion of the column name (e.g. "premium")
    """
    key_cols = analysis.key_columns or []
    temporal_cols = analysis.temporal_columns or []

    # Determine id_vars: key cols + any string columns not in temporal set
    numeric_cols = set(df.select_dtypes(include="number").columns)
    if temporal_cols:
        value_vars = temporal_cols
    else:
        # No temporal pattern detected — treat all numeric cols as value_vars
        value_vars = list(numeric_cols - set(key_cols))

    id_vars = [c for c in df.columns if c not in value_vars]

    if not id_vars:
        # Fallback: synthesise a row-id so melt has something to anchor on
        df = df.copy()
        df["_row_id"] = range(len(df))
        id_vars = ["_row_id"]

    melted = df.melt(id_vars=id_vars, value_vars=value_vars, var_name="_col_name", value_name="measure")

    # Extract period token and attribute from the variable column name
    melted["period"] = melted["_col_name"].apply(_extract_period_token)
    melted["attribute"] = melted["_col_name"].apply(_extract_attribute_token)
    melted.drop(columns=["_col_name"], inplace=True)

    # Rename first key column to entity_id if present
    if key_cols and key_cols[0] in melted.columns:
        melted.rename(columns={key_cols[0]: "entity_id"}, inplace=True)

    return melted


# Month/quarter tokens used in period extraction (lowercase)
_MONTH_ABBREVS_CL = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
}
_QUARTER_ABBREVS_CL = {"q1", "q2", "q3", "q4"}
_PERIOD_TOKENS = _MONTH_ABBREVS_CL | _QUARTER_ABBREVS_CL

# Year-month pattern like 2023_01 or 2023-02
_YEAR_MONTH_RE = re.compile(r"((?:19|20)\d{2}[_\-]\d{2})", re.IGNORECASE)


def _extract_period_token(col_name: str) -> Optional[str]:
    """
    Return the period token found in a column name, or None.

    Splits on [_\\-\\s] so that 'jan' in 'jan_premium' is a clean token.
    Also matches YYYY_MM patterns.
    """
    lower = col_name.lower()
    # Check year-month numeric pattern first
    ym = _YEAR_MONTH_RE.search(lower)
    if ym:
        return ym.group(1)
    parts = re.split(r"[_\-\s]", lower)
    for part in parts:
        if part in _PERIOD_TOKENS:
            return part
    return None


def _extract_attribute_token(col_name: str) -> str:
    """Remove the period token from the column name to get the attribute label."""
    lower = col_name.lower()
    # Remove year-month patterns
    cleaned = _YEAR_MONTH_RE.sub("", lower)
    # Remove standalone period tokens when surrounded by separators or at edges
    parts = re.split(r"[_\-\s]", cleaned)
    kept = [p for p in parts if p and p not in _PERIOD_TOKENS]
    result = "_".join(kept)
    return result or col_name.lower()


def _write_staging(df: pd.DataFrame, schema: str, table: str) -> None:
    """
    Write intermediate DataFrame to staging schema.

    Production: Snowflake write_pandas. No-op when SNOWFLAKE_ACCOUNT absent.
    """
    if not os.environ.get("SNOWFLAKE_ACCOUNT"):
        logger.info("staging_write_skipped", schema=schema, table=table, rows=len(df))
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
        conn.cursor().execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        write_pandas(conn, df, table.upper(), schema=schema.upper(), auto_create_table=True)
        conn.close()
    except Exception as exc:
        logger.error("staging_write_failed", error=str(exc))
        raise


def _write_cleansed(df: pd.DataFrame, schema: str, table: str) -> None:
    """Write final cleansed table; mirrors _write_staging."""
    if not os.environ.get("SNOWFLAKE_ACCOUNT"):
        logger.info("cleansed_write_skipped", schema=schema, table=table, rows=len(df))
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
        conn.cursor().execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        write_pandas(conn, df, table.upper(), schema=schema.upper(), auto_create_table=True)
        conn.close()
    except Exception as exc:
        logger.error("cleansed_write_failed", error=str(exc))
        raise


# ---------------------------------------------------------------------------
# Phase A — public function
# ---------------------------------------------------------------------------


def phase_a_reshape(
    df: pd.DataFrame,
    analysis: AnalysisResult,
    staging_schema: str = "staging",
) -> Tuple[pd.DataFrame, CleansePhaseAResult]:
    """
    Phase A entry point. Returns (reshaped_df, phase_a_result).

    The caller (cleanse()) passes the returned df directly into phase_b_semantic_map.
    """
    log = logger.bind(run_id=analysis.run_id, source_id=analysis.source_id)
    log.info("phase_a_started", rows_in=len(df))

    row_count_in = len(df)
    was_pivoted = False

    # 1. Melt if wide
    if analysis.shape_type == ShapeType.WIDE_PIVOTED:
        df = _melt_wide_table(df, analysis)
        was_pivoted = True
        log.info("melt_complete", rows_after_melt=len(df))

    # 2. Drop null columns
    df, null_cols_dropped = _drop_null_columns(df)
    if null_cols_dropped:
        log.info("null_columns_dropped", cols=null_cols_dropped)

    # 3. Drop duplicate rows
    df, dupes_dropped = _drop_duplicate_rows(df)
    if dupes_dropped:
        log.info("duplicate_rows_dropped", count=dupes_dropped)

    # 4. Normalize whitespace
    df = _normalize_whitespace(df)

    staging_table = f"stg_{analysis.source_id[:8]}"
    _write_staging(df, staging_schema, staging_table)

    result = CleansePhaseAResult(
        run_id=analysis.run_id,
        source_id=analysis.source_id,
        staging_schema=staging_schema,
        staging_table=staging_table,
        row_count_in=row_count_in,
        row_count_out=len(df),
        null_cols_dropped=null_cols_dropped,
        duplicate_rows_dropped=dupes_dropped,
        was_pivoted=was_pivoted,
    )
    log.info("phase_a_complete", rows_out=len(df), was_pivoted=was_pivoted)
    return df, result


# ---------------------------------------------------------------------------
# Phase B — LLM semantic mapping
# ---------------------------------------------------------------------------


def _call_openai(attributes: List[str]) -> str:
    """Call OpenAI chat completion and return raw JSON string."""
    import openai  # type: ignore

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": get_system_message()},
            {"role": "user", "content": get_user_message(attributes)},
        ],
        temperature=0,
        max_tokens=4096,
    )
    return response.choices[0].message.content or "[]"


def _call_anthropic(attributes: List[str]) -> str:
    """Call Anthropic Messages API and return raw JSON string."""
    import anthropic  # type: ignore

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    message = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=4096,
        system=get_system_message(),
        messages=[{"role": "user", "content": get_user_message(attributes)}],
    )
    return message.content[0].text if message.content else "[]"


def _parse_llm_response(raw: str, original_attributes: List[str]) -> List[AttributeMapping]:
    """
    Parse the LLM JSON response into AttributeMapping objects.

    Robustly handles:
    - Markdown fences (```json … ```)
    - Missing attributes (fills in UNMAPPED for any not returned by LLM)
    - Invalid JSON (logs warning, returns all as UNMAPPED)
    """
    # Strip markdown fences
    cleaned = re.sub(r"^```[a-z]*\n?|```$", "", raw.strip(), flags=re.MULTILINE).strip()

    mappings: List[AttributeMapping] = []
    try:
        data = json.loads(cleaned)
        returned_raws = set()
        for item in data:
            raw_name = item.get("raw", "")
            standard = item.get("standard", "UNMAPPED")
            confidence = float(item.get("confidence", 0.0))
            mappings.append(AttributeMapping(raw=raw_name, standard=standard, confidence=confidence))
            returned_raws.add(raw_name)

        # Fill in any attributes the LLM skipped
        for attr in original_attributes:
            if attr not in returned_raws:
                mappings.append(AttributeMapping(raw=attr, standard="UNMAPPED", confidence=0.0))
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        logger.warning("llm_response_parse_failed", error=str(exc), raw_response=raw[:200])
        mappings = [
            AttributeMapping(raw=attr, standard="UNMAPPED", confidence=0.0)
            for attr in original_attributes
        ]

    return mappings


def _get_distinct_attributes(df: pd.DataFrame) -> List[str]:
    """
    Extract the distinct attribute names to map.

    For long-form tables with an 'attribute' column: use distinct values.
    For others: use column names as the attribute list.
    """
    lower_map = {c.lower(): c for c in df.columns}
    if "attribute" in lower_map:
        return list(df[lower_map["attribute"]].dropna().unique())
    return list(df.columns)


def _apply_mapping(df: pd.DataFrame, mappings: List[AttributeMapping]) -> pd.DataFrame:
    """
    Apply the semantic mapping to the DataFrame.

    For long-form tables with an 'attribute' column: remap the values.
    For wide tables: rename columns.
    """
    lower_map = {c.lower(): c for c in df.columns}
    mapping_dict = {m.raw: m.standard for m in mappings if m.standard != "UNMAPPED"}

    if "attribute" in lower_map:
        attr_col = lower_map["attribute"]
        df = df.copy()
        df[attr_col] = df[attr_col].map(lambda x: mapping_dict.get(x, x))
    else:
        rename = {col: mapping_dict.get(col, col) for col in df.columns}
        df = df.rename(columns=rename)

    return df


def phase_b_semantic_map(
    df: pd.DataFrame,
    phase_a_result: CleansePhaseAResult,
    cleansed_schema: str = "cleansed",
) -> Tuple[pd.DataFrame, List[AttributeMapping], Dict[str, Any]]:
    """
    Phase B entry point. Returns (mapped_df, attribute_mappings, llm_audit).

    llm_audit contains the full prompt/response audit trail for the LLM call.
    LLM call order: OpenAI → Anthropic → raise RuntimeError (no silent fallback).
    """
    from datetime import datetime as _dt
    log = logger.bind(run_id=phase_a_result.run_id, source_id=phase_a_result.source_id)

    attributes = _get_distinct_attributes(df)
    log.info("phase_b_started", distinct_attributes=len(attributes))

    raw_response: Optional[str] = None
    provider: str = ""
    model: str = ""
    system_prompt = get_system_message()
    user_prompt = get_user_message(attributes)

    if os.environ.get("OPENAI_API_KEY"):
        log.info("llm_call_openai")
        provider = "openai"
        model = "gpt-4o-mini"
        raw_response = _call_openai(attributes)
    elif os.environ.get("ANTHROPIC_API_KEY"):
        log.info("llm_call_anthropic")
        provider = "anthropic"
        model = "claude-3-haiku-20240307"
        raw_response = _call_anthropic(attributes)
    else:
        raise RuntimeError(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY."
        )

    mappings = _parse_llm_response(raw_response, attributes)

    unmapped = [m.raw for m in mappings if m.standard == "UNMAPPED"]
    if unmapped:
        log.warning("unmapped_attributes", count=len(unmapped), attributes=unmapped)

    df = _apply_mapping(df, mappings)

    cleansed_table = f"cln_{phase_a_result.source_id[:8]}"
    _write_cleansed(df, cleansed_schema, cleansed_table)

    llm_audit: Dict[str, Any] = {
        "model": model,
        "provider": provider,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "raw_response": raw_response,
        "parsed_mappings": [m.model_dump() for m in mappings],
        "total_attributes": len(attributes),
        "mapped_count": len(mappings) - len(unmapped),
        "unmapped_count": len(unmapped),
        "invoked_at": _dt.utcnow().isoformat(),
    }

    log.info(
        "phase_b_complete",
        total_attributes=len(attributes),
        unmapped_count=len(unmapped),
    )
    return df, mappings, llm_audit


# ---------------------------------------------------------------------------
# Public API — combined entry point
# ---------------------------------------------------------------------------


def cleanse(
    df: pd.DataFrame,
    analysis: AnalysisResult,
    staging_schema: str = "staging",
    cleansed_schema: str = "cleansed",
) -> Tuple[pd.DataFrame, CleanseResult]:
    """
    Stage 4 (v4) entry point — post-modelling structural repair only.

    Phase A runs reshape + null drops + dedup + whitespace normalization.
    Phase B (LLM semantic mapping) has been moved to Stage 5 — IMPROVE.

    Returns (cleansed_df, CleanseResult).
    """
    # Phase A — deterministic structural repair
    df_staged, phase_a_result = phase_a_reshape(df, analysis, staging_schema)

    cleansed_table = f"cln_{analysis.source_id[:8]}"

    result = CleanseResult(
        run_id=analysis.run_id,
        source_id=analysis.source_id,
        phase_a=phase_a_result,
        attribute_mappings=[],     # Semantic mapping moved to Improve stage
        cleansed_schema=cleansed_schema,
        cleansed_table=cleansed_table,
        row_count_final=len(df_staged),
    )
    return df_staged, result


# ---------------------------------------------------------------------------
# Per-table cleansing (5-stage pipeline — no reshape/melt)
# ---------------------------------------------------------------------------


def _coerce_numeric_strings(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Attempt to convert string columns that look numeric to numeric dtype."""
    coercions: Dict[str, str] = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        converted = pd.to_numeric(non_null, errors="coerce")
        success_rate = converted.notna().sum() / len(non_null)
        if success_rate >= 0.8:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            coercions[col] = f"object -> {df[col].dtype}"
    return df, coercions


def _strip_currency_symbols(df: pd.DataFrame) -> pd.DataFrame:
    """Strip $, %, comma from columns that look like currency/percent."""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        sample = non_null.head(50).astype(str)
        # If most values contain $, %, or , treat as formatted numeric
        has_currency = sample.str.contains(r"[\$%,]", regex=True).mean()
        if has_currency >= 0.5:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r"[\$,%]", "", regex=True)
                .str.strip()
                .where(df[col].notna(), other=None)
            )
    return df


def _standardize_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Replace common null placeholders with actual NaN."""
    _NULL_PLACEHOLDERS = {"n/a", "na", "null", "none", "-", "--", ".", "nan", "", "n.a.", "n.a"}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].apply(
            lambda x: None if (isinstance(x, str) and x.strip().lower() in _NULL_PLACEHOLDERS) else x
        )
    return df


def _remove_junk_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove junk rows:
    - Grand Total / Subtotal rows (first string column contains 'total', 'subtotal', 'grand total')
    - Repeated header rows (row values match column names)
    """
    if df.empty:
        return df, 0

    row_count_before = len(df)

    # Find first string column
    str_cols = list(df.select_dtypes(include=["object", "string"]).columns)

    if str_cols:
        first_str_col = str_cols[0]
        junk_pattern = re.compile(r"^\s*(grand\s+)?total|subtotal|sub-total\s*$", re.IGNORECASE)
        junk_mask = df[first_str_col].astype(str).str.match(junk_pattern)
        df = df[~junk_mask].reset_index(drop=True)

    # Remove repeated header rows (row where all values equal column names)
    col_names_lower = [str(c).lower() for c in df.columns]
    def _is_header_row(row) -> bool:
        row_vals = [str(v).lower() if pd.notna(v) else "" for v in row]
        matches = sum(1 for a, b in zip(row_vals, col_names_lower) if a == b)
        return matches >= max(len(col_names_lower) * 0.6, 2)

    header_mask = df.apply(_is_header_row, axis=1)
    df = df[~header_mask].reset_index(drop=True)

    return df, row_count_before - len(df)


def _parse_dates_to_iso(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Parse string columns that look like dates to ISO-8601 datetime strings."""
    coercions: Dict[str, str] = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        non_null = df[col].dropna()
        if non_null.empty or len(non_null) < 3:
            continue
        # Quick heuristic: skip if values don't look date-like
        sample = non_null.head(20).astype(str)
        date_like = sample.str.contains(
            r"\d{2,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}\s+\w+\s+\d{4}", regex=True
        ).mean()
        if date_like < 0.5:
            continue
        try:
            parsed = pd.to_datetime(non_null, infer_datetime_format=True, errors="coerce")
            success_rate = parsed.notna().sum() / len(non_null)
            if success_rate >= 0.8:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S").where(df[col].notna(), other=None)
                coercions[col] = "object -> iso8601"
        except Exception:
            continue
    return df, coercions


def cleanse_table(df: pd.DataFrame, table_name: str) -> Tuple[pd.DataFrame, CleanseTableResult]:
    """
    Clean a single table (v4 pipeline). Post-modelling structural repair only.

    Operations (deterministic, order matters):
      1. Drop 100%-null columns
      2. Drop exact duplicate rows
      3. Remove junk rows (Grand Total, repeated headers)
      4. Standardize null placeholders (N/A, -, null, etc. -> NaN)
      5. Strip currency/percent symbols ($, %, ,)
      6. Parse date strings to ISO-8601
      7. Normalize whitespace in string columns
      8. Coerce string-numbers to numeric

    Phase B (LLM semantic mapping) has been moved to Stage 5 — IMPROVE.
    """
    log = logger.bind(table_name=table_name)
    row_count_in = len(df)
    df = df.copy()

    df, null_cols = _drop_null_columns(df)
    if null_cols:
        log.info("null_columns_dropped", table=table_name, cols=null_cols)

    df, dupes = _drop_duplicate_rows(df)
    if dupes:
        log.info("duplicate_rows_dropped", table=table_name, count=dupes)

    df, junk_rows_removed = _remove_junk_rows(df)
    if junk_rows_removed:
        log.info("junk_rows_removed", table=table_name, count=junk_rows_removed)

    df = _standardize_nulls(df)
    df = _strip_currency_symbols(df)

    df, date_coercions = _parse_dates_to_iso(df)
    df = _normalize_whitespace(df)

    df, num_coercions = _coerce_numeric_strings(df)
    coercions = {**date_coercions, **num_coercions}
    if coercions:
        log.info("type_coercions_applied", table=table_name, coercions=coercions)

    result = CleanseTableResult(
        table_name=table_name,
        row_count_in=row_count_in,
        row_count_out=len(df),
        null_cols_dropped=null_cols,
        duplicate_rows_dropped=dupes,
        type_coercions=coercions,
    )
    return df, result


def cleanse_tables(
    tables: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], List[CleanseTableResult]]:
    """
    Clean all included tables independently (5-stage pipeline).
    Returns (dict_of_cleaned_dfs, list_of_per_table_results).
    """
    cleaned: Dict[str, pd.DataFrame] = {}
    results: List[CleanseTableResult] = []
    for tname, tdf in tables.items():
        cdf, cresult = cleanse_table(tdf, tname)
        cleaned[tname] = cdf
        results.append(cresult)
    return cleaned, results


# ---------------------------------------------------------------------------
# Non-destructive propose → apply pattern
# ---------------------------------------------------------------------------


def propose_cleanse(df: pd.DataFrame, table_name: str) -> CleanseProposal:
    """
    Scan a table for data quality issues and return proposed fixes
    *without* modifying the DataFrame. The user reviews and selects
    which fixes to apply.
    """
    fixes: List[CleanseFix] = []
    fix_counter = 0

    def _next_id() -> str:
        nonlocal fix_counter
        fix_counter += 1
        return f"{table_name}_fix_{fix_counter}"

    # 1. Detect fully-null columns
    null_mask = df.isnull().all()
    null_cols = list(df.columns[null_mask])
    if null_cols:
        fixes.append(CleanseFix(
            fix_id=_next_id(),
            fix_type="drop_null_col",
            description=f"Drop {len(null_cols)} column(s) that are 100% null",
            affected_rows=len(df),
            affected_columns=null_cols,
            severity="warning",
            auto_approved=True,
        ))

    # 2. Detect duplicate rows
    dup_mask = df.duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        fixes.append(CleanseFix(
            fix_id=_next_id(),
            fix_type="drop_duplicate_rows",
            description=f"Remove {dup_count} exact duplicate row(s)",
            affected_rows=dup_count,
            affected_columns=[],
            severity="warning" if dup_count < len(df) * 0.1 else "critical",
            auto_approved=dup_count < len(df) * 0.05,
        ))

    # 3. Whitespace normalization
    str_cols = list(df.select_dtypes(include=["object", "string"]).columns)
    ws_cols: List[str] = []
    ws_affected = 0
    for col in str_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        trimmed = non_null.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        changed = (trimmed != non_null.astype(str)).sum()
        if changed > 0:
            ws_cols.append(col)
            ws_affected += int(changed)
    if ws_cols:
        fixes.append(CleanseFix(
            fix_id=_next_id(),
            fix_type="normalize_whitespace",
            description=f"Normalize whitespace in {len(ws_cols)} text column(s) ({ws_affected} cells)",
            affected_rows=ws_affected,
            affected_columns=ws_cols,
            severity="info",
            auto_approved=True,
        ))

    # 4. Type coercions (string columns that look numeric)
    for col in str_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        converted = pd.to_numeric(non_null, errors="coerce")
        success_rate = converted.notna().sum() / len(non_null) if len(non_null) > 0 else 0
        if success_rate >= 0.8:
            failed = int((converted.isna() & non_null.notna()).sum())
            fixes.append(CleanseFix(
                fix_id=_next_id(),
                fix_type="type_coercion",
                description=f"Convert '{col}' from text to numeric ({success_rate:.0%} parseable, {failed} would become null)",
                affected_rows=len(non_null),
                affected_columns=[col],
                severity="info" if failed == 0 else "warning",
                auto_approved=failed == 0,
                details={"target_dtype": "numeric", "success_rate": round(success_rate, 4)},
            ))

    # 5. Standardize null representations (common placeholders -> NaN)
    null_placeholders = {"n/a", "na", "null", "none", "-", "--", ".", "nan", ""}
    for col in str_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        lower_vals = non_null.astype(str).str.strip().str.lower()
        placeholder_mask = lower_vals.isin(null_placeholders)
        count = int(placeholder_mask.sum())
        if count > 0:
            fixes.append(CleanseFix(
                fix_id=_next_id(),
                fix_type="standardize_nulls",
                description=f"Replace {count} null placeholder(s) in '{col}' (e.g. 'N/A', '-') with proper null",
                affected_rows=count,
                affected_columns=[col],
                severity="info",
                auto_approved=True,
            ))

    # 6. Currency / percent symbol detection
    for col in str_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        sample = non_null.head(50).astype(str)
        has_currency = sample.str.contains(r"[\$%,]", regex=True).mean()
        if has_currency >= 0.5:
            fixes.append(CleanseFix(
                fix_id=_next_id(),
                fix_type="strip_currency",
                description=f"Strip currency/percent symbols from '{col}' (${has_currency:.0%} of values affected)",
                affected_rows=int(has_currency * len(non_null)),
                affected_columns=[col],
                severity="info",
                auto_approved=True,
            ))

    # 7. Flag potential total/subtotal rows
    check_rows = min(5, len(df))
    total_row_indices: List[int] = []
    for i in range(len(df) - check_rows, len(df)):
        if i < 0:
            continue
        row = df.iloc[i]
        for v in row:
            if pd.notna(v) and isinstance(v, str):
                if v.strip().lower() in ("total", "grand total", "subtotal", "totals"):
                    total_row_indices.append(i)
                    break
    if total_row_indices:
        fixes.append(CleanseFix(
            fix_id=_next_id(),
            fix_type="remove_total_rows",
            description=f"Remove {len(total_row_indices)} total/subtotal row(s) at bottom of table",
            affected_rows=len(total_row_indices),
            affected_columns=[],
            severity="warning",
            auto_approved=False,
            details={"row_indices": total_row_indices},
        ))

    critical = sum(1 for f in fixes if f.severity == "critical")
    warning = sum(1 for f in fixes if f.severity == "warning")
    info = sum(1 for f in fixes if f.severity == "info")

    return CleanseProposal(
        table_name=table_name,
        proposed_fixes=fixes,
        total_issues=len(fixes),
        critical_count=critical,
        warning_count=warning,
        info_count=info,
    )


def propose_cleanse_tables(
    tables: Dict[str, pd.DataFrame],
) -> Dict[str, CleanseProposal]:
    """Run propose_cleanse on every table. Returns {table_name: proposal}."""
    return {
        tname: propose_cleanse(tdf, tname)
        for tname, tdf in tables.items()
    }


def apply_cleanse(
    df: pd.DataFrame,
    approved_fixes: List[CleanseFix],
) -> Tuple[pd.DataFrame, CleanseTableResult]:
    """
    Apply only the user-approved fixes to a DataFrame.
    Returns (cleaned_df, result_stats).
    """
    df = df.copy()
    row_count_in = len(df)
    null_cols_dropped: List[str] = []
    dupes_dropped = 0
    coercions: Dict[str, str] = {}
    table_name = ""

    for fix in approved_fixes:
        if fix.fix_type == "drop_null_col":
            cols_to_drop = [c for c in fix.affected_columns if c in df.columns]
            df = df.drop(columns=cols_to_drop)
            null_cols_dropped.extend(cols_to_drop)

        elif fix.fix_type == "drop_duplicate_rows":
            before = len(df)
            df = df.drop_duplicates()
            dupes_dropped += before - len(df)

        elif fix.fix_type == "normalize_whitespace":
            for col in fix.affected_columns:
                if col in df.columns and df[col].dtype == object:
                    df[col] = (
                        df[col].astype(str).str.strip()
                        .str.replace(r"\s+", " ", regex=True)
                        .where(df[col].notna(), other=None)
                    )

        elif fix.fix_type == "type_coercion":
            for col in fix.affected_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                    coercions[col] = f"object -> {df[col].dtype}"

        elif fix.fix_type == "standardize_nulls":
            null_placeholders = {"n/a", "na", "null", "none", "-", "--", ".", "nan", ""}
            for col in fix.affected_columns:
                if col in df.columns and df[col].dtype == object:
                    mask = df[col].astype(str).str.strip().str.lower().isin(null_placeholders)
                    df.loc[mask, col] = None

        elif fix.fix_type == "strip_currency":
            for col in fix.affected_columns:
                if col in df.columns and df[col].dtype == object:
                    df[col] = (
                        df[col].astype(str)
                        .str.replace(r"[\$,%]", "", regex=True)
                        .str.strip()
                        .where(df[col].notna(), other=None)
                    )

        elif fix.fix_type == "remove_total_rows":
            indices = fix.details.get("row_indices", [])
            valid_indices = [i for i in indices if 0 <= i < len(df)]
            if valid_indices:
                df = df.drop(index=df.index[valid_indices]).reset_index(drop=True)

    result = CleanseTableResult(
        table_name=table_name,
        row_count_in=row_count_in,
        row_count_out=len(df),
        null_cols_dropped=null_cols_dropped,
        duplicate_rows_dropped=dupes_dropped,
        type_coercions=coercions,
    )
    return df, result


def apply_cleanse_tables(
    tables: Dict[str, pd.DataFrame],
    proposals: Dict[str, CleanseProposal],
    approved_fix_ids: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, pd.DataFrame], List[CleanseTableResult]]:
    """
    Apply approved fixes across all tables.

    Parameters
    ----------
    tables : dict of DataFrames
    proposals : dict of CleanseProposal per table
    approved_fix_ids : optional dict {table_name: [fix_id, ...]}
        If None, auto-approved fixes are applied. If provided, only those
        fix IDs listed are applied.
    """
    cleaned: Dict[str, pd.DataFrame] = {}
    results: List[CleanseTableResult] = []

    for tname, tdf in tables.items():
        proposal = proposals.get(tname)
        if proposal is None:
            cleaned[tname] = tdf
            continue

        if approved_fix_ids is not None and tname in approved_fix_ids:
            ids = set(approved_fix_ids[tname])
            fixes = [f for f in proposal.proposed_fixes if f.fix_id in ids]
        else:
            fixes = [f for f in proposal.proposed_fixes if f.auto_approved]

        cdf, cresult = apply_cleanse(tdf, fixes)
        cresult.table_name = tname
        cleaned[tname] = cdf
        results.append(cresult)

    return cleaned, results
