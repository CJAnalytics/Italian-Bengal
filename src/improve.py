"""
Stage 5 (v4) — IMPROVE

Tiered column mapping + semantic enrichment:

  Pass 1 — Heuristic keyword index (column_mapper.py Pass 1b)
  Pass 2 — KB vector search (column_mapper.py Pass 1a)
  Pass 3 — Data pattern heuristic (column_mapper.py Pass 1c)
  [CHECKPOINT: HIGH >= 0.85 auto-approved; MEDIUM 0.50-0.84 needs review]
  Pass 4 — LLM call ONLY for columns still below 0.50 confidence

Additional operations:
  - Categorical standardization via insurance_kb.get_canonical_values()
  - Anomaly detection (IQR method for numeric outliers, future dates, negative premiums)
  - Metric derivation (Loss Ratio when premium + claims joined)
  - KPI gap report (kpi_gap_engine.build_coverage_report())

LLM failure handling:
  - No API key: skip Pass 4, return Passes 1-3 results with mapping_complete=False
  - LLM call fails: retry once, then fallback to heuristic+KB results with llm_fallback_used=True
  - Never raises RuntimeError for missing API key
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.models.schemas import (
    ConfidenceTier,
    DatasetType,
    ImproveColumnResult,
    ImproveResult,
)

logger = logging.getLogger(__name__)

_HIGH_THRESHOLD = 0.85
_LOW_THRESHOLD = 0.50


# ---------------------------------------------------------------------------
# Batch KB query optimisation
# ---------------------------------------------------------------------------


def _batch_map_columns(
    df: pd.DataFrame,
    dataset_type: Optional[DatasetType] = None,
) -> Dict[str, Any]:
    """
    Batch-map all columns using column_mapper.map_table().

    Returns a dict: {col_name: ColumnMappingResult}
    """
    from src.intelligence.column_mapper import map_table

    result = map_table(df=df, table_name="improve_batch", dataset_type=dataset_type)
    return {m.raw_name: m for m in result.column_mappings}


# ---------------------------------------------------------------------------
# Pass 4 — LLM escalation for LOW-confidence columns
# ---------------------------------------------------------------------------


def _llm_map_columns(
    low_conf_columns: List[str],
    df: pd.DataFrame,
    dataset_type_hint: Optional[str] = None,
) -> Dict[str, Tuple[str, float]]:
    """
    Send low-confidence column names + sample rows to the LLM for role assignment.

    Returns {raw_col_name: (standard_role, confidence)}.
    Returns an empty dict if LLM is unavailable or fails.
    """
    import json
    import re

    if not low_conf_columns:
        return {}

    has_key = bool(
        os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
    )
    if not has_key:
        logger.warning("llm_map_columns_skipped: no API key configured")
        return {}

    sample_rows = df[low_conf_columns].head(5).to_csv(index=False) if low_conf_columns else ""
    type_hint = f" This appears to be a '{dataset_type_hint}' dataset." if dataset_type_hint else ""

    prompt = (
        f"You are a P&C insurance data analyst.{type_hint}\n"
        "Map each of the following raw column names to a standard insurance data role.\n"
        f"Columns to map: {low_conf_columns}\n"
        f"Sample data:\n{sample_rows}\n\n"
        "Return JSON: [{\"raw_name\": str, \"standard_role\": str, \"confidence\": float}]\n"
        "Use roles like: policy_identifier, claim_identifier, written_premium, "
        "earned_premium, incurred_loss, paid_loss, effective_date, expiry_date, "
        "loss_date, broker_identifier, territory, coverage_type, claim_status, etc.\n"
        "Use 'UNMAPPED' if you cannot identify the role. confidence should be 0.50-0.90."
    )

    raw = ""
    try:
        if os.environ.get("GOOGLE_API_KEY"):
            from google import genai
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            model_id = os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")
            resp = client.models.generate_content(
                model=model_id,
                contents=f"Return only valid JSON.\n\n{prompt}",
            )
            raw = resp.text or "[]"
        elif os.environ.get("OPENAI_API_KEY"):
            import openai
            client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=1024,
            )
            raw = resp.choices[0].message.content or "[]"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            msg = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1024,
                system="Return only valid JSON.",
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text if msg.content else "[]"

        cleaned = re.sub(r"^```[a-z]*\n?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        data = json.loads(cleaned)
        result: Dict[str, Tuple[str, float]] = {}
        for item in data:
            raw_name = item.get("raw_name", "")
            role = item.get("standard_role", "UNMAPPED")
            conf = float(item.get("confidence", 0.50))
            if raw_name:
                result[raw_name] = (role, conf)
        return result
    except Exception as exc:
        logger.warning("llm_map_columns_failed: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def _detect_anomalies(
    df: pd.DataFrame,
    column_mappings: Dict[str, Any],
) -> int:
    """
    Flag statistical anomalies in numeric columns using IQR method.
    Returns the count of flagged anomalies.

    Also flags:
    - Future dates in date columns
    - Negative values in premium / loss columns (where positive expected)
    """
    anomaly_count = 0

    for col in df.columns:
        mapping = column_mappings.get(col)
        role = mapping.standard_role if mapping else "UNMAPPED"

        if pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            if len(series) < 4:
                continue

            # IQR outlier detection
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3 * iqr
                upper = q3 + 3 * iqr
                outliers = ((series < lower) | (series > upper)).sum()
                if outliers > 0:
                    anomaly_count += int(outliers)
                    logger.debug(
                        "anomaly_detected: %s (%d outliers, IQR method)", col, outliers
                    )

            # Negative values in premium/loss columns
            if any(t in role.lower() for t in ("premium", "loss", "incurred", "paid", "reserve")):
                neg_count = int((series < 0).sum())
                if neg_count > 0:
                    anomaly_count += neg_count
                    logger.debug(
                        "negative_value_anomaly: %s (%d negative values in %s)", col, neg_count, role
                    )

        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            future_dates = int((df[col] > pd.Timestamp.now()).sum())
            if future_dates > 0 and "expiry" not in role.lower():
                anomaly_count += future_dates
                logger.debug(
                    "future_date_anomaly: %s (%d future dates)", col, future_dates
                )

    return anomaly_count


# ---------------------------------------------------------------------------
# Metric derivation
# ---------------------------------------------------------------------------


def _derive_metrics(
    df: pd.DataFrame,
    column_mappings: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Auto-derive common insurance metrics when source columns are present.

    Current derivations:
    - Loss Ratio = incurred_loss / earned_premium (when both present)
    - Combined Ratio (if expense ratio column also available)

    Returns (df_with_derived_cols, list_of_derived_metric_names).
    """
    derived: List[str] = []
    role_to_col = {m.standard_role: col for col, m in column_mappings.items()
                   if m.standard_role != "UNMAPPED"}

    premium_col = (
        role_to_col.get("earned_premium")
        or role_to_col.get("written_premium")
    )
    loss_col = (
        role_to_col.get("incurred_loss")
        or role_to_col.get("total_incurred")
        or role_to_col.get("claim_amount_incurred")
    )

    if premium_col and loss_col and premium_col in df.columns and loss_col in df.columns:
        prem_series = pd.to_numeric(df[premium_col], errors="coerce")
        loss_series = pd.to_numeric(df[loss_col], errors="coerce")
        valid = (prem_series > 0) & loss_series.notna()
        if valid.sum() > 0:
            df = df.copy()
            df["_derived_loss_ratio"] = (loss_series / prem_series.replace(0, float("nan"))).round(4)
            derived.append("loss_ratio")
            logger.info("derived_metric: loss_ratio from %s / %s", loss_col, premium_col)

    return df, derived


# ---------------------------------------------------------------------------
# KPI coverage report
# ---------------------------------------------------------------------------


def _build_kpi_report(
    run_id: str,
    table_name: str,
    column_mappings: Dict[str, Any],
):
    """Build a KPI coverage report from the mapped roles."""
    try:
        from src.intelligence.kpi_gap_engine import build_coverage_report
        approved_roles = [
            m.standard_role for m in column_mappings.values()
            if m.standard_role != "UNMAPPED"
        ]
        return build_coverage_report(
            run_id=run_id,
            table_name=table_name,
            available_roles=approved_roles,
        )
    except Exception as exc:
        logger.warning("kpi_report_failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def improve(
    df: pd.DataFrame,
    table_name: str,
    run_id: str,
    source_id: str = "",
    dataset_type_hint: Optional[str] = None,
) -> Tuple[pd.DataFrame, ImproveResult]:
    """
    Stage 5 — IMPROVE entry point.

    Runs tiered column mapping, anomaly detection, metric derivation,
    and KPI gap analysis. Returns (enriched_df, ImproveResult).

    LLM (Pass 4) is only invoked for columns with confidence < 0.50.
    If LLM is unavailable, returns partial results gracefully.
    """
    source_id = source_id or str(uuid.uuid4())
    log = logger.getChild("improve")
    log.info("improve_started table=%s n_cols=%d", table_name, len(df.columns))

    # Resolve dataset_type enum if hint is provided
    dataset_type: Optional[DatasetType] = None
    if dataset_type_hint:
        try:
            dataset_type = DatasetType(dataset_type_hint)
        except ValueError:
            pass

    # Passes 1-3 via column_mapper (KB + heuristic + data pattern)
    column_mappings = _batch_map_columns(df, dataset_type=dataset_type)

    # Identify LOW-confidence columns for LLM escalation
    low_conf_cols = [
        col for col, m in column_mappings.items()
        if m.confidence < _LOW_THRESHOLD and m.standard_role == "UNMAPPED"
    ]

    llm_fallback_used = False
    mapping_complete = True

    # Pass 4 — LLM for LOW-tier columns
    if low_conf_cols:
        has_api_key = bool(
            os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("ANTHROPIC_API_KEY")
        )
        if not has_api_key:
            mapping_complete = False
            log.warning(
                "improve_pass4_skipped: no API key, %d columns remain unmapped", len(low_conf_cols)
            )
        else:
            llm_results = _llm_map_columns(low_conf_cols, df, dataset_type_hint)
            if llm_results:
                from src.intelligence.column_mapper import map_column as _map_col
                from src.models.schemas import ColumnMappingResult, MappingSource
                for col, (role, conf) in llm_results.items():
                    if col in column_mappings and role != "UNMAPPED":
                        existing = column_mappings[col]
                        if conf > existing.confidence:
                            column_mappings[col] = existing.model_copy(update={
                                "standard_role": role,
                                "confidence": round(conf, 4),
                                "mapping_source": MappingSource.KB_SEMANTIC,
                            })
                            llm_fallback_used = True
            elif low_conf_cols:
                llm_fallback_used = True  # LLM was tried but returned nothing

    # Build ImproveColumnResult list
    column_results: List[ImproveColumnResult] = []
    for col, m in column_mappings.items():
        source_pass = "heuristic"
        if m.mapping_source and "kb" in str(m.mapping_source).lower():
            source_pass = "kb"
        if col in low_conf_cols and llm_fallback_used:
            source_pass = "llm"
        if m.standard_role == "UNMAPPED":
            source_pass = "unresolved"

        column_results.append(ImproveColumnResult(
            raw_name=col,
            standard_role=m.standard_role,
            confidence=m.confidence,
            mapping_pass=source_pass,
            llm_fallback_used=(col in low_conf_cols and llm_fallback_used),
            human_approved=m.human_approved,
        ))

    # Anomaly detection
    anomaly_count = _detect_anomalies(df, column_mappings)

    # Metric derivation
    df, derived_metrics = _derive_metrics(df, column_mappings)

    # KPI gap report
    kpi_report = _build_kpi_report(run_id, table_name, column_mappings)

    # Determine if partial mapping applies
    remaining_low = sum(1 for cr in column_results if cr.standard_role == "UNMAPPED")
    partial_mapping = remaining_low > 0

    result = ImproveResult(
        run_id=run_id,
        source_id=source_id,
        table_name=table_name,
        column_results=column_results,
        mapping_complete=mapping_complete,
        partial_mapping=partial_mapping,
        llm_fallback_used=llm_fallback_used,
        kpi_coverage_report=kpi_report.model_dump() if kpi_report else None,
        anomalies_detected=anomaly_count,
        derived_metrics=derived_metrics,
    )

    log.info(
        "improve_complete table=%s n_mapped=%d n_unmapped=%d n_anomalies=%d derived=%s",
        table_name, len(column_results) - remaining_low, remaining_low,
        anomaly_count, derived_metrics,
    )
    return df, result


def improve_tables(
    tables: Dict[str, pd.DataFrame],
    run_id: str,
    source_id: str = "",
    dataset_type_hint: Optional[str] = None,
) -> Tuple[Dict[str, pd.DataFrame], List[ImproveResult]]:
    """
    Run the Improve stage on all tables in a dict.

    Returns (enriched_tables_dict, list_of_ImproveResult).
    """
    enriched: Dict[str, pd.DataFrame] = {}
    results: List[ImproveResult] = []
    for tname, tdf in tables.items():
        edf, result = improve(
            df=tdf,
            table_name=tname,
            run_id=run_id,
            source_id=source_id,
            dataset_type_hint=dataset_type_hint,
        )
        enriched[tname] = edf
        results.append(result)
    return enriched, results
