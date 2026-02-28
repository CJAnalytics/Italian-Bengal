"""
Stage 4 — RESHAPE & VALIDATE

Responsibilities:
  1. Detect table structures — key columns, attribute columns, value/measure
     columns, temporal columns per table.
  2. Propose per-table reshape plans (melt wide tables, flatten multi-level
     headers) — tables stay separate, no cross-table merge.
  3. Execute reshape per table individually.
  4. Tag every column as dimension or measure.
  5. Validate inter-table consistency (shared measure data types must match).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
import structlog

from src.models.schemas import (
    ColumnTag,
    ConsistencyIssue,
    MergeProposal,
    MergeResult,
    ShapeType,
    TableAnalysisResult,
    TableReshapePlan,
    TableStructure,
    TableVerdict,
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Period-token helpers (moved from cleanser)
# ---------------------------------------------------------------------------

_MONTH_ABBREVS = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
}
_QUARTER_ABBREVS = {"q1", "q2", "q3", "q4"}
_PERIOD_TOKENS = _MONTH_ABBREVS | _QUARTER_ABBREVS
_YEAR_MONTH_RE = re.compile(r"((?:19|20)\d{2}[_\-]\d{2})", re.IGNORECASE)


def _extract_period_token(col_name: str) -> Optional[str]:
    lower = col_name.lower()
    ym = _YEAR_MONTH_RE.search(lower)
    if ym:
        return ym.group(1)
    parts = re.split(r"[_\-\s]", lower)
    for part in parts:
        if part in _PERIOD_TOKENS:
            return part
    return None


def _extract_attribute_token(col_name: str) -> str:
    lower = col_name.lower()
    cleaned = _YEAR_MONTH_RE.sub("", lower)
    parts = re.split(r"[_\-\s]", cleaned)
    kept = [p for p in parts if p and p not in _PERIOD_TOKENS]
    return "_".join(kept) or col_name.lower()


def _has_repeating_period_pattern(columns: List[str]) -> bool:
    month_hits = quarter_hits = ym_hits = 0
    for col in columns:
        lower = col.lower()
        parts = re.split(r"[_\-\s]", lower)
        if any(p in _MONTH_ABBREVS for p in parts):
            month_hits += 1
        if any(p in _QUARTER_ABBREVS for p in parts):
            quarter_hits += 1
        if _YEAR_MONTH_RE.search(lower):
            ym_hits += 1
    return month_hits >= 2 or quarter_hits >= 2 or ym_hits >= 2


# ---------------------------------------------------------------------------
# Structure detection
# ---------------------------------------------------------------------------

_KEY_PATTERNS = {"_id", "policy", "claim", "entity", "account", "contract"}


def detect_structure(
    tables: Dict[str, pd.DataFrame],
    analysis_results: Optional[Dict[str, TableAnalysisResult]] = None,
) -> Dict[str, TableStructure]:
    """Examine all cleansed tables — identify column roles and structural patterns."""
    structures: Dict[str, TableStructure] = {}

    for table_name, df in tables.items():
        ar = (analysis_results or {}).get(table_name)
        numeric_cols = list(df.select_dtypes(include="number").columns)
        non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

        temporal_cols = [c for c in df.columns if _extract_period_token(c)]

        key_cols: List[str] = []
        if ar and ar.key_columns:
            key_cols = ar.key_columns[:]
        else:
            for col in non_numeric_cols:
                lower = col.lower()
                if any(k in lower for k in _KEY_PATTERNS):
                    key_cols.append(col)

        shape = ShapeType.LONG_FORM
        if ar:
            shape = ar.shape_type
        elif (
            len(temporal_cols) >= 2
            and len(numeric_cols) / max(len(df.columns), 1) > 0.6
            and _has_repeating_period_pattern(list(df.columns))
        ):
            shape = ShapeType.WIDE_PIVOTED

        if shape == ShapeType.WIDE_PIVOTED:
            value_cols = temporal_cols if temporal_cols else numeric_cols
        else:
            value_cols = numeric_cols

        attribute_cols = [
            c for c in df.columns
            if c not in key_cols and c not in value_cols and c not in temporal_cols
        ]

        structures[table_name] = TableStructure(
            table_name=table_name,
            key_columns=key_cols,
            attribute_columns=attribute_cols,
            value_columns=value_cols,
            temporal_columns=temporal_cols,
            shape_type=shape,
            row_count=len(df),
            col_count=len(df.columns),
        )

    return structures


# ---------------------------------------------------------------------------
# Column tagging
# ---------------------------------------------------------------------------


def tag_columns(
    df: pd.DataFrame,
    table_name: str,
    analysis: Optional[TableAnalysisResult] = None,
) -> Dict[str, str]:
    """
    Tag every column as dimension, measure, temporal, or key.

    Uses analysis results when available, falls back to heuristics.
    """
    if analysis and analysis.column_tags:
        return dict(analysis.column_tags)

    tags: Dict[str, str] = {}
    key_cols = set(analysis.key_columns) if analysis else set()
    temporal_cols = set(analysis.temporal_columns) if analysis else set()

    for col in df.columns:
        if col in key_cols:
            tags[col] = ColumnTag.KEY.value
        elif col in temporal_cols:
            tags[col] = ColumnTag.TEMPORAL.value
        elif pd.api.types.is_numeric_dtype(df[col]):
            tags[col] = ColumnTag.MEASURE.value
        else:
            tags[col] = ColumnTag.DIMENSION.value

    return tags


# ---------------------------------------------------------------------------
# Inter-table consistency validation
# ---------------------------------------------------------------------------


def validate_consistency(
    tables: Dict[str, pd.DataFrame],
    tags_per_table: Dict[str, Dict[str, str]],
) -> List[ConsistencyIssue]:
    """
    Check that shared measure column names have consistent data types
    across tables. Returns a list of non-blocking issues.
    """
    issues: List[ConsistencyIssue] = []
    issue_counter = 0

    measure_dtypes: Dict[str, Dict[str, str]] = {}
    for tname, tags in tags_per_table.items():
        df = tables.get(tname)
        if df is None:
            continue
        for col, role in tags.items():
            if role == ColumnTag.MEASURE.value and col in df.columns:
                measure_dtypes.setdefault(col, {})[tname] = str(df[col].dtype)

    for col, table_dtypes in measure_dtypes.items():
        if len(table_dtypes) < 2:
            continue
        unique_dtypes = set(table_dtypes.values())
        if len(unique_dtypes) > 1:
            issue_counter += 1
            detail_parts = [f"{t}: {d}" for t, d in table_dtypes.items()]
            issues.append(ConsistencyIssue(
                issue_id=f"consistency_{issue_counter}",
                description=(
                    f"Measure '{col}' has inconsistent types across tables: "
                    + ", ".join(detail_parts)
                ),
                tables_involved=list(table_dtypes.keys()),
                measure_name=col,
                severity="warning",
            ))

    return issues


# ---------------------------------------------------------------------------
# Reshape proposal (tables stay separate)
# ---------------------------------------------------------------------------


def propose_merge(
    tables: Dict[str, pd.DataFrame],
    structures: Dict[str, TableStructure],
    run_id: str = "",
    source_id: str = "",
) -> MergeProposal:
    """Build per-table reshape plans. Tables are never concatenated."""
    table_plans: List[TableReshapePlan] = []
    all_columns: set = set()

    for table_name, struct in structures.items():
        df = tables[table_name]
        needs_melt = (
            struct.shape_type == ShapeType.WIDE_PIVOTED
            and len(struct.temporal_columns) >= 2
        )

        if needs_melt:
            id_vars = [c for c in df.columns if c not in struct.temporal_columns]
            value_vars = struct.temporal_columns
            target_cols = id_vars + ["attribute", "measure", "period"]
        else:
            id_vars = []
            value_vars = []
            target_cols = list(df.columns)

        all_columns.update(target_cols)

        table_plans.append(TableReshapePlan(
            table_name=table_name,
            needs_melt=needs_melt,
            id_vars=id_vars,
            value_vars=value_vars,
            target_columns=target_cols,
            row_count=len(df),
        ))

    rationale_parts = []
    melt_count = sum(1 for p in table_plans if p.needs_melt)
    if melt_count:
        rationale_parts.append(f"{melt_count} table(s) will be melted from wide to long form")
    rationale_parts.append(f"{len(table_plans)} table(s) reshaped independently (no cross-table merge)")

    return MergeProposal(
        run_id=run_id,
        source_id=source_id,
        table_plans=table_plans,
        target_schema=sorted(all_columns),
        rationale="; ".join(rationale_parts),
    )


# ---------------------------------------------------------------------------
# Reshape execution (per-table, no concat)
# ---------------------------------------------------------------------------


def execute_reshape(
    tables: Dict[str, pd.DataFrame],
    proposal: MergeProposal,
    analysis_results: Optional[Dict[str, TableAnalysisResult]] = None,
) -> Tuple[Dict[str, pd.DataFrame], MergeResult]:
    """
    Apply reshape per table. Each table stays independent.
    Also tags columns and validates inter-table consistency.
    """
    log = logger.bind(run_id=proposal.run_id, source_id=proposal.source_id)
    log.info("reshape_started", table_count=len(tables))

    reshaped: Dict[str, pd.DataFrame] = {}
    rows_per_table: Dict[str, int] = {}
    tags_per_table: Dict[str, Dict[str, str]] = {}

    for plan in proposal.table_plans:
        df = tables.get(plan.table_name)
        if df is None:
            log.warning("reshape_table_missing", table_name=plan.table_name)
            continue

        if plan.needs_melt and plan.value_vars:
            id_vars = plan.id_vars or [
                c for c in df.columns if c not in plan.value_vars
            ]

            if not id_vars:
                df = df.copy()
                df["_row_id"] = range(len(df))
                id_vars = ["_row_id"]

            melted = df.melt(
                id_vars=id_vars,
                value_vars=plan.value_vars,
                var_name="_col_name",
                value_name="measure",
            )
            melted["period"] = melted["_col_name"].apply(_extract_period_token)
            melted["attribute"] = melted["_col_name"].apply(_extract_attribute_token)
            melted.drop(columns=["_col_name"], inplace=True)

            key_cols = [c for c in id_vars if c != "_row_id"]
            if key_cols and key_cols[0] in melted.columns:
                melted.rename(columns={key_cols[0]: "entity_id"}, inplace=True)

            df = melted
            log.info("table_melted", table_name=plan.table_name, rows=len(df))

        ar = (analysis_results or {}).get(plan.table_name)
        col_tags = tag_columns(df, plan.table_name, ar)

        reshaped[plan.table_name] = df
        rows_per_table[plan.table_name] = len(df)
        tags_per_table[plan.table_name] = col_tags

    consistency_issues = validate_consistency(reshaped, tags_per_table)
    if consistency_issues:
        log.warning("consistency_issues_found", count=len(consistency_issues))

    result = MergeResult(
        run_id=proposal.run_id,
        source_id=proposal.source_id,
        tables_reshaped=len(reshaped),
        rows_per_table=rows_per_table,
        column_tags_per_table=tags_per_table,
        consistency_issues=consistency_issues,
    )

    log.info("reshape_complete", tables_reshaped=len(reshaped))
    return reshaped, result


def execute_merge(
    tables: Dict[str, pd.DataFrame],
    proposal: MergeProposal,
    analysis_results: Optional[Dict[str, TableAnalysisResult]] = None,
) -> Tuple[Dict[str, pd.DataFrame], MergeResult]:
    """Alias for execute_reshape — kept for backward compatibility."""
    return execute_reshape(tables, proposal, analysis_results)
