"""
Stage 3 (v4) — MODELLING (Cross-table joins)

Generates and applies cross-table join suggestions using a grain-aware approach:

  Pass 0 — Classify each table's grain and dataset type from analysis metadata
  Pass 1 — Grain-aware exact column name match
  Pass 2 — Attributional join suggestions for aggregate tables
  Pass 3 — KB role alias match via column_mapper (only when Pass 1 found nothing)
  Pass 4 — Join safety validation (estimate row explosion; flag high_risk)
  Pass 5 — LLM escalation (only when zero suggestions found AND >1 table)

Join logic follows insurance data grain hierarchy:
  aggregate > policy > object > coverage > transaction
  Joins happen at the coarsest shared grain level.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.models.schemas import (
    JoinSuggestion,
    ModellingProposal,
    ModellingResult,
)

logger = logging.getLogger(__name__)

_CARTESIAN_RISK_MULTIPLIER = 10.0
_MAX_SUGGESTIONS_PER_PAIR = 2

# Grain hierarchy: lower rank = coarser (less detailed).
# Joins should happen at the coarsest shared grain level.
_GRAIN_RANK = {
    "aggregate": 0,
    "policy": 1,
    "object": 2,
    "coverage": 3,
    "transaction": 4,
    "unknown": 99,
}

# Column name patterns that identify grain-level key columns.
_GRAIN_KEY_PATTERNS = {
    "policy": [
        "policy_number", "policy_no", "policy_id", "pol_no", "pol_number",
        "policy_num", "policynumber", "policy_ref",
    ],
    "object": [
        "location_id", "location_number", "loc_id", "loc_no", "loc_number",
        "item_number", "item_id", "object_id", "risk_id", "unit_id",
        "vehicle_id", "building_id", "schedule_number",
    ],
    "coverage": [
        "coverage_id", "coverage_code", "cov_id", "cov_code", "coverage_type",
        "peril", "peril_code", "subline", "sub_line",
    ],
    "transaction": [
        "transaction_id", "trans_id", "txn_id", "claim_number", "claim_no",
        "claim_id", "loss_id", "occurrence_id", "occ_number",
    ],
}

# Dimension columns suitable for attributional joins on aggregate tables.
_DIMENSION_PATTERNS = [
    "lob", "line_of_business", "business_line", "product",
    "state", "province", "territory", "region", "country",
    "year", "accident_year", "policy_year", "underwriting_year",
    "effective_year", "calendar_year", "ay", "uy", "cy",
    "month", "quarter",
    "class", "class_code", "occupation", "sic_code",
    "program", "segment", "branch", "department",
    "currency", "ccy",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", name.strip().lower()).strip("_")


def _dtype_compatible(left_dtype, right_dtype) -> bool:
    left_is_num = pd.api.types.is_numeric_dtype(left_dtype)
    right_is_num = pd.api.types.is_numeric_dtype(right_dtype)
    left_is_str = not left_is_num
    right_is_str = not right_is_num
    return (left_is_num and right_is_num) or (left_is_str and right_is_str)


def _estimate_join_size(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: str,
    right_key: str,
) -> float:
    if left_key not in left_df.columns or right_key not in right_df.columns:
        return 1.0
    left_vals = set(left_df[left_key].dropna().astype(str))
    right_series = right_df[right_key].dropna().astype(str)
    if not left_vals:
        return 1.0
    right_counts = right_series.value_counts()
    total_matches = sum(right_counts.get(v, 0) for v in left_vals)
    avg_matches = total_matches / len(left_vals)
    return max(avg_matches, 1.0)


def _get_table_grain(table_name: str, table_metadata: Optional[Dict[str, dict]]) -> str:
    """Resolve grain for a table from analysis metadata or user overrides."""
    if not table_metadata:
        return "unknown"
    meta = table_metadata.get(table_name, {})
    return meta.get("grain", "unknown")


def _get_table_type(table_name: str, table_metadata: Optional[Dict[str, dict]]) -> str:
    if not table_metadata:
        return "unknown"
    meta = table_metadata.get(table_name, {})
    dt = meta.get("dataset_type", "unknown")
    if isinstance(dt, list):
        return dt[0] if dt else "unknown"
    return dt


def _coarsest_grain(grain_a: str, grain_b: str) -> str:
    """Return the coarser (less detailed) of two grains."""
    rank_a = _GRAIN_RANK.get(grain_a, 99)
    rank_b = _GRAIN_RANK.get(grain_b, 99)
    return grain_a if rank_a <= rank_b else grain_b


def _is_grain_key_column(norm_col: str, grain_level: str) -> bool:
    """Check if a normalised column name is a key column at the given grain level."""
    patterns = _GRAIN_KEY_PATTERNS.get(grain_level, [])
    for p in patterns:
        if _normalise(p) == norm_col or norm_col.startswith(_normalise(p)):
            return True
    return False


def _is_dimension_column(norm_col: str) -> bool:
    for p in _DIMENSION_PATTERNS:
        if _normalise(p) == norm_col or norm_col.startswith(_normalise(p)):
            return True
    return False


def _get_joinable_grain_keys(grain_a: str, grain_b: str) -> List[str]:
    """
    Given two table grains, return the grain level(s) whose key columns
    should be used for joining.

    Rules:
    - Join at the coarsest shared grain.
    - If both are at the same grain, join on that grain's keys
      (and parent grain keys if applicable).
    - Aggregate tables use dimension/attributional joins instead.
    """
    if grain_a == "aggregate" or grain_b == "aggregate":
        return ["aggregate"]

    rank_a = _GRAIN_RANK.get(grain_a, 99)
    rank_b = _GRAIN_RANK.get(grain_b, 99)

    if rank_a == 99 or rank_b == 99:
        return []

    # Join at the coarsest grain
    coarsest = grain_a if rank_a <= rank_b else grain_b
    grains = [coarsest]

    # If both tables are at the same grain level, also include parent grain keys.
    # E.g. two object-grain tables should join on policy + object.
    if grain_a == grain_b:
        grain_order = ["policy", "object", "coverage", "transaction"]
        idx = grain_order.index(grain_a) if grain_a in grain_order else -1
        if idx > 0:
            for parent in grain_order[:idx]:
                if parent not in grains:
                    grains.insert(0, parent)

    return grains


# ---------------------------------------------------------------------------
# Pass 1: Grain-aware exact column name matching
# ---------------------------------------------------------------------------


def _exact_name_suggestions(
    table_names: List[str],
    tables: Dict[str, pd.DataFrame],
    table_metadata: Optional[Dict[str, dict]] = None,
) -> List[JoinSuggestion]:
    """Find columns shared between tables, filtered by grain appropriateness.

    When grain metadata is available, only suggest join keys that correspond
    to the appropriate grain level for the table pair.
    """
    suggestions: List[JoinSuggestion] = []
    checked: set = set()

    for i, left_name in enumerate(table_names):
        for right_name in table_names[i + 1:]:
            left_df = tables[left_name]
            right_df = tables[right_name]

            left_grain = _get_table_grain(left_name, table_metadata)
            right_grain = _get_table_grain(right_name, table_metadata)

            # Skip if both are aggregate — use attributional joins instead
            if left_grain == "aggregate" and right_grain == "aggregate":
                continue

            joinable_grains = _get_joinable_grain_keys(left_grain, right_grain)

            left_norm = {_normalise(c): c for c in left_df.columns}
            right_norm = {_normalise(c): c for c in right_df.columns}

            common = set(left_norm.keys()) & set(right_norm.keys())
            pair_count = 0
            for norm_col in sorted(common):
                if pair_count >= _MAX_SUGGESTIONS_PER_PAIR:
                    break
                lc = left_norm[norm_col]
                rc = right_norm[norm_col]
                key = (left_name, right_name, norm_col)
                if key in checked:
                    continue
                checked.add(key)

                if not _dtype_compatible(left_df[lc].dtype, right_df[rc].dtype):
                    continue

                # If we have grain info, only accept columns that are keys
                # at the joinable grain level
                if joinable_grains and left_grain != "unknown" and right_grain != "unknown":
                    is_grain_key = any(
                        _is_grain_key_column(norm_col, g) for g in joinable_grains
                    )
                    if not is_grain_key:
                        continue

                suggestions.append(JoinSuggestion(
                    left_table=left_name,
                    right_table=right_name,
                    left_key=lc,
                    right_key=rc,
                    join_type="left",
                    confidence=0.95,
                    source="exact_match",
                ))
                pair_count += 1

    return suggestions


# ---------------------------------------------------------------------------
# Pass 2: Attributional join suggestions for aggregate tables
# ---------------------------------------------------------------------------


def _attributional_join_suggestions(
    table_names: List[str],
    tables: Dict[str, pd.DataFrame],
    table_metadata: Optional[Dict[str, dict]] = None,
) -> List[JoinSuggestion]:
    """Suggest joins between aggregate tables using shared dimension columns."""
    suggestions: List[JoinSuggestion] = []

    aggregate_tables = [
        t for t in table_names
        if _get_table_grain(t, table_metadata) == "aggregate"
    ]

    if len(aggregate_tables) < 2:
        return []

    checked: set = set()
    for i, left_name in enumerate(aggregate_tables):
        for right_name in aggregate_tables[i + 1:]:
            left_df = tables[left_name]
            right_df = tables[right_name]

            left_norm = {_normalise(c): c for c in left_df.columns}
            right_norm = {_normalise(c): c for c in right_df.columns}

            common = set(left_norm.keys()) & set(right_norm.keys())
            pair_count = 0

            for norm_col in sorted(common):
                if pair_count >= _MAX_SUGGESTIONS_PER_PAIR:
                    break
                if not _is_dimension_column(norm_col):
                    continue

                lc = left_norm[norm_col]
                rc = right_norm[norm_col]
                key = (left_name, right_name, norm_col)
                if key in checked:
                    continue
                checked.add(key)

                if not _dtype_compatible(left_df[lc].dtype, right_df[rc].dtype):
                    continue

                suggestions.append(JoinSuggestion(
                    left_table=left_name,
                    right_table=right_name,
                    left_key=lc,
                    right_key=rc,
                    join_type="left",
                    confidence=0.85,
                    source="attributional",
                ))
                pair_count += 1

    return suggestions


# ---------------------------------------------------------------------------
# Pass 3: KB role alias matching
# ---------------------------------------------------------------------------


def _role_alias_suggestions(
    table_names: List[str],
    tables: Dict[str, pd.DataFrame],
) -> List[JoinSuggestion]:
    """
    Use column_mapper to assign standard roles, then suggest joins between tables
    where different column names map to the same standard role.
    """
    try:
        from src.intelligence.column_mapper import map_column
    except ImportError:
        return []

    role_index: Dict[str, List[Tuple[str, str, float]]] = {}

    for tname in table_names:
        df = tables[tname]
        for col in df.columns:
            try:
                result = map_column(raw_name=col, df=df)
                role = result.standard_role
                conf = result.confidence
                if role == "UNMAPPED" or conf < 0.50:
                    continue
                if role not in role_index:
                    role_index[role] = []
                role_index[role].append((tname, col, conf))
            except Exception:
                continue

    suggestions: List[JoinSuggestion] = []
    for role, candidates in role_index.items():
        if len(candidates) < 2:
            continue
        seen: set = set()
        for i, (lt, lc, lconf) in enumerate(candidates):
            for (rt, rc, rconf) in candidates[i + 1:]:
                if lt == rt:
                    continue
                pair_key = (min(lt, rt), max(lt, rt), role)
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                left_df = tables[lt]
                right_df = tables[rt]
                if lc not in left_df.columns or rc not in right_df.columns:
                    continue
                if not _dtype_compatible(left_df[lc].dtype, right_df[rc].dtype):
                    continue

                composite_conf = round(min(lconf, rconf) * 0.90, 4)
                suggestions.append(JoinSuggestion(
                    left_table=lt,
                    right_table=rt,
                    left_key=lc,
                    right_key=rc,
                    join_type="left",
                    confidence=composite_conf,
                    source="role_match",
                ))

    return suggestions


# ---------------------------------------------------------------------------
# Pass 4: Join safety validation
# ---------------------------------------------------------------------------


def _validate_safety(
    suggestions: List[JoinSuggestion],
    tables: Dict[str, pd.DataFrame],
) -> List[JoinSuggestion]:
    safe: List[JoinSuggestion] = []
    for s in suggestions:
        left_df = tables.get(s.left_table)
        right_df = tables.get(s.right_table)
        if left_df is None or right_df is None:
            safe.append(s)
            continue

        multiplier = _estimate_join_size(left_df, right_df, s.left_key, s.right_key)
        if multiplier > _CARTESIAN_RISK_MULTIPLIER:
            s = s.model_copy(update={"risk_flag": "cartesian_risk"})
        elif right_df[s.right_key].nunique() / max(len(right_df), 1) > 0.95:
            s = s.model_copy(update={"risk_flag": "high_cardinality"})

        safe.append(s)
    return safe


# ---------------------------------------------------------------------------
# Pass 5 (optional): LLM escalation
# ---------------------------------------------------------------------------


def _llm_join_suggestions(
    table_names: List[str],
    tables: Dict[str, pd.DataFrame],
    table_metadata: Optional[Dict[str, dict]] = None,
) -> List[JoinSuggestion]:
    """
    Send column names + sample rows + grain/type context to LLM for join key
    identification. Only called when Passes 1-3 produce zero suggestions.
    """
    import json

    has_key = bool(
        os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
    )
    if not has_key:
        logger.warning("llm_join_suggestions_skipped: no API key configured")
        return []

    summaries = []
    for tname in table_names:
        df = tables[tname]
        grain = _get_table_grain(tname, table_metadata)
        dtype = _get_table_type(tname, table_metadata)
        sample = df.head(3).to_csv(index=False)
        summaries.append(
            f"Table '{tname}' (dataset_type={dtype}, grain={grain}):\n"
            f"Columns: {list(df.columns)}\nSample:\n{sample}"
        )
    prompt = (
        "You are analyzing P&C insurance data tables to identify join keys.\n"
        "Rules:\n"
        "- Grain hierarchy (coarsest to finest): aggregate > policy > object > coverage > transaction\n"
        "- Joins should be on the coarsest shared grain level\n"
        "- Aggregate tables should join on shared dimension columns (LOB, state, year, etc.)\n"
        "- If a policy-grain and object-grain table exist, join on policy keys\n"
        "- It is OK to return [] if no sensible join exists\n\n"
        + "\n\n".join(summaries)
        + '\n\nReturn JSON: [{"left_table": str, "right_table": str, '
        '"left_key": str, "right_key": str, "join_type": "left", '
        '"confidence": float, "rationale": str}]'
        "\nReturn [] if no join makes sense."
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

        import re as _re
        cleaned = _re.sub(r"^```[a-z]*\n?|```$", "", raw.strip(), flags=_re.MULTILINE).strip()
        data = json.loads(cleaned)
        results: List[JoinSuggestion] = []
        for item in data:
            results.append(JoinSuggestion(
                left_table=item.get("left_table", ""),
                right_table=item.get("right_table", ""),
                left_key=item.get("left_key", ""),
                right_key=item.get("right_key", ""),
                join_type=item.get("join_type", "left"),
                confidence=float(item.get("confidence", 0.50)),
                source="llm",
            ))
        return results
    except Exception as exc:
        logger.warning("llm_join_suggestions_failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def propose_joins(
    run_id: str,
    tables: Dict[str, pd.DataFrame],
    source_id: str = "",
    table_metadata: Optional[Dict[str, dict]] = None,
) -> ModellingProposal:
    """
    Generate cross-table join suggestions using grain-aware logic.

    table_metadata: per-table dict with {dataset_type, grain} from the analysis stage.
    """
    source_id = source_id or str(uuid.uuid4())
    table_names = list(tables.keys())

    if len(table_names) < 2:
        return ModellingProposal(
            run_id=run_id,
            source_id=source_id,
            join_suggestions=[],
            rationale="Single table — modelling stage skipped.",
        )

    # Pass 1: Grain-aware exact name matching
    suggestions = _exact_name_suggestions(table_names, tables, table_metadata)

    # Pass 2: Attributional joins for aggregate tables
    attr_suggestions = _attributional_join_suggestions(table_names, tables, table_metadata)
    existing_pairs = {(s.left_table, s.right_table) for s in suggestions}
    for a in attr_suggestions:
        if (a.left_table, a.right_table) not in existing_pairs:
            suggestions.append(a)
            existing_pairs.add((a.left_table, a.right_table))

    # Pass 3: KB role alias matching — SKIP when earlier passes already found suggestions
    if not suggestions:
        role_suggestions = _role_alias_suggestions(table_names, tables)
        for rs in role_suggestions:
            key = (rs.left_table, rs.right_table, rs.left_key, rs.right_key)
            if key not in {(s.left_table, s.right_table, s.left_key, s.right_key) for s in suggestions}:
                suggestions.append(rs)

    # Pass 4: Safety validation
    suggestions = _validate_safety(suggestions, tables)

    # Pass 5: LLM escalation (only when zero suggestions found)
    if not suggestions:
        llm_suggestions = _llm_join_suggestions(table_names, tables, table_metadata)
        llm_suggestions = _validate_safety(llm_suggestions, tables)
        suggestions.extend(llm_suggestions)

    suggestions.sort(key=lambda s: s.confidence, reverse=True)

    rationale_parts = [f"Analysed {len(table_names)} tables."]

    # Include grain context in rationale
    if table_metadata:
        grain_summary = []
        for t in table_names:
            g = _get_table_grain(t, table_metadata)
            dt = _get_table_type(t, table_metadata)
            grain_summary.append(f"{t}({dt}/{g})")
        rationale_parts.append(f"Table grains: {', '.join(grain_summary)}.")

    if suggestions:
        sources = set(s.source for s in suggestions)
        rationale_parts.append(
            f"Found {len(suggestions)} join suggestion(s) via: {', '.join(sorted(sources))}."
        )
        high_risk = [s for s in suggestions if s.risk_flag]
        if high_risk:
            rationale_parts.append(
                f"{len(high_risk)} suggestion(s) flagged as high-risk (require explicit approval)."
            )
    else:
        rationale_parts.append("No join suggestions found. Tables will be processed independently.")

    return ModellingProposal(
        run_id=run_id,
        source_id=source_id,
        join_suggestions=suggestions,
        rationale=" ".join(rationale_parts),
    )


def apply_joins(
    run_id: str,
    source_id: str,
    tables: Dict[str, pd.DataFrame],
    joins: List[JoinSuggestion],
) -> Tuple[ModellingResult, Dict[str, pd.DataFrame]]:
    """
    Apply confirmed joins and return (ModellingResult, updated_tables_dict).

    When joins is empty, tables are returned unchanged (skip modelling).
    """
    if not joins or len(tables) <= 1:
        first_name = next(iter(tables)) if tables else ""
        first_df = tables.get(first_name, pd.DataFrame())
        return ModellingResult(
            run_id=run_id,
            source_id=source_id,
            joins_applied=[],
            merged_table_name=first_name,
            row_count=len(first_df),
            col_count=len(first_df.columns),
            row_count_before_join=len(first_df),
            skipped=True,
        ), tables

    merged_tables = dict(tables)
    row_count_before = sum(len(df) for df in tables.values())
    joins_applied: List[JoinSuggestion] = []
    last_merged_name = ""

    for join in joins:
        left_name = join.left_table
        right_name = join.right_table

        left_df = merged_tables.get(left_name)
        right_df = merged_tables.get(right_name)

        if left_df is None or right_df is None:
            logger.warning(
                "apply_joins: skipping join %s.%s -> %s.%s (table not found)",
                left_name, join.left_key, right_name, join.right_key,
            )
            continue

        if join.left_key not in left_df.columns or join.right_key not in right_df.columns:
            logger.warning(
                "apply_joins: skipping join — key column missing (%s / %s)",
                join.left_key, join.right_key,
            )
            continue

        how = join.join_type if join.join_type in ("left", "inner", "outer", "right") else "left"
        merged = left_df.merge(
            right_df,
            left_on=join.left_key,
            right_on=join.right_key,
            how=how,
            suffixes=(f"_{left_name[:4]}", f"_{right_name[:4]}"),
        )

        merged_name = f"{left_name}_x_{right_name}"
        merged_tables[merged_name] = merged
        merged_tables.pop(left_name, None)
        merged_tables.pop(right_name, None)
        joins_applied.append(join)
        last_merged_name = merged_name

        logger.info(
            "apply_joins: joined %s + %s -> %s (%d rows)",
            left_name, right_name, merged_name, len(merged),
        )

    final_name = last_merged_name or next(iter(merged_tables), "")
    final_df = merged_tables.get(final_name, pd.DataFrame())

    return ModellingResult(
        run_id=run_id,
        source_id=source_id,
        joins_applied=joins_applied,
        merged_table_name=final_name,
        row_count=len(final_df),
        col_count=len(final_df.columns),
        row_count_before_join=row_count_before,
        skipped=False,
    ), merged_tables
