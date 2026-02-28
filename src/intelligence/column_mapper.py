"""
Column Mapper

Maps raw imported column names to canonical standard roles using a two-pass approach:

  Pass 1 — Knowledge Base (RAG):
    Vector-search the insurance_kb column dictionary.
    Also do exact/substring alias matching against the KB.

  Pass 2 — Heuristic fallback:
    Use the existing role_assigner.py keyword index and data-pattern heuristics.

Final confidence = max(KB confidence, heuristic confidence).
Confidence tiers:
  HIGH   >= 0.85  — auto-approved
  MEDIUM  0.50-0.84 — needs human review
  LOW    < 0.50  — flagged unmapped

All results are returned as ColumnMappingResult / TableMappingResult from schemas.py.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.knowledge.insurance_kb import query_column_role
from src.models.schemas import (
    ColumnMappingResult,
    ConfidenceTier,
    DatasetType,
    MappingSource,
    TableMappingResult,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Heuristic helpers (extend the existing role_assigner keyword approach)
# ---------------------------------------------------------------------------


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", name.strip().lower()).strip("_")


def _keyword_exact_match(raw: str, role_registry_index: Dict[str, str]) -> Optional[str]:
    """Check for exact keyword match in the existing role registry index."""
    normalised = _normalise(raw)
    return role_registry_index.get(normalised)


def _keyword_substring_match(
    raw: str,
    role_registry_keywords: Dict[str, Tuple[str, ...]],
) -> Optional[Tuple[str, float]]:
    """Check for best substring match; returns (role, confidence) or None."""
    normalised = _normalise(raw)
    best_role = None
    best_score = 0.0

    for role, aliases in role_registry_keywords.items():
        for alias in aliases:
            alias_norm = _normalise(alias)
            if alias_norm == normalised:
                return role, 0.90
            if alias_norm in normalised or normalised in alias_norm:
                # Longer overlap = higher confidence
                overlap = len(set(alias_norm.split("_")) & set(normalised.split("_")))
                total = max(len(alias_norm.split("_")), len(normalised.split("_")), 1)
                score = round(0.60 + (overlap / total) * 0.20, 4)
                if score > best_score:
                    best_score = score
                    best_role = role

    return (best_role, best_score) if best_role else None


def _load_role_registry_index() -> Tuple[Dict[str, str], Dict[str, Tuple[str, ...]]]:
    """Load keyword index and keyword dict from the existing SemanticRoleRegistry."""
    try:
        from src.data_layer.roles import ROLE_REGISTRY
        return ROLE_REGISTRY.all_keywords(), ROLE_REGISTRY._keywords
    except Exception as e:
        logger.warning("Could not load ROLE_REGISTRY: %s", e)
        return {}, {}


def _data_pattern_role(
    raw_name: str,
    df: pd.DataFrame,
) -> Optional[Tuple[str, float]]:
    """
    Simple data-pattern heuristics on column values.
    Returns (role, confidence) or None.
    """
    if raw_name not in df.columns:
        return None

    col = df[raw_name]
    name_norm = _normalise(raw_name)

    # Date columns
    if pd.api.types.is_datetime64_any_dtype(col):
        if any(t in name_norm for t in ["loss", "accident", "incident", "dol"]):
            return "loss_date", 0.80
        if any(t in name_norm for t in ["expir", "expiry", "exp_"]):
            return "expiry_date", 0.80
        if any(t in name_norm for t in ["effect", "incept", "start"]):
            return "effective_date", 0.80
        if any(t in name_norm for t in ["report", "notif"]):
            return "report_date", 0.75
        if any(t in name_norm for t in ["trans", "txn", "post"]):
            return "transaction_date", 0.75

    # Numeric columns
    if pd.api.types.is_numeric_dtype(col):
        non_null = col.dropna()
        if len(non_null) == 0:
            return None
        col_min = float(non_null.min())
        col_max = float(non_null.max())

        # Lat/long
        if col_min >= -90 and col_max <= 90 and "lat" in name_norm:
            return "latitude", 0.85
        if col_min >= -180 and col_max <= 180 and any(t in name_norm for t in ["lon", "lng", "long"]):
            return "longitude", 0.85

        # Rate relativities — small numeric values around 1.0
        if 0.001 <= col_min and col_max <= 15.0 and col.median() > 0.3:
            if any(t in name_norm for t in ["factor", "relativity", "rate", "diff"]):
                return "rate_relativity", 0.72

        # Premium amounts
        if col_min >= 0 and col_max > 100:
            if any(t in name_norm for t in ["premium", "prem", "gwp"]):
                return "written_premium", 0.75
            if any(t in name_norm for t in ["incur", "total_loss", "loss_amount"]):
                return "claim_amount_incurred", 0.75
            if any(t in name_norm for t in ["paid", "payment"]):
                return "claim_amount_paid", 0.72
            if any(t in name_norm for t in ["reserve", "outstanding"]):
                return "claim_amount_reserved", 0.72
            if any(t in name_norm for t in ["tiv", "insured_value", "sum_ins"]):
                return "total_insured_value", 0.75

    # High-cardinality string → likely an identifier
    if pd.api.types.is_object_dtype(col):
        non_null = col.dropna()
        if len(non_null) > 0:
            unique_ratio = col.nunique() / len(non_null)
            if unique_ratio > 0.95:
                if any(t in name_norm for t in ["pol", "policy"]):
                    return "policy_identifier", 0.78
                if any(t in name_norm for t in ["claim", "clm"]):
                    return "claim_identifier", 0.78
                if any(t in name_norm for t in ["broker", "agent", "producer"]):
                    return "broker_identifier", 0.72

    return None


# ---------------------------------------------------------------------------
# Core mapping logic
# ---------------------------------------------------------------------------


def map_column(
    raw_name: str,
    df: pd.DataFrame,
    dataset_type: Optional[DatasetType] = None,
    role_index: Optional[Dict[str, str]] = None,
    role_keywords: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> ColumnMappingResult:
    """
    Map a single raw column name to a standard role.

    Returns a ColumnMappingResult with confidence and tier.
    """
    dtype_str = dataset_type.value if dataset_type else None
    candidates: List[Dict[str, Any]] = []

    # --- Pass 1a: KB exact alias match (fast path) ---
    kb_results = query_column_role(raw_name, dataset_type=dtype_str, top_k=3)
    best_kb_role = None
    best_kb_conf = 0.0
    best_kb_source = MappingSource.KB_SEMANTIC

    if kb_results:
        top = kb_results[0]
        # Check if raw_name is an exact alias in the KB result
        aliases = [a.lower() for a in top.get("aliases", [])]
        norm_raw = _normalise(raw_name)
        if norm_raw in aliases or raw_name.lower() in aliases:
            best_kb_conf = 0.95
            best_kb_source = MappingSource.KB_EXACT
        else:
            best_kb_conf = top["confidence"]
            best_kb_source = MappingSource.KB_SEMANTIC
        best_kb_role = top["standard_role"]
        candidates = kb_results[1:3]

    # --- Pass 1b: Role registry keyword index ---
    heuristic_role = None
    heuristic_conf = 0.0
    heuristic_source = MappingSource.HEURISTIC

    if role_index is None or role_keywords is None:
        role_index, role_keywords = _load_role_registry_index()

    exact = _keyword_exact_match(raw_name, role_index)
    if exact:
        heuristic_role = exact
        heuristic_conf = 0.88
    else:
        substr = _keyword_substring_match(raw_name, role_keywords)
        if substr:
            heuristic_role, heuristic_conf = substr

    # --- Pass 1c: Data pattern ---
    pattern_result = _data_pattern_role(raw_name, df)
    if pattern_result:
        pat_role, pat_conf = pattern_result
        if pat_conf > heuristic_conf:
            heuristic_role = pat_role
            heuristic_conf = pat_conf

    # --- Combine: take the best score ---
    if best_kb_conf >= heuristic_conf:
        final_role = best_kb_role or "UNMAPPED"
        final_conf = best_kb_conf
        final_source = best_kb_source
    else:
        final_role = heuristic_role or "UNMAPPED"
        final_conf = heuristic_conf
        final_source = heuristic_source

    if final_conf < 0.20:
        final_role = "UNMAPPED"
        final_source = MappingSource.UNMATCHED

    # Build alternatives list
    alternatives = []
    for c in candidates:
        if c.get("standard_role") != final_role:
            alternatives.append({
                "standard_role": c.get("standard_role", ""),
                "confidence": c.get("confidence", 0.0),
                "category": c.get("category", ""),
            })
    if heuristic_role and heuristic_role != final_role and heuristic_conf >= 0.20:
        alternatives.append({
            "standard_role": heuristic_role,
            "confidence": heuristic_conf,
            "category": "heuristic",
        })

    # Determine role_category
    role_category = ""
    if final_role != "UNMAPPED":
        try:
            from src.data_layer.roles import ROLE_REGISTRY
            cat = ROLE_REGISTRY.category_of(final_role)
            role_category = cat.value if cat else ""
        except Exception:
            pass

    return ColumnMappingResult(
        raw_name=raw_name,
        standard_role=final_role,
        role_category=role_category,
        confidence=round(final_conf, 4),
        mapping_source=final_source,
        suggested_alternatives=alternatives[:3],
        human_approved=final_conf >= 0.85,
    )


def map_table(
    df: pd.DataFrame,
    table_name: str,
    dataset_type: Optional[DatasetType] = None,
) -> TableMappingResult:
    """
    Map all columns in a DataFrame to standard roles.

    Returns a TableMappingResult with per-column ColumnMappingResult entries.
    """
    role_index, role_keywords = _load_role_registry_index()
    mappings: List[ColumnMappingResult] = []

    for col in df.columns:
        mapping = map_column(
            raw_name=col,
            df=df,
            dataset_type=dataset_type,
            role_index=role_index,
            role_keywords=role_keywords,
        )
        mappings.append(mapping)
        logger.debug(
            "Column '%s' -> '%s' (conf=%.2f, tier=%s, source=%s)",
            col, mapping.standard_role, mapping.confidence,
            mapping.confidence_tier, mapping.mapping_source,
        )

    return TableMappingResult(
        table_name=table_name,
        dataset_type=dataset_type or DatasetType.UNKNOWN,
        column_mappings=mappings,
    )


def apply_human_review(
    mapping_result: TableMappingResult,
    overrides: Dict[str, str],
) -> TableMappingResult:
    """
    Apply human-provided overrides to a TableMappingResult.

    Parameters
    ----------
    mapping_result:
        The original auto-generated mapping.
    overrides:
        Dict of {raw_column_name: approved_standard_role}.

    Returns
    -------
    Updated TableMappingResult with human_approved flags set.
    """
    updated_mappings = []
    for m in mapping_result.column_mappings:
        if m.raw_name in overrides:
            override_role = overrides[m.raw_name]
            # Determine category for override
            role_category = ""
            try:
                from src.data_layer.roles import ROLE_REGISTRY
                cat = ROLE_REGISTRY.category_of(override_role)
                role_category = cat.value if cat else ""
            except Exception:
                pass

            updated = m.model_copy(update={
                "standard_role": override_role,
                "role_category": role_category,
                "human_approved": True,
                "human_override": override_role,
                "confidence": max(m.confidence, 0.90),
            })
            updated_mappings.append(updated)
        else:
            # Mark as approved if not overridden (user accepted the auto-mapping)
            updated_mappings.append(m.model_copy(update={"human_approved": True}))

    updated_result = mapping_result.model_copy(update={
        "column_mappings": updated_mappings,
        "review_complete": True,
    })
    return updated_result


def extract_available_roles(mapping_result: TableMappingResult) -> List[str]:
    """
    Extract the list of approved standard roles from a mapping result.
    Excludes UNMAPPED entries.
    """
    return [
        m.standard_role
        for m in mapping_result.column_mappings
        if m.standard_role != "UNMAPPED" and m.human_approved
    ]
