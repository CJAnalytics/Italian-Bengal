"""
Dataset Type Classifier

Classifies imported tables into P&C insurance dataset types:
  Ratebook, Premium/Policy, Loss Run, Quotes, Loss Triangle,
  Reinsurance, Bordereaux, Exposure Listing.

Scoring strategy (multi-signal):
  1. KB vector search  — semantic similarity of column names + sample data
                          against dataset type signatures in the knowledge base
  2. Column signal match — count of column name tokens that appear in the
                           type's signal list (normalised)
  3. Disqualifying signals — penalise types whose disqualifiers are present
  4. Structural hints — row count range, numeric column %, shape type from
                         the pipeline's AnalysisResult

Final confidence = weighted blend, capped at 1.0.

The classifier is intentionally stateless — pass it a DataFrame and the
pipeline AnalysisResult and it returns DatasetClassification objects.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from src.knowledge.insurance_kb import (
    get_dataset_type_metadata,
    query_dataset_types,
)
from src.models.schemas import (
    DatasetClassification,
    DatasetType,
    DatasetTypeCandidate,
)

logger = logging.getLogger(__name__)

# Confidence threshold below which human review is flagged
_REVIEW_THRESHOLD = 0.75

# Score weights
_W_KB = 0.50          # KB vector similarity
_W_SIGNAL = 0.30      # column name signal match
_W_STRUCTURAL = 0.20  # structural hints match

_DATASET_TYPE_LABELS: Dict[str, str] = {
    "ratebook": "Ratebook / Rate Tables",
    "premium_listing": "Premium / Policy Listing",
    "loss_run": "Losses / Claims (Loss Run)",
    "quote_listing": "Quotes / New Business Pipeline",
    "loss_triangle": "Loss Development Triangle",
    "reinsurance_summary": "Reinsurance / Treaty Summary",
    "bordereaux": "Bordereaux",
    "exposure_listing": "Exposure / TIV Listing",
    "unknown": "Unknown",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise(name: str) -> str:
    """Lower-case, strip non-alphanumeric."""
    return re.sub(r"[^a-z0-9]", "_", name.strip().lower())


def _tokenise(name: str) -> List[str]:
    """Split a column name into tokens."""
    return [t for t in re.split(r"[^a-z0-9]", _normalise(name)) if t]


def _column_signal_score(
    column_names: List[str],
    signal_list: List[str],
    disqualifiers: List[str],
) -> float:
    """
    Score based on how many column name tokens match the signal and disqualifier lists.
    Returns a value in [-0.5, 1.0].
    """
    if not column_names or not signal_list:
        return 0.0

    col_tokens: List[str] = []
    for col in column_names:
        col_tokens.extend(_tokenise(col))
    col_token_set = set(col_tokens)

    signal_token_set = set()
    for sig in signal_list:
        signal_token_set.update(_tokenise(sig))

    disq_token_set = set()
    for disq in disqualifiers:
        disq_token_set.update(_tokenise(disq))

    # Positive signal hits
    hits = len(col_token_set & signal_token_set)
    total_signals = max(len(signal_token_set), 1)
    positive_score = min(hits / total_signals, 1.0)

    # Disqualifier penalty
    disq_hits = len(col_token_set & disq_token_set)
    penalty = min(disq_hits / max(len(disq_token_set), 1) * 0.5, 0.5)

    return round(max(positive_score - penalty, 0.0), 4)


def _structural_score(
    df: pd.DataFrame,
    type_meta: Dict[str, Any],
) -> float:
    """
    Score structural match: row count range, numeric column %.
    Returns a value in [0, 1].
    """
    hints = type_meta.get("structural_hints", {})
    score = 0.5  # neutral start

    row_range = hints.get("typical_row_count_range", [0, 10_000_000])
    if row_range[0] <= len(df) <= row_range[1]:
        score += 0.25
    elif len(df) > row_range[1] * 10:
        score -= 0.25

    numeric_pct_min = hints.get("numeric_col_pct_min", 0.0)
    if len(df.columns) > 0:
        actual_numeric_pct = df.select_dtypes(include="number").shape[1] / len(df.columns)
        if actual_numeric_pct >= numeric_pct_min:
            score += 0.25
        else:
            score -= 0.15

    return round(min(max(score, 0.0), 1.0), 4)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_table(
    df: pd.DataFrame,
    table_name: str,
    analysis_hints: Optional[Dict[str, Any]] = None,
) -> DatasetClassification:
    """
    Classify a single DataFrame into a P&C insurance dataset type.

    Parameters
    ----------
    df:
        The DataFrame to classify (post-pipeline output).
    table_name:
        Name of the table (used in the result).
    analysis_hints:
        Optional dict from the pipeline's AnalysisResult (grain, shape_type, etc.)
        to improve scoring.

    Returns
    -------
    DatasetClassification with dataset_type, confidence, and alternatives.
    """
    col_names = list(df.columns)
    sample_rows = df.head(5).to_csv(index=False) if len(df) > 0 else ""

    # 1. KB vector search
    kb_results = query_dataset_types(col_names, sample_text=sample_rows, top_k=5)
    kb_lookup: Dict[str, float] = {r["type"]: r["confidence"] for r in kb_results}

    # 2. Score each known type with multi-signal blend
    all_types = [dt.value for dt in DatasetType if dt != DatasetType.UNKNOWN]
    scored: List[DatasetTypeCandidate] = []

    for dtype in all_types:
        meta = get_dataset_type_metadata(dtype)
        if not meta:
            continue

        kb_score = kb_lookup.get(dtype, 0.0)
        signal_score = _column_signal_score(
            col_names,
            meta.get("column_name_signals", []),
            meta.get("disqualifying_signals", []),
        )
        structural_score = _structural_score(df, meta)

        composite = round(
            _W_KB * kb_score
            + _W_SIGNAL * signal_score
            + _W_STRUCTURAL * structural_score,
            4,
        )

        # Apply analysis_hints boost
        if analysis_hints:
            shape = analysis_hints.get("shape_type", "")
            if shape == "wide_pivoted" and dtype in ("ratebook", "loss_triangle"):
                composite = min(composite + 0.10, 1.0)
            grain = analysis_hints.get("grain", "")
            if grain == "claim" and dtype == "loss_run":
                composite = min(composite + 0.10, 1.0)
            if grain == "policy" and dtype == "premium_listing":
                composite = min(composite + 0.08, 1.0)

        matched_signals = [
            sig for sig in meta.get("column_name_signals", [])
            if any(_normalise(sig) in _normalise(col) or
                   _normalise(col) in _normalise(sig)
                   for col in col_names)
        ]

        scored.append(DatasetTypeCandidate(
            dataset_type=DatasetType(dtype),
            dataset_type_label=_DATASET_TYPE_LABELS.get(dtype, dtype),
            confidence=composite,
            matched_signals=matched_signals[:10],
        ))

    # Sort by confidence descending
    scored.sort(key=lambda x: x.confidence, reverse=True)

    if not scored:
        return DatasetClassification(
            table_name=table_name,
            dataset_type=DatasetType.UNKNOWN,
            dataset_type_label="Unknown",
            confidence=0.0,
            review_required=True,
        )

    best = scored[0]
    alternatives = scored[1:4]

    return DatasetClassification(
        table_name=table_name,
        dataset_type=best.dataset_type,
        dataset_type_label=best.dataset_type_label,
        confidence=best.confidence,
        matched_signals=best.matched_signals,
        alternative_types=alternatives,
        review_required=best.confidence < _REVIEW_THRESHOLD,
    )


def classify_pipeline_result(
    tables: Dict[str, pd.DataFrame],
    analysis_hints: Optional[Dict[str, Any]] = None,
) -> List[DatasetClassification]:
    """
    Classify all tables from a pipeline run.

    Parameters
    ----------
    tables:
        Dict mapping table_name -> DataFrame.
    analysis_hints:
        Optional pipeline AnalysisResult fields as dict (e.g. grain, shape_type).

    Returns
    -------
    List of DatasetClassification, one per table.
    """
    results = []
    for table_name, df in tables.items():
        try:
            classification = classify_table(df, table_name, analysis_hints)
            results.append(classification)
            logger.info(
                "Classified table '%s' -> %s (confidence=%.2f)",
                table_name,
                classification.dataset_type,
                classification.confidence,
            )
        except Exception as e:
            logger.error("Classification failed for table '%s': %s", table_name, e)
            results.append(DatasetClassification(
                table_name=table_name,
                dataset_type=DatasetType.UNKNOWN,
                dataset_type_label="Unknown",
                confidence=0.0,
                review_required=True,
            ))
    return results
