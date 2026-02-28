"""
Grain Detection — classify the level-of-detail (grain) of a cataloged table.

Three independent heuristic families vote on the most likely grain type:

    1. Key-to-row ratio   — how the primary key's uniqueness maps to an entity
    2. Column presence     — which domain-specific columns appear
    3. Row-count ratio     — row count relative to unique key count

Each heuristic awards points to one or more GrainType candidates.  The type
with the highest total wins.  Confidence is the winning score divided by the
theoretical maximum (70 = 30 + 25 + 15).

Confidence > 0.7 → auto-classify; otherwise flag for user review.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.data_layer.models import CatalogColumn, CatalogTable, GrainType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class GrainDetectionConfig:
    """All tuneable thresholds for grain detection — nothing hardcoded."""

    # Key-to-row ratio heuristic
    key_ratio_match_threshold: float = 0.90
    key_ratio_fine_threshold: float = 0.50
    key_ratio_match_score: int = 30

    # Column-presence heuristic
    column_presence_score: int = 25

    # Row-count ratio heuristic
    row_ratio_high_multiplier: float = 2.0
    row_ratio_low_max: int = 500
    row_count_ratio_score: int = 15

    # Classification threshold (normalised confidence)
    auto_classify_threshold: float = 0.70

    # Column-name patterns (case-insensitive token matching)
    transaction_date_patterns: Tuple[str, ...] = (
        "transaction_date", "trans_date", "trx_date", "txn_date",
        "accounting_date", "posting_date",
    )
    transaction_type_patterns: Tuple[str, ...] = (
        "transaction_type", "trans_type", "trx_type", "txn_type",
        "transaction_code", "trans_code",
    )
    coverage_patterns: Tuple[str, ...] = (
        "coverage_type", "coverage_code", "coverage_id",
        "cov_type", "cov_code", "coverage",
    )
    loss_date_patterns: Tuple[str, ...] = (
        "loss_date", "date_of_loss", "dol", "occurrence_date",
        "accident_date", "incident_date",
    )
    claim_patterns: Tuple[str, ...] = (
        "claim_id", "claim_number", "claim_no", "claim_num",
        "claim_status", "claim_amount", "incurred", "paid",
        "reserved", "claim_count",
    )
    period_patterns: Tuple[str, ...] = (
        "period", "month", "quarter", "year", "fiscal_period",
        "accounting_period", "report_period",
    )
    aggregate_measure_patterns: Tuple[str, ...] = (
        "total", "sum", "avg", "average", "count", "aggregate",
    )
    object_patterns: Tuple[str, ...] = (
        "vehicle_id", "vehicle_number", "vin",
        "property_id", "building_id", "location_id",
        "asset_id", "object_id", "unit_id", "item_id",
    )

    @property
    def max_score(self) -> int:
        return (
            self.key_ratio_match_score
            + self.column_presence_score
            + self.row_count_ratio_score
        )


# ---------------------------------------------------------------------------
# Individual scoring functions (independently testable)
# ---------------------------------------------------------------------------


def score_key_ratio(
    catalog_columns: List[CatalogColumn],
    row_count: int,
    config: GrainDetectionConfig,
) -> Dict[GrainType, int]:
    """Score grain candidates from the primary-key-to-row ratio.

    If a column with high key_confidence exists, its unique_ratio tells us
    whether one row = one entity (ratio ≈ 1) or the table is finer-grained
    (ratio << 1).  Only contributes when the key name maps to a known entity.
    """
    scores: Dict[GrainType, int] = {}
    pk = _best_key(catalog_columns)
    if pk is None:
        return scores

    entity = _key_name_to_grain(pk.column_name)
    if entity is None:
        return scores

    ratio = pk.unique_ratio if row_count > 0 else 0.0

    if ratio >= config.key_ratio_match_threshold:
        scores[entity] = config.key_ratio_match_score
    elif ratio < config.key_ratio_fine_threshold:
        third = config.key_ratio_match_score // 3
        for grain in (GrainType.TRANSACTION, GrainType.COVERAGE):
            if grain != entity:
                scores[grain] = third

    return scores


def score_column_presence(
    catalog_columns: List[CatalogColumn],
    config: GrainDetectionConfig,
) -> Dict[GrainType, int]:
    """Score grain candidates from domain-specific column-name patterns."""
    names_lower = {c.column_name.lower() for c in catalog_columns}
    full_score = config.column_presence_score
    scores: Dict[GrainType, int] = {}

    # Transaction: needs date + type signal
    has_txn_date = _any_match(names_lower, config.transaction_date_patterns)
    has_txn_type = _any_match(names_lower, config.transaction_type_patterns)
    if has_txn_date and has_txn_type:
        scores[GrainType.TRANSACTION] = full_score
    elif has_txn_date or has_txn_type:
        scores[GrainType.TRANSACTION] = full_score // 2

    # Coverage
    if _any_match(names_lower, config.coverage_patterns):
        scores[GrainType.COVERAGE] = full_score

    # Remove claim logic since CLAIM grain is removed
    # has_loss = _any_match(names_lower, config.loss_date_patterns)
    # has_claim = _any_match(names_lower, config.claim_patterns)
    # if has_loss and has_claim:
    #     scores[GrainType.CLAIM] = full_score
    # elif has_loss or has_claim:
    #     scores[GrainType.CLAIM] = full_score // 2

    # Aggregate: period + summary measures
    has_period = _any_match(names_lower, config.period_patterns)
    has_agg = _any_match(names_lower, config.aggregate_measure_patterns)
    if has_period and has_agg:
        scores[GrainType.AGGREGATE] = full_score

    # Object
    if _any_match(names_lower, config.object_patterns):
        scores[GrainType.OBJECT] = full_score

    return scores


def score_row_count_ratio(
    catalog_columns: List[CatalogColumn],
    row_count: int,
    config: GrainDetectionConfig,
) -> Dict[GrainType, int]:
    """Score grain candidates from row count relative to unique key count."""
    scores: Dict[GrainType, int] = {}
    pk = _best_key(catalog_columns)
    if pk is None or row_count == 0:
        return scores

    unique_keys = pk.unique_count
    if unique_keys == 0:
        return scores

    entity = _key_name_to_grain(pk.column_name)
    ratio = row_count / unique_keys
    pts = config.row_count_ratio_score

    if ratio >= config.row_ratio_high_multiplier:
        scores[GrainType.TRANSACTION] = scores.get(GrainType.TRANSACTION, 0) + pts
        scores[GrainType.COVERAGE] = scores.get(GrainType.COVERAGE, 0) + pts
    elif ratio > config.row_ratio_med_multiplier:
        scores[GrainType.OBJECT] = scores.get(GrainType.OBJECT, 0) + pts
        scores[GrainType.COVERAGE] = scores.get(GrainType.COVERAGE, 0) + pts
    elif ratio <= 1.1 and entity is not None:
        scores[entity] = pts

    if (
        row_count <= config.row_ratio_low_max
        and unique_keys <= config.row_ratio_low_max
    ):
        scores[GrainType.AGGREGATE] = scores.get(GrainType.AGGREGATE, 0) + pts

    return scores


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def detect_grain(
    df: pd.DataFrame,
    catalog_table: CatalogTable,
    catalog_columns: List[CatalogColumn],
    config: Optional[GrainDetectionConfig] = None,
) -> Tuple[GrainType, float]:
    """Classify the grain of a table and return (GrainType, confidence).

    Parameters
    ----------
    df : pd.DataFrame
        Table data (available for future heuristic expansion).
    catalog_table : CatalogTable
        Table-level metadata (row_count, etc.).
    catalog_columns : list[CatalogColumn]
        Column metadata with key detection already applied.
    config : GrainDetectionConfig, optional

    Returns
    -------
    (GrainType, float)
        Best-matching grain and normalised confidence in [0, 1].
    """
    cfg = config or GrainDetectionConfig()
    row_count = catalog_table.row_count

    votes: Dict[GrainType, int] = {}

    for scores in (
        score_key_ratio(catalog_columns, row_count, cfg),
        score_column_presence(catalog_columns, cfg),
        score_row_count_ratio(catalog_columns, row_count, cfg),
    ):
        for grain, pts in scores.items():
            votes[grain] = votes.get(grain, 0) + pts

    if not votes:
        logger.info(
            "No grain signals for table=%s — defaulting to POLICY",
            catalog_table.table_name,
        )
        return GrainType.POLICY, 0.0

    best_grain = max(votes, key=votes.get)  # type: ignore[arg-type]
    raw = votes[best_grain]
    confidence = round(min(raw / cfg.max_score, 1.0), 4)

    logger.info(
        "Grain detected: table=%s grain=%s conf=%.4f raw=%d votes=%s",
        catalog_table.table_name,
        best_grain.value,
        confidence,
        raw,
        {g.value: s for g, s in sorted(votes.items(), key=lambda x: -x[1])},
    )
    return best_grain, confidence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IDENTIFIER_TOKENS = frozenset({
    "id", "identifier", "number", "num", "no", "key", "code",
    "policy", "claim", "transaction", "coverage", "object",
    "vehicle", "property", "broker",
})


def _best_key(columns: List[CatalogColumn]) -> Optional[CatalogColumn]:
    """Return the strongest key candidate, preferring entity-named columns.

    Columns whose names contain identifier-like tokens (policy, claim, id, …)
    are preferred over statistically-unique-but-unnamed columns (e.g. amounts).
    """
    candidates = [c for c in columns if c.is_key_candidate]
    if not candidates:
        return None

    def _priority(c: CatalogColumn) -> Tuple[int, float]:
        tokens = {t.lower() for t in re.split(r"[^a-zA-Z0-9]+", c.column_name) if t}
        has_id_token = bool(tokens & _IDENTIFIER_TOKENS)
        return (int(has_id_token), c.key_confidence)

    return max(candidates, key=_priority)


_GRAIN_KEYWORDS: Dict[str, GrainType] = {
    "policy": GrainType.POLICY,
    "transaction": GrainType.TRANSACTION,
    "coverage": GrainType.COVERAGE,
    "object": GrainType.OBJECT,
    "vehicle": GrainType.OBJECT,
    "property": GrainType.OBJECT,
    "broker": GrainType.POLICY,
}


def _key_name_to_grain(column_name: str) -> Optional[GrainType]:
    """Infer which entity a key column identifies from its name.

    Returns None when no known entity keyword is found — callers should
    treat this as "uninformative" rather than defaulting to POLICY.
    """
    tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", column_name) if t]
    for token in tokens:
        if token in _GRAIN_KEYWORDS:
            return _GRAIN_KEYWORDS[token]
    return None


def _any_match(
    column_names: set,
    patterns: Tuple[str, ...],
) -> bool:
    """True when any column name matches any pattern (exact or substring)."""
    for pattern in patterns:
        for name in column_names:
            if pattern in name or name in pattern:
                return True
    return False
