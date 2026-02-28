"""
Structure Classification — determine whether a table is fact, dimension,
flat file, or pivoted.

Four heuristic functions each score their target structure type.  The type
with the highest score wins.  Each heuristic is independently testable.

Score budget (default weights):
    fact       30  — majority numeric measures, few key/date cols, high rows
    dimension  30  — majority text/categorical, low-medium rows, clear PK
    flat_file  25  — mixed types, columns spanning multiple entity types
    pivoted    30  — column names look like data values, uniform numeric type

Confidence > 0.7 → auto-classify; otherwise flag for user review.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.data_layer.models import CatalogColumn, CatalogTable, StructureType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class StructureClassificationConfig:
    """All tuneable thresholds for structure classification."""

    # Fact heuristic
    fact_numeric_pct_min: float = 0.60
    fact_row_count_min: int = 50
    fact_score: int = 30

    # Dimension heuristic
    dim_text_pct_min: float = 0.60
    dim_row_count_max: int = 5000
    dim_score: int = 30

    # Flat-file heuristic
    flat_entity_types_min: int = 2
    flat_score: int = 25

    # Pivoted heuristic
    pivoted_uniform_numeric_min: int = 4
    pivoted_value_header_pct_min: float = 0.40
    pivoted_score: int = 30

    # Classification threshold (normalised)
    auto_classify_threshold: float = 0.70

    # Entity-type keyword groups for flat-file detection
    entity_groups: Tuple[Tuple[str, ...], ...] = (
        ("policy", "premium", "insured", "effective", "expiry"),
        ("claim", "loss", "incurred", "paid", "reserved"),
        ("broker", "agent", "producer", "intermediary"),
        ("coverage", "limit", "deductible", "cov"),
        ("vehicle", "property", "location", "building"),
        ("transaction", "accounting", "posting"),
    )

    # Patterns that look like data values when used as column headers
    value_header_patterns: Tuple[str, ...] = (
        r"^\d{4}$",                      # years: 2020, 2021 …
        r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",  # months
        r"^q[1-4]$",                     # quarters
        r"^(level|tier|band|grade)[\s_]?\d+$",  # rating levels
        r"^\d{4}[-/]\d{2}$",            # year-month: 2024-01, 2024/06
        r"^(region|zone|territory)[\s_]?\d+$",  # numbered territories
    )

    @property
    def max_score(self) -> int:
        return max(
            self.fact_score,
            self.dim_score,
            self.flat_score,
            self.pivoted_score,
        )


# ---------------------------------------------------------------------------
# Individual scoring functions (independently testable)
# ---------------------------------------------------------------------------


def score_fact(
    catalog_columns: List[CatalogColumn],
    catalog_table: CatalogTable,
    config: StructureClassificationConfig,
) -> int:
    """Score for fact-table structure: mostly numeric, few keys, high rows."""
    if not catalog_columns:
        return 0

    numeric_count = _count_numeric(catalog_columns)
    total = len(catalog_columns)
    numeric_pct = numeric_count / total

    key_and_date = sum(
        1 for c in catalog_columns
        if c.is_key_candidate or _is_date_dtype(c.data_type)
    )
    non_measure_pct = key_and_date / total if total else 0

    points = 0
    if numeric_pct >= config.fact_numeric_pct_min:
        points += config.fact_score // 2
    if catalog_table.row_count >= config.fact_row_count_min:
        points += config.fact_score // 4
    if non_measure_pct <= 0.40:
        points += config.fact_score - (config.fact_score // 2 + config.fact_score // 4)

    return min(points, config.fact_score)


def score_dimension(
    catalog_columns: List[CatalogColumn],
    catalog_table: CatalogTable,
    config: StructureClassificationConfig,
) -> int:
    """Score for dimension-table structure: mostly text, low rows, clear PK.

    Penalised when columns span multiple entity types (suggests flat file).
    """
    if not catalog_columns:
        return 0

    text_count = _count_text(catalog_columns)
    total = len(catalog_columns)
    text_pct = text_count / total

    has_clear_pk = any(
        c.is_key_candidate and c.unique_ratio >= 0.95
        for c in catalog_columns
    )

    points = 0
    if text_pct >= config.dim_text_pct_min:
        points += config.dim_score // 2
    if catalog_table.row_count <= config.dim_row_count_max:
        points += config.dim_score // 4
    if has_clear_pk:
        points += config.dim_score - (config.dim_score // 2 + config.dim_score // 4)

    entity_hits = _count_entity_types(catalog_columns, config)
    if entity_hits >= config.flat_entity_types_min:
        points = max(0, points - config.dim_score // 3)

    return min(points, config.dim_score)


def score_flat_file(
    catalog_columns: List[CatalogColumn],
    config: StructureClassificationConfig,
) -> int:
    """Score for flat-file structure: mixed types spanning multiple entities.

    Requires both a genuine mix of numeric and text columns *and* column
    names from at least ``flat_entity_types_min`` different entity groups.
    """
    if not catalog_columns:
        return 0

    numeric_count = _count_numeric(catalog_columns)
    text_count = _count_text(catalog_columns)
    has_mix = numeric_count > 0 and text_count > 0

    entity_hits = _count_entity_types(catalog_columns, config)

    if has_mix and entity_hits >= config.flat_entity_types_min:
        return config.flat_score
    return 0


def score_pivoted(
    df: pd.DataFrame,
    catalog_columns: List[CatalogColumn],
    config: StructureClassificationConfig,
) -> int:
    """Score for pivoted structure: headers that look like data values."""
    if not catalog_columns:
        return 0

    compiled = [re.compile(p, re.IGNORECASE) for p in config.value_header_patterns]
    value_headers = 0
    numeric_value_headers = 0

    for col in catalog_columns:
        name = col.column_name.strip()
        if any(rx.match(name) for rx in compiled):
            value_headers += 1
            if _is_numeric_dtype(col.data_type):
                numeric_value_headers += 1

    total = len(catalog_columns)
    value_pct = value_headers / total if total else 0

    points = 0
    if value_headers >= config.pivoted_uniform_numeric_min:
        points += config.pivoted_score // 2
    if value_pct >= config.pivoted_value_header_pct_min:
        points += config.pivoted_score // 4
    if numeric_value_headers >= config.pivoted_uniform_numeric_min:
        points += config.pivoted_score - (config.pivoted_score // 2 + config.pivoted_score // 4)

    return min(points, config.pivoted_score)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def classify_structure(
    df: pd.DataFrame,
    catalog_table: CatalogTable,
    catalog_columns: List[CatalogColumn],
    config: Optional[StructureClassificationConfig] = None,
) -> Tuple[StructureType, float]:
    """Classify the structural type of a table.

    Parameters
    ----------
    df : pd.DataFrame
        Table data (used by pivoted-detection heuristic).
    catalog_table : CatalogTable
        Table-level metadata.
    catalog_columns : list[CatalogColumn]
        Column metadata with key detection already applied.
    config : StructureClassificationConfig, optional

    Returns
    -------
    (StructureType, float)
        Best-matching structure type and normalised confidence in [0, 1].
    """
    cfg = config or StructureClassificationConfig()

    votes: Dict[StructureType, int] = {
        StructureType.FACT: score_fact(catalog_columns, catalog_table, cfg),
        StructureType.DIMENSION: score_dimension(catalog_columns, catalog_table, cfg),
        StructureType.FLAT_FILE: score_flat_file(catalog_columns, cfg),
        StructureType.PIVOTED: score_pivoted(df, catalog_columns, cfg),
    }

    best = max(votes, key=votes.get)  # type: ignore[arg-type]
    raw = votes[best]
    confidence = round(raw / cfg.max_score, 4) if cfg.max_score > 0 else 0.0

    logger.info(
        "Structure classified: table=%s type=%s conf=%.4f votes=%s",
        catalog_table.table_name,
        best.value,
        confidence,
        {k.value: v for k, v in sorted(votes.items(), key=lambda x: -x[1])},
    )
    return best, confidence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NUMERIC_PATTERNS = ("int", "float", "decimal", "numeric", "double")
_TEXT_PATTERNS = ("object", "string", "str", "category", "bool")
_DATE_PATTERNS = ("datetime", "date", "timestamp", "period")


def _is_numeric_dtype(data_type: str) -> bool:
    dt = data_type.lower()
    return any(p in dt for p in _NUMERIC_PATTERNS)


def _is_date_dtype(data_type: str) -> bool:
    dt = data_type.lower()
    return any(p in dt for p in _DATE_PATTERNS)


def _count_numeric(columns: List[CatalogColumn]) -> int:
    return sum(1 for c in columns if _is_numeric_dtype(c.data_type))


def _count_text(columns: List[CatalogColumn]) -> int:
    return sum(1 for c in columns if not _is_numeric_dtype(c.data_type) and not _is_date_dtype(c.data_type))


def _count_entity_types(
    columns: List[CatalogColumn],
    config: StructureClassificationConfig,
) -> int:
    """Count how many distinct entity-keyword groups are represented."""
    names_lower = {c.column_name.lower() for c in columns}
    hits = 0
    for group in config.entity_groups:
        if any(kw in name for kw in group for name in names_lower):
            hits += 1
    return hits
