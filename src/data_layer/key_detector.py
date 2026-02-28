"""
Key Detection — scan tables for primary-key and foreign-key candidates.

Each heuristic is a standalone, independently-testable function that returns
a raw score component.  ``detect_keys`` aggregates the scores per column and
normalises to a [0, 1] confidence.  ``cross_match_keys`` compares key
candidates across all cataloged tables to surface potential FK relationships.

Score budget (default weights):
    uniqueness  30  — unique_ratio > threshold
    naming      20  — column name matches key-like patterns
    dtype       10  — text/int boost, float penalty
    format      15  — structured ID patterns in sample values
    ──────────────
    max         75

Thresholds (raw score):
    >60  auto-classify as key
    30–60  flag for user review
    <30  skip
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import pandas as pd

from src.data_layer.catalog import MetadataCatalog
from src.data_layer.models import CatalogColumn, CatalogRelationship, JoinType
from src.data_layer.storage import StorageBackend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class KeyDetectionConfig:
    """All tuneable thresholds for key detection — nothing hardcoded."""

    # Uniqueness heuristic
    uniqueness_threshold: float = 0.95
    uniqueness_score: int = 30

    # Naming-pattern heuristic
    naming_score: int = 20
    naming_patterns: Tuple[str, ...] = (
        "id", "identifier", "number", "num", "no",
        "key", "code", "policy", "claim",
    )

    # Data-type heuristic
    dtype_text_score: int = 10
    dtype_float_penalty: int = 10

    # Format-pattern heuristic
    format_score: int = 15
    format_sample_size: int = 20
    format_match_threshold: float = 0.5

    # Classification thresholds (raw score space)
    auto_classify_min: int = 60
    review_min: int = 30

    # Cross-table matching
    cross_match_overlap_min: float = 0.50

    @property
    def max_score(self) -> int:
        return (
            self.uniqueness_score
            + self.naming_score
            + self.dtype_text_score
            + self.format_score
        )


# ---------------------------------------------------------------------------
# Individual scoring functions (independently testable)
# ---------------------------------------------------------------------------


def score_uniqueness(unique_ratio: float, config: KeyDetectionConfig) -> int:
    """Return +uniqueness_score when the column is almost fully unique."""
    if unique_ratio >= config.uniqueness_threshold:
        return config.uniqueness_score
    return 0


def score_naming(column_name: str, config: KeyDetectionConfig) -> int:
    """Return +naming_score when any key-like token appears in the name."""
    tokens = _tokenise_name(column_name)
    for token in tokens:
        if token in config.naming_patterns:
            return config.naming_score
    return 0


def score_dtype(data_type: str, config: KeyDetectionConfig) -> int:
    """Boost text/int types, penalise float."""
    dt = data_type.lower()
    if "float" in dt:
        return -config.dtype_float_penalty
    if any(t in dt for t in ("int", "object", "string", "str")):
        return config.dtype_text_score
    return 0


def score_format(
    series: Optional[pd.Series],
    config: KeyDetectionConfig,
) -> int:
    """Return +format_score when a majority of sampled values look like IDs."""
    if series is None:
        return 0
    sample = (
        series.dropna()
        .head(config.format_sample_size)
        .astype(str)
        .tolist()
    )
    if not sample:
        return 0
    matched = sum(1 for v in sample if _matches_id_format(v))
    if matched / len(sample) >= config.format_match_threshold:
        return config.format_score
    return 0


# ---------------------------------------------------------------------------
# Format-pattern helpers
# ---------------------------------------------------------------------------

_RE_STRUCTURED_ID = re.compile(r"^[A-Z]{2,5}[-_]\w+", re.IGNORECASE)
_RE_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_RE_NUMERIC_SEQ = re.compile(r"^\d{3,}$")


def _matches_id_format(value: str) -> bool:
    """Check whether a single string value resembles a structured identifier."""
    value = value.strip()
    if _RE_STRUCTURED_ID.match(value):
        return True
    if _RE_UUID.match(value):
        return True
    if _RE_NUMERIC_SEQ.match(value):
        return True
    return False


def _tokenise_name(name: str) -> List[str]:
    """Split a column name into lowercase tokens on non-alphanumeric boundaries."""
    return [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", name) if t]


# ---------------------------------------------------------------------------
# Per-table key detection
# ---------------------------------------------------------------------------


def detect_keys(
    df: pd.DataFrame,
    catalog_columns: List[CatalogColumn],
    config: Optional[KeyDetectionConfig] = None,
) -> List[CatalogColumn]:
    """Score every column for key-likeness and return updated copies.

    Parameters
    ----------
    df : pd.DataFrame
        The table data (used for format-pattern sampling).
    catalog_columns : list[CatalogColumn]
        Column metadata already computed by the catalog (unique_ratio, etc.).
    config : KeyDetectionConfig, optional

    Returns
    -------
    list[CatalogColumn]
        Copies of the input with ``is_key_candidate`` and ``key_confidence``
        updated.  Ordering is preserved.
    """
    cfg = config or KeyDetectionConfig()
    updated: List[CatalogColumn] = []

    for col in catalog_columns:
        series = df[col.column_name] if col.column_name in df.columns else None

        s_u = score_uniqueness(col.unique_ratio, cfg)
        s_n = score_naming(col.column_name, cfg)
        s_d = score_dtype(col.data_type, cfg)
        s_f = score_format(series, cfg)

        raw = max(0, s_u + s_n + s_d + s_f)
        confidence = round(min(raw / cfg.max_score, 1.0), 4)
        is_key = raw >= cfg.review_min

        updated.append(
            col.model_copy(
                update={"is_key_candidate": is_key, "key_confidence": confidence}
            )
        )

        if is_key:
            logger.debug(
                "Key candidate: col=%s raw=%d conf=%.4f "
                "(u=%d n=%d d=%d f=%d)",
                col.column_name, raw, confidence, s_u, s_n, s_d, s_f,
            )

    return updated


# ---------------------------------------------------------------------------
# Cross-table foreign-key matching
# ---------------------------------------------------------------------------


def cross_match_keys(
    catalog: MetadataCatalog,
    storage: StorageBackend,
    layer: str = "raw",
    config: Optional[KeyDetectionConfig] = None,
) -> List[CatalogRelationship]:
    """Compare key candidates across all cataloged tables.

    For each pair of key-candidate columns in different tables, compute the
    value overlap.  When the overlap exceeds the configured threshold, store
    an **unconfirmed** relationship in the catalog.

    Returns the list of newly created CatalogRelationship objects.
    """
    cfg = config or KeyDetectionConfig()
    tables = catalog.list_tables()

    # Gather key-candidate columns and their value sets (one read per table)
    entries: List[_KeyEntry] = []
    for table in tables:
        key_cols = [c for c in table.columns if c.is_key_candidate]
        if not key_cols:
            continue
        if not storage.table_exists(layer, table.table_name):
            logger.warning(
                "Table %s not found in %s layer — skipping cross-match",
                table.table_name, layer,
            )
            continue

        col_names = [c.column_name for c in key_cols]
        cols_sql = ", ".join(f"[{n}]" for n in col_names)
        df = storage.execute_query(
            layer, f"SELECT {cols_sql} FROM [{table.table_name}]"
        )
        for col_meta in key_cols:
            if col_meta.column_name not in df.columns:
                continue
            values = set(
                df[col_meta.column_name].dropna().astype(str).unique()
            )
            entries.append(_KeyEntry(table, col_meta, values))

    # Pairwise comparison across different tables
    relationships: List[CatalogRelationship] = []
    seen: Set[Tuple[str, str, str, str]] = set()

    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            if a.table.id == b.table.id:
                continue
            pair = _canonical_pair(a, b)
            if pair in seen:
                continue
            seen.add(pair)

            overlap = _compute_overlap(a.values, b.values)
            if overlap < cfg.cross_match_overlap_min:
                continue

            join_type = _infer_join_type(a.col, b.col, cfg)
            rel = catalog.add_relationship(
                left_table_id=a.table.id,
                right_table_id=b.table.id,
                left_column=a.col.column_name,
                right_column=b.col.column_name,
                join_type=join_type,
                match_rate=overlap,
                confirmed_by_user=False,
            )
            relationships.append(rel)
            logger.info(
                "FK candidate: %s.%s <-> %s.%s overlap=%.2f type=%s",
                a.table.table_name, a.col.column_name,
                b.table.table_name, b.col.column_name,
                overlap, join_type,
            )

    return relationships


# ---------------------------------------------------------------------------
# Cross-match helpers
# ---------------------------------------------------------------------------


@dataclass
class _KeyEntry:
    """Lightweight bundle for cross-match iteration."""
    table: object  # CatalogTable
    col: CatalogColumn
    values: Set[str]


def _compute_overlap(values_a: Set[str], values_b: Set[str]) -> float:
    """Symmetric overlap: |A ∩ B| / min(|A|, |B|)."""
    if not values_a or not values_b:
        return 0.0
    intersection = len(values_a & values_b)
    denominator = min(len(values_a), len(values_b))
    return round(intersection / denominator, 4)


def _infer_join_type(
    col_a: CatalogColumn,
    col_b: CatalogColumn,
    config: KeyDetectionConfig,
) -> str:
    """Guess cardinality from unique ratios."""
    a_pk = col_a.unique_ratio >= config.uniqueness_threshold
    b_pk = col_b.unique_ratio >= config.uniqueness_threshold
    if a_pk and b_pk:
        return JoinType.ONE_TO_ONE
    if a_pk:
        return JoinType.ONE_TO_MANY
    if b_pk:
        return JoinType.MANY_TO_ONE
    return JoinType.MANY_TO_MANY


def _canonical_pair(
    a: _KeyEntry, b: _KeyEntry
) -> Tuple[str, str, str, str]:
    """Deterministic key so we don't create the same relationship twice."""
    if (a.table.id, a.col.column_name) <= (b.table.id, b.col.column_name):
        return (a.table.id, a.col.column_name, b.table.id, b.col.column_name)
    return (b.table.id, b.col.column_name, a.table.id, a.col.column_name)
