"""
Join Suggestion — propose and test inter-table relationships.

The suggester finds table pairs that share the same semantic identifier role,
tests value overlap on a sample, determines cardinality, and stores the
results as unconfirmed relationships in the catalog.

Two complementary strategies are used:

    1. **Semantic match** — tables with columns assigned to the same
       identifier role (e.g. both have a ``policy_identifier``).
    2. **Key overlap** — key candidates whose value sets intersect
       (handled upstream by ``key_detector.cross_match_keys``; this module
       avoids duplicating those relationships).

The user-confirmation UI is handled in Flask routes (Step 8).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.data_layer.catalog import MetadataCatalog
from src.data_layer.models import (
    CatalogColumn,
    CatalogRelationship,
    CatalogTable,
    JoinType,
)
from src.data_layer.roles import RoleCategory, ROLE_REGISTRY, SemanticRoleRegistry
from src.data_layer.storage import StorageBackend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class JoinSuggestionConfig:
    """All tuneable thresholds for join suggestion."""

    sample_size: int = 1000
    min_match_rate: float = 0.10
    warn_match_rate: float = 0.50
    uniqueness_pk_threshold: float = 0.95


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def suggest_joins(
    catalog: MetadataCatalog,
    storage: StorageBackend,
    layer: str = "raw",
    config: Optional[JoinSuggestionConfig] = None,
    registry: Optional[SemanticRoleRegistry] = None,
    table_id_filter: Optional[str] = None,
) -> List[CatalogRelationship]:
    """Propose joins between cataloged tables based on shared semantic roles.

    For every pair of tables that share an identifier role, value overlap is
    tested on a sample and an unconfirmed ``CatalogRelationship`` is stored.
    Relationships already recorded in the catalog are skipped.

    Parameters
    ----------
    table_id_filter : str, optional
        If provided, only consider pairs involving this table ID (used by
        external_adapter for proactive join suggestion on a single table).

    Returns the list of newly created relationships, ranked by match rate
    (descending).
    """
    cfg = config or JoinSuggestionConfig()
    reg = registry or ROLE_REGISTRY

    tables = catalog.list_tables()
    if len(tables) < 2:
        return []

    # Build index: identifier_role → [(table, column)]
    role_index = _build_role_index(tables, reg)

    # Existing relationships (avoid duplicates)
    existing = _existing_pairs(catalog)

    new_rels: List[CatalogRelationship] = []

    for role, entries in role_index.items():
        if len(entries) < 2:
            continue

        for i, (t_a, c_a) in enumerate(entries):
            for t_b, c_b in entries[i + 1:]:
                if t_a.id == t_b.id:
                    continue

                if table_id_filter and (
                    t_a.id != table_id_filter and t_b.id != table_id_filter
                ):
                    continue

                pair_key = _canonical(t_a.id, c_a.column_name,
                                      t_b.id, c_b.column_name)
                if pair_key in existing:
                    logger.debug(
                        "Skipping existing relationship: %s.%s <-> %s.%s",
                        t_a.table_name, c_a.column_name,
                        t_b.table_name, c_b.column_name,
                    )
                    continue

                match_rate, join_type = _test_join(
                    storage, layer,
                    t_a, c_a, t_b, c_b,
                    cfg,
                )

                if match_rate < cfg.min_match_rate:
                    logger.debug(
                        "Low match rate %.2f for %s.%s <-> %s.%s — skipping",
                        match_rate, t_a.table_name, c_a.column_name,
                        t_b.table_name, c_b.column_name,
                    )
                    continue

                rel = catalog.add_relationship(
                    left_table_id=t_a.id,
                    right_table_id=t_b.id,
                    left_column=c_a.column_name,
                    right_column=c_b.column_name,
                    join_type=join_type,
                    match_rate=match_rate,
                    confirmed_by_user=False,
                )
                new_rels.append(rel)
                existing.add(pair_key)

                level = "warning" if match_rate < cfg.warn_match_rate else "info"
                getattr(logger, level)(
                    "Join suggested: %s.%s <-> %s.%s  role=%s  "
                    "match=%.2f  type=%s%s",
                    t_a.table_name, c_a.column_name,
                    t_b.table_name, c_b.column_name,
                    role, match_rate, join_type,
                    "  ** LOW MATCH **" if match_rate < cfg.warn_match_rate else "",
                )

    new_rels.sort(key=lambda r: r.match_rate, reverse=True)
    return new_rels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_role_index(
    tables: List[CatalogTable],
    registry: SemanticRoleRegistry,
) -> Dict[str, List[Tuple[CatalogTable, CatalogColumn]]]:
    """Map each identifier role to the (table, column) pairs that carry it."""
    identifier_roles = registry.roles_in_category(RoleCategory.IDENTIFIER)
    index: Dict[str, List[Tuple[CatalogTable, CatalogColumn]]] = {}

    for table in tables:
        for col in table.columns:
            if col.semantic_role and col.semantic_role in identifier_roles:
                index.setdefault(col.semantic_role, []).append((table, col))

    return index


def _existing_pairs(
    catalog: MetadataCatalog,
) -> Set[Tuple[str, str, str, str]]:
    """Return canonical keys for all existing relationships."""
    rels = catalog.get_relationships()
    return {
        _canonical(r.left_table_id, r.left_column,
                   r.right_table_id, r.right_column)
        for r in rels
    }


def _canonical(
    t1_id: str, c1: str, t2_id: str, c2: str
) -> Tuple[str, str, str, str]:
    """Deterministic key so (A, B) and (B, A) are treated as the same pair."""
    if (t1_id, c1) <= (t2_id, c2):
        return (t1_id, c1, t2_id, c2)
    return (t2_id, c2, t1_id, c1)


def _test_join(
    storage: StorageBackend,
    layer: str,
    table_a: CatalogTable,
    col_a: CatalogColumn,
    table_b: CatalogTable,
    col_b: CatalogColumn,
    config: JoinSuggestionConfig,
) -> Tuple[float, str]:
    """Test a proposed join by computing match rate and cardinality.

    Returns (match_rate, join_type_string).
    """
    vals_a = _read_column_values(
        storage, layer, table_a.table_name, col_a.column_name, config.sample_size
    )
    vals_b = _read_column_values(
        storage, layer, table_b.table_name, col_b.column_name, config.sample_size
    )

    match_rate = compute_match_rate(vals_a, vals_b)
    join_type = determine_cardinality(
        col_a, col_b, config.uniqueness_pk_threshold
    )

    return match_rate, join_type


def _read_column_values(
    storage: StorageBackend,
    layer: str,
    table_name: str,
    column_name: str,
    sample_size: int,
) -> Set[str]:
    """Read unique non-null values for a single column, capped at sample_size."""
    if not storage.table_exists(layer, table_name):
        return set()
    query = (
        f"SELECT DISTINCT [{column_name}] FROM [{table_name}] "
        f"WHERE [{column_name}] IS NOT NULL LIMIT {sample_size}"
    )
    df = storage.execute_query(layer, query)
    if df.empty:
        return set()
    return set(df.iloc[:, 0].astype(str).unique())


# ---------------------------------------------------------------------------
# Independently testable functions
# ---------------------------------------------------------------------------


def compute_match_rate(values_a: Set[str], values_b: Set[str]) -> float:
    """Symmetric overlap: |A ∩ B| / min(|A|, |B|).

    Returns 0.0 when either set is empty.
    """
    if not values_a or not values_b:
        return 0.0
    intersection = len(values_a & values_b)
    denominator = min(len(values_a), len(values_b))
    return round(intersection / denominator, 4)


def determine_cardinality(
    col_a: CatalogColumn,
    col_b: CatalogColumn,
    pk_threshold: float = 0.95,
) -> str:
    """Infer join cardinality from unique ratios.

    A column with unique_ratio >= pk_threshold is treated as a primary key
    (the "one" side).
    """
    a_pk = col_a.unique_ratio >= pk_threshold
    b_pk = col_b.unique_ratio >= pk_threshold
    if a_pk and b_pk:
        return JoinType.ONE_TO_ONE
    if a_pk:
        return JoinType.ONE_TO_MANY
    if b_pk:
        return JoinType.MANY_TO_ONE
    return JoinType.MANY_TO_MANY
