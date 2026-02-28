"""
Conformed Layer Generation — transform raw tables into analysis-ready form.

Operations performed per table (based on structure classification):

    1. **Flat files** → decompose into separate fact + dimension tables.
    2. **Pivoted data** → melt (normalise) into long form.
    3. **All tables** → write to the conformed layer with semantic-role
       column aliases applied via SQL views.
    4. **Confirmed joins** → generate pre-joined SQL views for the
       analytics platform.

All conformed tables are registered in the catalog with status ``conformed``.
View definitions are stored so they can be rebuilt on refresh.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.data_layer.catalog import MetadataCatalog
from src.data_layer.models import (
    CatalogColumn,
    CatalogTable,
    StructureType,
    TableStatus,
)
from src.data_layer.roles import RoleCategory, ROLE_REGISTRY, SemanticRoleRegistry
from src.data_layer.storage import StorageBackend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ConformedConfig:
    """Tuneable settings for conformed-layer generation."""

    source_layer: str = "raw"
    target_layer: str = "conformed"
    view_prefix: str = "v_"
    join_view_prefix: str = "vj_"
    melt_value_col: str = "value"
    melt_variable_col: str = "variable"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def generate_conformed(
    catalog: MetadataCatalog,
    storage: StorageBackend,
    config: Optional[ConformedConfig] = None,
    registry: Optional[SemanticRoleRegistry] = None,
    table_id_filter: Optional[str] = None,
) -> List[str]:
    """Produce the conformed layer from raw tables + catalog metadata.

    Parameters
    ----------
    table_id_filter : str, optional
        If provided, only process the table with this catalog ID
        (used by refresh_handler to rebuild a single table).

    Returns a list of conformed table/view names that were created.
    """
    cfg = config or ConformedConfig()
    reg = registry or ROLE_REGISTRY
    created: List[str] = []

    if table_id_filter:
        t = catalog.get_table(table_id_filter)
        tables = [t] if t else []
    else:
        tables = catalog.list_tables()

    for table in tables:
        if not storage.table_exists(cfg.source_layer, table.table_name):
            logger.warning(
                "Raw table %s not found in %s layer — skipping",
                table.table_name, cfg.source_layer,
            )
            continue

        df = storage.read_table(cfg.source_layer, table.table_name)
        structure = table.structure_type

        if structure == StructureType.FLAT_FILE:
            names = _decompose_flat(df, table, catalog, storage, cfg, reg)
            created.extend(names)
        elif structure == StructureType.PIVOTED:
            name = _normalise_pivoted(df, table, catalog, storage, cfg, reg)
            if name:
                created.append(name)
        else:
            name = _write_conformed(df, table, catalog, storage, cfg)
            if name:
                created.append(name)

        # Semantic-alias view on every conformed table
        for tbl_name in created:
            if tbl_name.startswith(cfg.view_prefix):
                continue
            _create_alias_view(tbl_name, catalog, storage, cfg, reg)

    # Join views for confirmed relationships
    join_views = _create_join_views(catalog, storage, cfg)
    created.extend(join_views)

    logger.info("Conformed generation complete: %d objects created", len(created))
    return created


# ---------------------------------------------------------------------------
# Flat-file decomposition
# ---------------------------------------------------------------------------


def decompose_flat_file(
    df: pd.DataFrame,
    table: CatalogTable,
    registry: SemanticRoleRegistry,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Split a flat file into fact and dimension DataFrames.

    Independently testable — no storage or catalog writes.

    Returns (fact_df, dim_df, fact_col_names, dim_col_names).
    """
    measure_roles = registry.roles_in_category(RoleCategory.MEASURE)
    identifier_roles = registry.roles_in_category(RoleCategory.IDENTIFIER)
    date_roles = registry.roles_in_category(RoleCategory.DATE)

    fact_cols: List[str] = []
    dim_cols: List[str] = []
    key_cols: List[str] = []

    for col in table.columns:
        role = col.semantic_role
        if col.is_key_candidate:
            key_cols.append(col.column_name)
        if role in measure_roles or role in date_roles:
            fact_cols.append(col.column_name)
        elif role in identifier_roles:
            fact_cols.append(col.column_name)
            dim_cols.append(col.column_name)
        else:
            dim_cols.append(col.column_name)

    # Keys appear in both tables as the join column
    for kc in key_cols:
        if kc not in fact_cols:
            fact_cols.append(kc)
        if kc not in dim_cols:
            dim_cols.append(kc)

    fact_cols = _dedup_preserve_order(fact_cols)
    dim_cols = _dedup_preserve_order(dim_cols)

    fact_df = df[[c for c in fact_cols if c in df.columns]].copy()
    dim_df = df[[c for c in dim_cols if c in df.columns]].drop_duplicates().copy()

    return fact_df, dim_df, fact_cols, dim_cols


def _decompose_flat(
    df: pd.DataFrame,
    table: CatalogTable,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    cfg: ConformedConfig,
    reg: SemanticRoleRegistry,
) -> List[str]:
    """Decompose and persist a flat file as fact + dimension tables."""
    fact_df, dim_df, _, _ = decompose_flat_file(df, table, reg)

    fact_name = f"{table.table_name}_fact"
    dim_name = f"{table.table_name}_dim"
    names: List[str] = []

    if not fact_df.empty:
        storage.write_table(cfg.target_layer, fact_name, fact_df)
        _register_conformed(catalog, fact_df, fact_name, table)
        names.append(fact_name)
        logger.info("Flat → fact: %s (%d rows)", fact_name, len(fact_df))

    if not dim_df.empty:
        storage.write_table(cfg.target_layer, dim_name, dim_df)
        _register_conformed(catalog, dim_df, dim_name, table)
        names.append(dim_name)
        logger.info("Flat → dim: %s (%d rows)", dim_name, len(dim_df))

    catalog.update_table_status(table.id, TableStatus.CONFORMED)
    return names


# ---------------------------------------------------------------------------
# Pivoted normalisation
# ---------------------------------------------------------------------------


def normalise_pivoted(
    df: pd.DataFrame,
    table: CatalogTable,
) -> pd.DataFrame:
    """Melt a pivoted table into long form.

    Independently testable — no storage or catalog writes.
    Text/categorical columns become id_vars; numeric columns with
    data-value-like headers (years, months, levels) are melted.
    """
    text_types = ("object", "string", "str", "category")
    id_cols = [
        c.column_name for c in table.columns
        if c.data_type.lower() in text_types
    ]
    value_cols = [c for c in df.columns if c not in id_cols]

    if not value_cols:
        return df

    melted = pd.melt(
        df,
        id_vars=[c for c in id_cols if c in df.columns],
        value_vars=[c for c in value_cols if c in df.columns],
        var_name="variable",
        value_name="value",
    )
    return melted


def _normalise_pivoted(
    df: pd.DataFrame,
    table: CatalogTable,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    cfg: ConformedConfig,
    reg: SemanticRoleRegistry,
) -> Optional[str]:
    """Normalise and persist a pivoted table."""
    melted = normalise_pivoted(df, table)
    out_name = f"{table.table_name}_normalised"

    storage.write_table(cfg.target_layer, out_name, melted)
    _register_conformed(catalog, melted, out_name, table)
    catalog.update_table_status(table.id, TableStatus.CONFORMED)

    logger.info(
        "Pivoted → normalised: %s (%d rows from %d)",
        out_name, len(melted), len(df),
    )
    return out_name


# ---------------------------------------------------------------------------
# Pass-through conformed write
# ---------------------------------------------------------------------------


def _write_conformed(
    df: pd.DataFrame,
    table: CatalogTable,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    cfg: ConformedConfig,
) -> Optional[str]:
    """Write a fact/dimension table as-is to the conformed layer."""
    out_name = table.table_name
    storage.write_table(cfg.target_layer, out_name, df)
    catalog.update_table_status(table.id, TableStatus.CONFORMED)
    logger.info("Conformed: %s (%d rows)", out_name, len(df))
    return out_name


# ---------------------------------------------------------------------------
# Semantic-alias views
# ---------------------------------------------------------------------------


def _create_alias_view(
    table_name: str,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    cfg: ConformedConfig,
    reg: SemanticRoleRegistry,
) -> Optional[str]:
    """Create a SQL view that renames columns to their semantic roles."""
    cat_table = catalog.get_table_by_name(table_name)
    if cat_table is None:
        return None

    aliases: List[str] = []
    for col in cat_table.columns:
        if col.semantic_role:
            aliases.append(f"[{col.column_name}] AS [{col.semantic_role}]")
        else:
            aliases.append(f"[{col.column_name}]")

    if not aliases:
        return None

    view_name = f"{cfg.view_prefix}{table_name}"
    select = ", ".join(aliases)
    query = f"SELECT {select} FROM [{table_name}]"

    storage.create_view(cfg.target_layer, view_name, query)
    logger.info("Alias view: %s", view_name)
    return view_name


# ---------------------------------------------------------------------------
# Join views
# ---------------------------------------------------------------------------


def _create_join_views(
    catalog: MetadataCatalog,
    storage: StorageBackend,
    cfg: ConformedConfig,
) -> List[str]:
    """Create a pre-joined view for each confirmed relationship."""
    rels = catalog.get_relationships(confirmed_only=True)
    views: List[str] = []

    for rel in rels:
        left = catalog.get_table(rel.left_table_id)
        right = catalog.get_table(rel.right_table_id)
        if left is None or right is None:
            continue

        left_name = left.table_name
        right_name = right.table_name

        if not storage.table_exists(cfg.target_layer, left_name):
            continue
        if not storage.table_exists(cfg.target_layer, right_name):
            continue

        # Build SELECT with qualified column names to avoid ambiguity
        left_cols = [
            f"L.[{c.column_name}]" for c in left.columns
        ]
        right_cols = [
            f"R.[{c.column_name}] AS [{right_name}_{c.column_name}]"
            for c in right.columns
            if c.column_name != rel.right_column
        ]
        all_cols = ", ".join(left_cols + right_cols)

        view_name = f"{cfg.join_view_prefix}{left_name}__{right_name}"
        query = (
            f"SELECT {all_cols} "
            f"FROM [{left_name}] L "
            f"LEFT JOIN [{right_name}] R "
            f"ON L.[{rel.left_column}] = R.[{rel.right_column}]"
        )

        storage.create_view(cfg.target_layer, view_name, query)
        views.append(view_name)
        logger.info(
            "Join view: %s (on %s = %s)",
            view_name, rel.left_column, rel.right_column,
        )

    return views


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _register_conformed(
    catalog: MetadataCatalog,
    df: pd.DataFrame,
    table_name: str,
    source_table: CatalogTable,
) -> CatalogTable:
    """Register a newly created conformed table in the catalog."""
    return catalog.register_table(
        df,
        table_name=table_name,
        source_file=source_table.source_file,
        source_sheet=source_table.source_sheet,
        region_index=source_table.region_index,
    )


def _dedup_preserve_order(items: List[str]) -> List[str]:
    """Remove duplicates while preserving insertion order."""
    seen: set = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
