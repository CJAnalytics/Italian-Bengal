"""
External Data Integration — ingest non-insurance files with relaxed heuristics.

External uploads follow the same classify → role → join flow as internal
imports, but with three key differences:

    1. **Relaxed domain heuristics** — insurance-specific naming patterns
       and entity groups are down-weighted so generic data (demographics,
       geospatial, third-party) is not mis-classified.
    2. **Manual role assignment emphasis** — lower auto-assign confidence
       threshold means more columns are flagged for user review.
    3. **Proactive join suggestion** — after registration the system
       immediately looks for value overlap with existing catalog tables.

Only file upload is supported today.  An ``ExternalAPIAdapter`` protocol
is defined for future API-based connectors but left unimplemented.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.data_layer.catalog import MetadataCatalog
from src.data_layer.grain_detector import GrainDetectionConfig, detect_grain
from src.data_layer.join_suggester import JoinSuggestionConfig, suggest_joins
from src.data_layer.key_detector import KeyDetectionConfig, detect_keys
from src.data_layer.models import CatalogRelationship, CatalogTable, DataLayerConfig
from src.data_layer.role_assigner import RoleAssignmentConfig, assign_roles
from src.data_layer.storage import StorageBackend
from src.data_layer.structure_classifier import (
    StructureClassificationConfig,
    classify_structure,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration — relaxed defaults for external data
# ---------------------------------------------------------------------------


@dataclass
class ExternalAdapterConfig:
    """Relaxed heuristic overrides for non-insurance external data."""

    key_config: KeyDetectionConfig = field(default_factory=lambda: KeyDetectionConfig(
        naming_patterns=("id", "identifier", "key", "code", "number", "num", "no"),
        auto_classify_min=50,
        review_min=20,
        cross_match_overlap_min=0.30,
    ))

    grain_config: GrainDetectionConfig = field(default_factory=GrainDetectionConfig)

    structure_config: StructureClassificationConfig = field(
        default_factory=lambda: StructureClassificationConfig(
            fact_row_count_min=10,
            dim_row_count_max=50_000,
            auto_classify_threshold=0.55,
            entity_groups=(
                ("id", "identifier", "key", "code"),
                ("name", "label", "description", "category"),
                ("amount", "value", "count", "total", "sum"),
                ("date", "time", "year", "month", "period"),
                ("region", "area", "zone", "postal", "zip", "country", "city"),
            ),
        )
    )

    role_config: RoleAssignmentConfig = field(
        default_factory=lambda: RoleAssignmentConfig(
            exact_match_score=40,
            substring_match_score=20,
            pattern_score=15,
            context_score=10,
            min_confidence=0.25,
        )
    )

    join_config: JoinSuggestionConfig = field(
        default_factory=lambda: JoinSuggestionConfig(
            min_match_rate=0.05,
            warn_match_rate=0.30,
        )
    )

    source_tag: str = "external"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ExternalIngestionResult:
    """Summary of an external file ingestion."""

    table: CatalogTable
    keys_detected: int
    roles_assigned: int
    roles_needing_review: int
    join_suggestions: List[CatalogRelationship] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# File reading helpers
# ---------------------------------------------------------------------------


def read_external_file(path: Path) -> pd.DataFrame:
    """Read a CSV or Excel file into a DataFrame.

    Raises ValueError for unsupported formats.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def ingest_external(
    df: pd.DataFrame,
    table_name: str,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    *,
    source_file: str = "",
    config: Optional[ExternalAdapterConfig] = None,
) -> ExternalIngestionResult:
    """Ingest an external DataFrame through the full classify/role/join flow.

    Parameters
    ----------
    df : pd.DataFrame
        The external data to ingest.
    table_name : str
        Logical name for the table in the catalog.
    catalog : MetadataCatalog
        Active catalog instance.
    storage : StorageBackend
        Active storage backend.
    source_file : str
        Original filename (for provenance tracking).
    config : ExternalAdapterConfig, optional
        Relaxed threshold overrides.

    Returns
    -------
    ExternalIngestionResult with counts and any join suggestions.
    """
    cfg = config or ExternalAdapterConfig()
    warnings: List[str] = []

    # 1. Write to raw layer
    storage.write_table("raw", table_name, df)

    # 2. Register in catalog
    table = catalog.register_table(
        df,
        table_name=table_name,
        source_file=source_file or f"{cfg.source_tag}:{table_name}",
    )
    logger.info(
        "External table registered: %s (%d rows, %d cols)",
        table_name, len(df), len(df.columns),
    )

    # 3. Detect keys (relaxed thresholds)
    key_cols = detect_keys(df, table.columns, config=cfg.key_config)
    keys_detected = 0
    for col in key_cols:
        if col.is_key_candidate:
            keys_detected += 1
        catalog.update_column_key(col.id, col.is_key_candidate, col.key_confidence)

    # Refresh table after key updates
    table = catalog.get_table(table.id)

    # 4. Detect grain
    grain_type, grain_conf = detect_grain(df, table, table.columns, config=cfg.grain_config)
    catalog.update_table_grain(table.id, grain_type.value, grain_conf)

    if grain_conf < 0.50:
        warnings.append(
            f"Grain confidence low ({grain_conf:.0%}) "
            f"— manual review recommended"
        )

    # 5. Classify structure (relaxed thresholds)
    struct_type, struct_conf = classify_structure(
        df, table, table.columns, config=cfg.structure_config,
    )
    catalog.update_table_structure(table.id, struct_type.value, struct_conf)

    if struct_conf < 0.50:
        warnings.append(
            f"Structure confidence low ({struct_conf:.0%}) "
            f"— manual review recommended"
        )

    # 6. Assign roles (relaxed — more columns flagged for review)
    table = catalog.get_table(table.id)
    role_cols = assign_roles(
        df,
        table.columns,
        grain=table.grain,
        structure=table.structure_type,
        config=cfg.role_config,
    )
    roles_assigned = 0
    roles_needing_review = 0
    for col in role_cols:
        if col.semantic_role:
            roles_assigned += 1
            if col.role_confidence < 0.50:
                roles_needing_review += 1
        else:
            roles_needing_review += 1
        catalog.update_column_role(col.id, col.semantic_role or "", col.role_confidence)

    if roles_needing_review > 0:
        warnings.append(
            f"{roles_needing_review} column(s) need manual role assignment"
        )

    # 7. Proactive join suggestion against existing catalog
    join_suggestions = suggest_joins(
        catalog, storage, config=cfg.join_config, table_id_filter=table.id,
    )

    if join_suggestions:
        logger.info(
            "Proactive join suggestions for %s: %d found",
            table_name, len(join_suggestions),
        )
    else:
        warnings.append("No join candidates found with existing catalog tables")

    # 8. Refresh table from catalog (now fully populated)
    table = catalog.get_table(table.id)

    for w in warnings:
        logger.warning("External ingestion [%s]: %s", table_name, w)

    return ExternalIngestionResult(
        table=table,
        keys_detected=keys_detected,
        roles_assigned=roles_assigned,
        roles_needing_review=roles_needing_review,
        join_suggestions=join_suggestions,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# API adapter interface (future — not implemented)
# ---------------------------------------------------------------------------


class ExternalAPIAdapter(ABC):
    """Protocol for future API-based external data connectors.

    Implementations would handle authentication, pagination, and
    transformation to DataFrame before passing to ``ingest_external``.
    """

    @abstractmethod
    def fetch(self, endpoint: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """Fetch data from the external API and return as DataFrame."""

    @abstractmethod
    def test_connection(self) -> bool:
        """Verify the external API is reachable and credentials are valid."""
