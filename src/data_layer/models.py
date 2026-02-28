"""
Pydantic v2 models for the post-pipeline data modeling layer.

These models represent catalog metadata — tables, columns, and relationships
discovered after pipeline processing.  Conventions match schemas.py.

Note: GrainType here is distinct from schemas.GrainType which describes
pipeline-level grain (e.g. "policy", "transaction").  This GrainType captures
post-pipeline semantic grain (policy, coverage, transaction, …).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VALID_LAYERS = ("raw", "conformed", "published")


@dataclass
class DataLayerConfig:
    """Central configuration for the data layer — no magic numbers in code."""

    storage_dir: Path = field(default_factory=lambda: Path("data/data_layer"))
    catalog_db_name: str = "catalog.db"
    raw_db_name: str = "raw.db"
    conformed_db_name: str = "conformed.db"
    published_db_name: str = "published.db"

    sample_values_limit: int = 5

    @property
    def catalog_db_path(self) -> Path:
        return self.storage_dir / self.catalog_db_name

    def layer_db_path(self, layer: str) -> Path:
        db_map = {
            "raw": self.raw_db_name,
            "conformed": self.conformed_db_name,
            "published": self.published_db_name,
        }
        if layer not in db_map:
            raise ValueError(
                f"Unknown layer {layer!r}; expected one of {VALID_LAYERS}"
            )
        return self.storage_dir / db_map[layer]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TableStatus(str, Enum):
    PENDING_CLASSIFICATION = "pending_classification"
    CLASSIFIED = "classified"
    CONFORMED = "conformed"
    PUBLISHED = "published"


class GrainType(str, Enum):
    TRANSACTION = "transaction"
    COVERAGE = "coverage"
    OBJECT = "object"
    POLICY = "policy"
    AGGREGATE = "aggregate"
    UNKNOWN = "unknown"


class StructureType(str, Enum):
    FACT = "fact"
    DIMENSION = "dimension"
    FLAT_FILE = "flat_file"
    PIVOTED = "pivoted"


class JoinType(str, Enum):
    ONE_TO_ONE = "1:1"
    ONE_TO_MANY = "1:many"
    MANY_TO_ONE = "many:1"
    MANY_TO_MANY = "many:many"


# ---------------------------------------------------------------------------
# Catalog models
# ---------------------------------------------------------------------------


class CatalogColumn(BaseModel):
    """Metadata for a single column within a cataloged table."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    table_id: str
    column_name: str
    data_type: str = "unknown"
    semantic_role: Optional[str] = None
    role_confidence: float = Field(0.0, ge=0.0, le=1.0)
    null_pct: float = Field(0.0, ge=0.0, le=1.0)
    unique_count: int = Field(0, ge=0)
    unique_ratio: float = Field(0.0, ge=0.0, le=1.0)
    sample_values: List[str] = Field(default_factory=list)
    is_key_candidate: bool = False
    key_confidence: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator("role_confidence", "key_confidence")
    @classmethod
    def _round_confidence(cls, v: float) -> float:
        return round(v, 4)


class CatalogTable(BaseModel):
    """Metadata for a single table registered in the catalog."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_file: str = ""
    source_sheet: str = ""
    region_index: int = Field(0, ge=0)
    import_timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
    table_name: str
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    status: TableStatus = TableStatus.PENDING_CLASSIFICATION
    grain: Optional[str] = None
    grain_confidence: float = Field(0.0, ge=0.0, le=1.0)
    structure_type: Optional[str] = None
    structure_confidence: float = Field(0.0, ge=0.0, le=1.0)
    refresh_cadence: Optional[str] = None
    last_refresh: Optional[str] = None
    prior_settings_json: Optional[Dict[str, Any]] = None

    columns: List[CatalogColumn] = Field(default_factory=list)


class CatalogRelationship(BaseModel):
    """A detected or confirmed join relationship between two catalog tables."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    left_table_id: str
    right_table_id: str
    left_column: str
    right_column: str
    join_type: str = JoinType.ONE_TO_MANY
    match_rate: float = Field(0.0, ge=0.0, le=1.0)
    confirmed_by_user: bool = False
    created_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
