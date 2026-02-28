"""
Semantic Role Assignment — map columns to roles from the registry.

Three heuristic families score each column against every candidate role:

    1. Name matching      — exact/substring match against role keyword aliases
    2. Data-pattern match — value distributions suggest specific roles
    3. Context signals    — grain and structure type shift probabilities

The highest-scoring role wins for each column.  All assignments are returned
with confidence so the UI can show them for user review.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_layer.models import CatalogColumn, GrainType, StructureType
from src.data_layer.roles import (
    ROLE_REGISTRY,
    RoleCategory,
    SemanticRoleRegistry,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RoleAssignmentConfig:
    """All tuneable thresholds for role assignment."""

    # Name-matching weights
    exact_match_score: int = 50
    substring_match_score: int = 30

    # Data-pattern weights
    pattern_score: int = 25

    # Context weights
    context_score: int = 15

    # Minimum confidence to assign (below this → unassigned)
    min_confidence: float = 0.15

    # Canadian postal code regex
    postal_code_re: str = r"^[A-Za-z]\d[A-Za-z]\s?\d[A-Za-z]\d$"

    # Date value thresholds
    date_past_years: int = 30
    date_future_years: int = 10

    # Numeric pattern thresholds
    large_round_min: float = 1000.0
    rate_relativity_max: float = 5.0
    lat_range: Tuple[float, float] = (41.0, 84.0)   # Canada approx
    lon_range: Tuple[float, float] = (-141.0, -52.0)

    @property
    def max_score(self) -> int:
        return (
            self.exact_match_score
            + self.pattern_score
            + self.context_score
        )


# ---------------------------------------------------------------------------
# Scoring functions (independently testable)
# ---------------------------------------------------------------------------


def score_name_match(
    column_name: str,
    registry: SemanticRoleRegistry,
    config: RoleAssignmentConfig,
) -> Dict[str, int]:
    """Score roles by matching column name against keyword aliases.

    Returns {role_name: score} for all roles that matched.
    """
    scores: Dict[str, int] = {}
    name_lower = column_name.lower().strip()
    name_tokens = set(re.split(r"[^a-zA-Z0-9]+", name_lower)) - {""}

    for role_name, category in registry.all_roles().items():
        for alias in registry.keywords_for(role_name):
            alias_lower = alias.lower()
            alias_tokens = set(re.split(r"[^a-zA-Z0-9]+", alias_lower)) - {""}

            if name_lower == alias_lower:
                scores[role_name] = max(
                    scores.get(role_name, 0), config.exact_match_score
                )
                break

            if alias_tokens and alias_tokens <= name_tokens:
                scores[role_name] = max(
                    scores.get(role_name, 0), config.exact_match_score
                )
                break

            if alias_lower in name_lower or name_lower in alias_lower:
                scores[role_name] = max(
                    scores.get(role_name, 0), config.substring_match_score
                )

    return scores


def score_data_pattern(
    series: pd.Series,
    data_type: str,
    config: RoleAssignmentConfig,
) -> Dict[str, int]:
    """Score roles by inspecting the actual data values.

    Returns {role_name: score} for roles whose value patterns match.
    """
    scores: Dict[str, int] = {}
    pts = config.pattern_score

    if series.dropna().empty:
        return scores

    if _is_date_like(series, data_type):
        date_role = _classify_date_values(series, config)
        if date_role:
            scores[date_role] = pts

    if _is_numeric_like(data_type):
        numeric_roles = _classify_numeric_values(series, config)
        for role in numeric_roles:
            scores[role] = pts

    if data_type.lower() in ("object", "string", "str"):
        text_roles = _classify_text_values(series, config)
        for role in text_roles:
            scores[role] = pts

    return scores


def score_context(
    role_name: str,
    category: Optional[RoleCategory],
    grain: Optional[str],
    structure: Optional[str],
    config: RoleAssignmentConfig,
) -> int:
    """Boost or suppress a role based on grain/structure context.

    Returns a score adjustment (positive = boost, negative = suppress).
    """
    pts = config.context_score
    boost = 0

    # Grain context
    if grain == GrainType.TRANSACTION:
        if role_name == "transaction_date":
            boost += pts
        elif role_name == "transaction_type":
            boost += pts
    elif grain == GrainType.OBJECT:
        if role_name == "property_address" or role_name == "vehicle_vin":
            boost += pts
    elif grain == GrainType.COVERAGE:
        if role_name == "coverage_type":
            boost += pts

    # Structure context
    if structure == StructureType.DIMENSION:
        if category == RoleCategory.DIMENSION:
            boost += pts // 2
        elif category == RoleCategory.MEASURE:
            boost -= pts // 2
    elif structure == StructureType.FACT:
        if category == RoleCategory.MEASURE:
            boost += pts // 2

    return boost


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def assign_roles(
    df: pd.DataFrame,
    catalog_columns: List[CatalogColumn],
    grain: Optional[str] = None,
    structure: Optional[str] = None,
    config: Optional[RoleAssignmentConfig] = None,
    registry: Optional[SemanticRoleRegistry] = None,
) -> List[CatalogColumn]:
    """Assign semantic roles to all columns and return updated copies.

    Parameters
    ----------
    df : pd.DataFrame
        Table data for value-pattern analysis.
    catalog_columns : list[CatalogColumn]
        Column metadata (from key/grain/structure steps).
    grain : str, optional
        Detected grain type (e.g. "policy", "transaction").
    structure : str, optional
        Detected structure type (e.g. "fact", "dimension").
    config : RoleAssignmentConfig, optional
    registry : SemanticRoleRegistry, optional
        Defaults to the module-level ROLE_REGISTRY singleton.

    Returns
    -------
    list[CatalogColumn]
        Copies with ``semantic_role`` and ``role_confidence`` updated.
    """
    cfg = config or RoleAssignmentConfig()
    reg = registry or ROLE_REGISTRY
    updated: List[CatalogColumn] = []

    for col in catalog_columns:
        series = df[col.column_name] if col.column_name in df.columns else None

        # Collect scores from all heuristics
        role_scores: Dict[str, int] = {}

        name_scores = score_name_match(col.column_name, reg, cfg)
        for role, pts in name_scores.items():
            role_scores[role] = role_scores.get(role, 0) + pts

        if series is not None:
            pattern_scores = score_data_pattern(series, col.data_type, cfg)
            for role, pts in pattern_scores.items():
                role_scores[role] = role_scores.get(role, 0) + pts

        for role in list(role_scores):
            cat = reg.category_of(role)
            ctx = score_context(role, cat, grain, structure, cfg)
            role_scores[role] = max(0, role_scores[role] + ctx)

        # Pick the winner
        if role_scores:
            best_role = max(role_scores, key=role_scores.get)  # type: ignore[arg-type]
            raw = role_scores[best_role]
            confidence = round(min(raw / cfg.max_score, 1.0), 4)
        else:
            best_role = None
            confidence = 0.0

        if confidence < cfg.min_confidence:
            best_role = None
            confidence = 0.0

        updated.append(
            col.model_copy(
                update={
                    "semantic_role": best_role,
                    "role_confidence": confidence,
                }
            )
        )

        if best_role:
            logger.debug(
                "Role assigned: col=%s role=%s conf=%.4f scores=%s",
                col.column_name,
                best_role,
                confidence,
                {r: s for r, s in sorted(
                    role_scores.items(), key=lambda x: -x[1]
                )[:3]},
            )

    return updated


# ---------------------------------------------------------------------------
# Data-pattern helpers
# ---------------------------------------------------------------------------


def _is_date_like(series: pd.Series, data_type: str) -> bool:
    dt = data_type.lower()
    if any(p in dt for p in ("datetime", "date", "timestamp")):
        return True
    if dt in ("object", "string", "str"):
        sample = series.dropna().head(10).astype(str)
        parsed = 0
        for val in sample:
            try:
                datetime.fromisoformat(val.replace("/", "-"))
                parsed += 1
            except (ValueError, TypeError):
                pass
        return parsed >= len(sample) * 0.5 if len(sample) > 0 else False
    return False


def _classify_date_values(
    series: pd.Series, config: RoleAssignmentConfig
) -> Optional[str]:
    """Heuristic: dates in past → loss/transaction; dates in future → expiry."""
    try:
        dates = pd.to_datetime(series.dropna(), errors="coerce").dropna()
    except Exception:
        return None
    if dates.empty:
        return None

    now = pd.Timestamp.now()
    median = dates.median()

    future_cutoff = now + pd.DateOffset(years=1)
    past_cutoff = now - pd.DateOffset(years=config.date_past_years)

    if median > future_cutoff:
        return "expiry_date"
    if median < now:
        return "loss_date"
    return "effective_date"


def _is_numeric_like(data_type: str) -> bool:
    dt = data_type.lower()
    return any(p in dt for p in ("int", "float", "decimal", "numeric"))


def _classify_numeric_values(
    series: pd.Series, config: RoleAssignmentConfig
) -> List[str]:
    """Classify numeric columns by value distribution."""
    roles: List[str] = []
    vals = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if vals.empty:
        return roles

    median = float(vals.median())
    mean = float(vals.mean())
    mn, mx = float(vals.min()), float(vals.max())

    # Large round numbers → premium or TIV
    if median >= config.large_round_min:
        if median >= 50000:
            roles.append("total_insured_value")
        else:
            roles.append("written_premium")

    # Small positive decimals → rate relativity
    if 0 < mn and mx <= config.rate_relativity_max and vals.dtype == np.float64:
        roles.append("rate_relativity")

    # Latitude range
    if config.lat_range[0] <= mn and mx <= config.lat_range[1]:
        if vals.dtype in (np.float64, np.float32):
            roles.append("latitude")

    # Longitude range
    if config.lon_range[0] <= mn and mx <= config.lon_range[1]:
        if mn < 0:
            roles.append("longitude")

    return roles


def _classify_text_values(
    series: pd.Series, config: RoleAssignmentConfig
) -> List[str]:
    """Classify text columns by value patterns."""
    roles: List[str] = []
    sample = series.dropna().head(20).astype(str)
    if sample.empty:
        return roles

    # Canadian postal code
    postal_re = re.compile(config.postal_code_re)
    postal_matches = sum(1 for v in sample if postal_re.match(v.strip()))
    if postal_matches >= len(sample) * 0.5:
        roles.append("postal_code")

    return roles
