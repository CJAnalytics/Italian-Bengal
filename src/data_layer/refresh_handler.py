"""
Refresh Handling — detect re-uploads and reuse / re-detect settings.

When a new file is imported, this module determines whether it is a
refresh of an existing catalog table.  Detection uses three signals:

    1. **Filename similarity** — Jaccard similarity on filename tokens.
    2. **Sheet-name match** — exact sheet-name equality.
    3. **Column-name overlap** — Jaccard similarity on column-name sets.

If the combined confidence exceeds a threshold, the system can reuse
grain, structure, semantic-role, and relationship settings from the
prior import, replace the raw data, re-validate, and rebuild
conformed views.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pandas as pd

from src.data_layer.catalog import MetadataCatalog
from src.data_layer.conformed_generator import generate_conformed
from src.data_layer.models import CatalogTable, DataLayerConfig, TableStatus
from src.data_layer.storage import StorageBackend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RefreshConfig:
    """Tunable thresholds for refresh detection — no magic numbers."""

    filename_weight: float = 0.30
    sheet_weight: float = 0.20
    column_weight: float = 0.50

    match_threshold: float = 0.60

    column_drift_warn: float = 0.15


# ---------------------------------------------------------------------------
# Detection helpers (independently testable)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenise(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text)}


def score_filename(new_name: str, existing_name: str) -> float:
    """Jaccard similarity on filename tokens."""
    a = _tokenise(new_name)
    b = _tokenise(existing_name)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_sheet(new_sheet: str, existing_sheet: str) -> float:
    """Exact match on sheet name (case-insensitive)."""
    if not new_sheet and not existing_sheet:
        return 1.0
    return 1.0 if new_sheet.strip().lower() == existing_sheet.strip().lower() else 0.0


def score_columns(new_cols: List[str], existing_cols: List[str]) -> float:
    """Jaccard similarity on column-name sets (lowercased)."""
    a = {c.lower().strip() for c in new_cols}
    b = {c.lower().strip() for c in existing_cols}
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class RefreshMatch:
    """Result of refresh detection — wraps the matched table + confidence."""

    prior_table: CatalogTable
    confidence: float
    filename_score: float
    sheet_score: float
    column_score: float
    column_drift: float = 0.0


def detect_refresh(
    new_file: str,
    new_sheet: str,
    new_columns: List[str],
    catalog: MetadataCatalog,
    config: Optional[RefreshConfig] = None,
) -> Optional[RefreshMatch]:
    """Check if an incoming file matches a previously imported table.

    Parameters
    ----------
    new_file : str
        Filename (or path) of the new upload.
    new_sheet : str
        Sheet name (empty string for CSV).
    new_columns : list[str]
        Column names from the new file.
    catalog : MetadataCatalog
        Active catalog instance.
    config : RefreshConfig, optional
        Threshold overrides.

    Returns
    -------
    RefreshMatch if a match is found above the threshold, else None.
    """
    cfg = config or RefreshConfig()
    tables = catalog.list_tables()
    if not tables:
        return None

    best: Optional[RefreshMatch] = None

    for table in tables:
        existing_cols = [c.column_name for c in table.columns]

        fn_score = score_filename(new_file, table.source_file)
        sh_score = score_sheet(new_sheet, table.source_sheet)
        col_score = score_columns(new_columns, existing_cols)

        combined = (
            cfg.filename_weight * fn_score
            + cfg.sheet_weight * sh_score
            + cfg.column_weight * col_score
        )

        if combined >= cfg.match_threshold:
            old_set = {c.lower().strip() for c in existing_cols}
            new_set = {c.lower().strip() for c in new_columns}
            union = old_set | new_set
            drift = 1.0 - (len(old_set & new_set) / len(union)) if union else 0.0

            match = RefreshMatch(
                prior_table=table,
                confidence=round(combined, 4),
                filename_score=round(fn_score, 4),
                sheet_score=round(sh_score, 4),
                column_score=round(col_score, 4),
                column_drift=round(drift, 4),
            )

            if best is None or combined > best.confidence:
                best = match

    if best:
        logger.info(
            "Refresh match detected: table=%s confidence=%.2f drift=%.2f",
            best.prior_table.table_name,
            best.confidence,
            best.column_drift,
        )
        if best.column_drift > cfg.column_drift_warn:
            logger.warning(
                "Column drift %.2f exceeds warning threshold %.2f for %s",
                best.column_drift,
                cfg.column_drift_warn,
                best.prior_table.table_name,
            )

    return best


def execute_refresh(
    df: pd.DataFrame,
    prior_table: CatalogTable,
    catalog: MetadataCatalog,
    storage: StorageBackend,
    *,
    reuse_settings: bool = True,
    redetect: bool = False,
    config: Optional[DataLayerConfig] = None,
) -> CatalogTable:
    """Replace raw data for *prior_table* and rebuild the conformed layer.

    Parameters
    ----------
    df : pd.DataFrame
        New data that replaces the old raw table.
    prior_table : CatalogTable
        The existing catalog entry being refreshed.
    catalog : MetadataCatalog
        Active catalog instance.
    storage : StorageBackend
        Active storage backend.
    reuse_settings : bool
        If True, carry forward grain, structure, and role assignments.
    redetect : bool
        If True, re-run detection (grain, structure, roles) on the new data.
    config : DataLayerConfig, optional
        Override data-layer config.

    Returns
    -------
    Updated CatalogTable.
    """
    table_name = prior_table.table_name
    table_id = prior_table.id

    # 1. Replace raw data
    storage.write_table("raw", table_name, df)
    logger.info("Raw data replaced: table=%s rows=%d", table_name, len(df))

    # 2. Update row/col counts
    catalog._conn.execute(
        "UPDATE catalog_tables SET row_count = ?, col_count = ? WHERE id = ?",
        (len(df), len(df.columns), table_id),
    )
    catalog._conn.commit()

    # 3. Refresh column statistics
    _refresh_column_stats(df, prior_table, catalog, reuse_settings)

    # 4. Re-detect if requested
    if redetect:
        _redetect_classifications(df, prior_table, catalog, storage)

    # 5. Rebuild conformed layer for this table
    generate_conformed(catalog, storage, table_id_filter=table_id)

    # 6. Update last_refresh timestamp
    from datetime import datetime

    now = datetime.utcnow().isoformat()
    catalog._conn.execute(
        "UPDATE catalog_tables SET last_refresh = ? WHERE id = ?",
        (now, table_id),
    )
    catalog._conn.commit()

    updated = catalog.get_table(table_id)
    logger.info("Refresh complete: table=%s last_refresh=%s", table_name, now)
    return updated


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _refresh_column_stats(
    df: pd.DataFrame,
    prior_table: CatalogTable,
    catalog: MetadataCatalog,
    reuse_settings: bool,
) -> None:
    """Update column statistics; carry forward roles/keys if reuse_settings."""
    old_cols = {c.column_name: c for c in prior_table.columns}
    row_count = len(df)

    for col_name in df.columns:
        series = df[col_name]
        unique_ct = int(series.nunique())
        null_pct = round(float(series.isna().mean()), 4) if row_count > 0 else 0.0
        unique_ratio = round(unique_ct / row_count, 4) if row_count > 0 else 0.0
        unique_ratio = min(unique_ratio, 1.0)

        old = old_cols.get(str(col_name))
        if old:
            catalog._conn.execute(
                """UPDATE catalog_columns
                   SET null_pct = ?, unique_count = ?, unique_ratio = ?,
                       data_type = ?
                   WHERE id = ?""",
                (null_pct, unique_ct, unique_ratio, str(series.dtype), old.id),
            )
        else:
            from src.data_layer.models import CatalogColumn

            new_col = CatalogColumn(
                table_id=prior_table.id,
                column_name=str(col_name),
                data_type=str(series.dtype),
                null_pct=null_pct,
                unique_count=unique_ct,
                unique_ratio=unique_ratio,
            )
            catalog._insert_column(new_col)
            logger.info("New column added during refresh: %s", col_name)

    dropped = set(old_cols.keys()) - {str(c) for c in df.columns}
    for col_name in dropped:
        logger.warning("Column missing in refresh: %s (keeping metadata)", col_name)

    catalog._conn.commit()


def _redetect_classifications(
    df: pd.DataFrame,
    prior_table: CatalogTable,
    catalog: MetadataCatalog,
    storage: StorageBackend,
) -> None:
    """Re-run grain, structure, key, and role detection on refreshed data."""
    from src.data_layer.grain_detector import detect_grain
    from src.data_layer.key_detector import detect_keys
    from src.data_layer.role_assigner import assign_roles
    from src.data_layer.structure_classifier import classify_structure

    table_id = prior_table.id
    table = catalog.get_table(table_id)

    key_cols = detect_keys(df, table.columns)
    for col in key_cols:
        catalog.update_column_key(col.id, col.is_key_candidate, col.key_confidence)

    table = catalog.get_table(table_id)

    grain_type, grain_conf = detect_grain(df, table, table.columns)
    catalog.update_table_grain(table_id, grain_type.value, grain_conf)

    struct_type, struct_conf = classify_structure(df, table, table.columns)
    catalog.update_table_structure(table_id, struct_type.value, struct_conf)

    table = catalog.get_table(table_id)
    role_cols = assign_roles(
        df,
        table.columns,
        grain=table.grain,
        structure=table.structure_type,
    )
    for col in role_cols:
        catalog.update_column_role(col.id, col.semantic_role or "", col.role_confidence)

    catalog.update_table_status(table_id, TableStatus.CLASSIFIED)
    logger.info("Re-detection complete for table=%s", prior_table.table_name)
