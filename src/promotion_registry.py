"""
Promotion registry for output tables.

Tracks the current (promoted) table per detected table_type.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, Optional

logger = logging.getLogger(__name__)


def _get_session():
    try:
        from database import get_session
        return get_session()
    except Exception as exc:
        logger.warning("promotion_registry: DB session unavailable: %s", exc)
        return None


def get_current_promotions(
    table_types: Optional[Iterable[str]] = None,
) -> Dict[str, dict]:
    """Return mapping: table_type -> promotion dict (current only)."""
    session = _get_session()
    if session is None:
        return {}

    try:
        from database import PipelineTablePromotion

        q = session.query(PipelineTablePromotion).filter(
            PipelineTablePromotion.is_current.is_(True)
        )
        if table_types:
            q = q.filter(PipelineTablePromotion.table_type.in_(list(table_types)))

        rows = q.all()
        result: Dict[str, dict] = {}
        for row in rows:
            result[row.table_type] = {
                "table_type": row.table_type,
                "table_type_label": row.table_type_label,
                "table_name": row.table_name,
                "run_id": row.run_id,
                "source_id": row.source_id,
                "promoted_at": row.promoted_at.isoformat() if row.promoted_at else None,
                "is_current": bool(row.is_current),
            }
        return result
    except Exception as exc:
        logger.warning("promotion_registry: read failed: %s", exc)
        return {}
    finally:
        try:
            session.close()
        except Exception:
            pass


def is_current_promotion(table_type: str, table_name: str) -> bool:
    """Return True if the given table is current for its type."""
    if not table_type or not table_name:
        return False
    current = get_current_promotions([table_type]).get(table_type)
    return bool(current and current.get("table_name") == table_name)


def set_current_promotion(
    table_type: str,
    table_name: str,
    run_id: str,
    source_id: str = "",
    table_type_label: Optional[str] = None,
) -> Optional[dict]:
    """Mark a table as the current version for its type."""
    if not table_type or not table_name or not run_id:
        return None

    session = _get_session()
    if session is None:
        return None

    try:
        from database import PipelineTablePromotion

        # Clear existing current for this type
        session.query(PipelineTablePromotion).filter(
            PipelineTablePromotion.table_type == table_type,
            PipelineTablePromotion.is_current.is_(True),
        ).update({"is_current": False})

        row = PipelineTablePromotion(
            table_type=table_type,
            table_type_label=table_type_label,
            table_name=table_name,
            run_id=run_id,
            source_id=source_id,
            is_current=True,
        )
        session.add(row)
        session.commit()

        return {
            "table_type": table_type,
            "table_type_label": table_type_label,
            "table_name": table_name,
            "run_id": run_id,
            "source_id": source_id,
            "promoted_at": row.promoted_at.isoformat() if row.promoted_at else None,
            "is_current": True,
        }
    except Exception as exc:
        session.rollback()
        logger.warning("promotion_registry: write failed: %s", exc)
        return None
    finally:
        try:
            session.close()
        except Exception:
            pass
