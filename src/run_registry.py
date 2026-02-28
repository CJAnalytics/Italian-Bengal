"""
Pipeline Run Registry (v4)

SQLite-backed persistent state storage for pipeline runs.

Replaces the in-memory _RUN_REGISTRY dict in pipeline.py.
The in-memory dict acts as a read-through cache; the SQLite table
(pipeline_run_states) provides durability across process restarts.

Two pause points (guardrail + modelling) make in-memory state unreliable.
This module ensures run state survives restarts and is accessible from
any worker process.

Usage:
    from src.run_registry import save_run, load_run, delete_run

    save_run(run_id, run_dict)
    run_dict = load_run(run_id)  # returns None if not found
    delete_run(run_id)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# In-process read-through cache
_CACHE: Dict[str, dict] = {}


def _get_session():
    """Get a SQLAlchemy session. Returns None if DB is unavailable."""
    try:
        from database import get_session
        return get_session()
    except Exception as exc:
        logger.warning("run_registry: DB session unavailable: %s", exc)
        return None


def save_run(run_id: str, run_dict: dict) -> None:
    """
    Persist run state to SQLite and update in-memory cache.

    If DB write fails, the in-memory cache still holds the state
    (degraded mode — state lost on restart, but run continues).
    """
    _CACHE[run_id] = run_dict

    session = _get_session()
    if session is None:
        return

    try:
        from database import PipelineRunState
        existing = session.query(PipelineRunState).filter_by(run_id=run_id).first()
        state_json = json.dumps(run_dict, default=str)
        status = run_dict.get("status", "pending")

        if existing:
            existing.status = status
            existing.state_json = state_json
            existing.updated_at = datetime.utcnow()
        else:
            session.add(PipelineRunState(
                run_id=run_id,
                status=status,
                state_json=state_json,
            ))
        session.commit()
    except Exception as exc:
        logger.warning("run_registry: DB write failed for %s: %s", run_id, exc)
        try:
            session.rollback()
        except Exception:
            pass


def load_run(run_id: str) -> Optional[dict]:
    """
    Load run state. Returns from in-memory cache first (O(1)),
    then falls back to SQLite (cross-process / post-restart).
    Returns None if not found.
    """
    if run_id in _CACHE:
        return _CACHE[run_id]

    session = _get_session()
    if session is None:
        return None

    try:
        from database import PipelineRunState
        row = session.query(PipelineRunState).filter_by(run_id=run_id).first()
        if row and row.state_json:
            run_dict = json.loads(row.state_json)
            _CACHE[run_id] = run_dict  # warm cache
            return run_dict
    except Exception as exc:
        logger.warning("run_registry: DB read failed for %s: %s", run_id, exc)

    return None


def delete_run(run_id: str) -> None:
    """Remove run from cache and database."""
    _CACHE.pop(run_id, None)

    session = _get_session()
    if session is None:
        return

    try:
        from database import PipelineRunState
        row = session.query(PipelineRunState).filter_by(run_id=run_id).first()
        if row:
            session.delete(row)
            session.commit()
    except Exception as exc:
        logger.warning("run_registry: DB delete failed for %s: %s", run_id, exc)
        try:
            session.rollback()
        except Exception:
            pass


def list_active_runs() -> list:
    """Return run_ids for runs with status not in ('complete', 'error')."""
    active = [rid for rid, r in _CACHE.items() if r.get("status") not in ("complete", "error")]

    session = _get_session()
    if session is None:
        return active

    try:
        from database import PipelineRunState
        rows = session.query(PipelineRunState).filter(
            PipelineRunState.status.notin_(["complete", "error"])
        ).all()
        db_ids = [r.run_id for r in rows]
        # Merge cache + DB (deduplicated)
        return list(set(active + db_ids))
    except Exception:
        return active
