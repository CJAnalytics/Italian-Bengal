"""
Import service: preview cache, cleaning, melting, persistence, and import logs.
"""
from __future__ import annotations

import datetime
import io
import json
import os
import re
import threading
import uuid
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from database import ImportJob, ImportLog, ImportRow


PREVIEW_TTL_SECONDS = int(os.getenv("IMPORT_PREVIEW_TTL_SECONDS", "600"))
PREVIEW_SAMPLE_ROWS = int(os.getenv("IMPORT_PREVIEW_SAMPLE_ROWS", "20"))
PREVIEW_MAX_ROWS = int(os.getenv("IMPORT_PREVIEW_MAX_ROWS", "500000"))
PREVIEW_STORED_RECORDS_MAX = int(os.getenv("IMPORT_PREVIEW_STORED_RECORDS_MAX", "100000"))
MAX_WAREHOUSE_ROWS = int(os.getenv("IMPORT_MAX_WAREHOUSE_ROWS", "500000"))
SUGGEST_PLAN_LIMIT_PER_HOUR = int(os.getenv("IMPORT_SUGGEST_LIMIT_PER_HOUR", "20"))

_preview_cache: Dict[str, Dict[str, Any]] = {}
_preview_lock = threading.Lock()
_suggest_rate: Dict[str, Dict[str, int]] = {}
_suggest_lock = threading.Lock()


# ---------------------------------------------------------------------------
# UploadStore: abstracted temp file storage for large imports
# ---------------------------------------------------------------------------


class UploadStore:
    """Interface for persisting uploaded file bytes between preview and confirm."""
    def save(self, preview_id: str, file_bytes: bytes) -> str:
        raise NotImplementedError
    def load(self, preview_id: str) -> Optional[bytes]:
        raise NotImplementedError
    def delete(self, preview_id: str) -> None:
        raise NotImplementedError
    def cleanup_stale(self, max_age_seconds: int) -> int:
        raise NotImplementedError


class LocalUploadStore(UploadStore):
    """Stores uploaded file bytes on local disk under tmp/imports/."""
    def __init__(self, base_dir: Optional[str] = None):
        self._base = base_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp", "imports")
        os.makedirs(self._base, exist_ok=True)

    def _path(self, preview_id: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", preview_id)
        return os.path.join(self._base, safe)

    def save(self, preview_id: str, file_bytes: bytes) -> str:
        p = self._path(preview_id)
        with open(p, "wb") as f:
            f.write(file_bytes)
        return p

    def load(self, preview_id: str) -> Optional[bytes]:
        p = self._path(preview_id)
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            return f.read()

    def delete(self, preview_id: str) -> None:
        p = self._path(preview_id)
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    def cleanup_stale(self, max_age_seconds: int) -> int:
        removed = 0
        now = datetime.datetime.utcnow().timestamp()
        for name in os.listdir(self._base):
            full = os.path.join(self._base, name)
            if not os.path.isfile(full):
                continue
            age = now - os.path.getmtime(full)
            if age > max_age_seconds:
                try:
                    os.remove(full)
                    removed += 1
                except OSError:
                    pass
        return removed


_upload_store: UploadStore = LocalUploadStore()


def get_upload_store() -> UploadStore:
    return _upload_store


def _utcnow() -> datetime.datetime:
    return datetime.datetime.utcnow()


def _is_truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def is_llm_enabled() -> bool:
    return _is_truthy(os.getenv("FEATURE_IMPORT_LLM", "1"))


def parse_ranges(ranges_raw: Any) -> List[str]:
    if ranges_raw is None:
        return []
    if isinstance(ranges_raw, list):
        return [str(x).strip() for x in ranges_raw if str(x).strip()]
    if isinstance(ranges_raw, str):
        return [x.strip() for x in ranges_raw.split(",") if x.strip()]
    return []


def _cleanup_preview_cache_locked(now: Optional[datetime.datetime] = None) -> None:
    now = now or _utcnow()
    store = get_upload_store()
    stale = []
    for preview_id, entry in _preview_cache.items():
        created_at = entry.get("created_at")
        if not isinstance(created_at, datetime.datetime):
            stale.append(preview_id)
            continue
        if (now - created_at).total_seconds() > PREVIEW_TTL_SECONDS:
            stale.append(preview_id)
    for preview_id in stale:
        _preview_cache.pop(preview_id, None)
        store.delete(preview_id)
    store.cleanup_stale(PREVIEW_TTL_SECONDS)


def cache_preview(payload: Dict[str, Any]) -> str:
    preview_id = uuid.uuid4().hex
    payload = dict(payload)
    payload["created_at"] = _utcnow()
    with _preview_lock:
        _cleanup_preview_cache_locked(payload["created_at"])
        _preview_cache[preview_id] = payload
    return preview_id


def get_preview(preview_id: str) -> Optional[Dict[str, Any]]:
    if not preview_id:
        return None
    with _preview_lock:
        _cleanup_preview_cache_locked()
        entry = _preview_cache.get(preview_id)
        if not entry:
            return None
        return dict(entry)


def pop_preview(preview_id: str) -> Optional[Dict[str, Any]]:
    if not preview_id:
        return None
    with _preview_lock:
        _cleanup_preview_cache_locked()
        entry = _preview_cache.pop(preview_id, None)
        if not entry:
            return None
    get_upload_store().delete(preview_id)
    return dict(entry)


