"""
P&C Insurance Knowledge Base

Dedicated vector knowledge base for:
  1. Dataset type signatures (Ratebook, Premium, Losses, Quotes, Triangles, etc.)
  2. Canonical column dictionary (raw name -> standard semantic role)
  3. KPI dependency map (which roles are required to compute each KPI)

Storage: SQLite at data/knowledge/insurance_kb.db
Embeddings: LLMService().embed() — Bedrock Titan, same as rag_service.py.
Fallback: NumPy cosine similarity when pgvector is unavailable.

The seed data (JSON files in src/knowledge/seed/) is loaded once at init_kb().
Subsequent calls are idempotent — content_hash prevents re-seeding.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Storage setup
# ---------------------------------------------------------------------------

_KB_DIR = Path("data/knowledge")
_KB_PATH = _KB_DIR / "insurance_kb.db"
_SEED_DIR = Path(__file__).parent / "seed"

KBBase = declarative_base()


class KBDocument(KBBase):
    """A single knowledge item in the insurance KB."""

    __tablename__ = "kb_documents"

    id = sa.Column(sa.Integer, primary_key=True, autoincrement=True)
    doc_type = sa.Column(sa.String(50), nullable=False)   # dataset_type | column | kpi
    doc_key = sa.Column(sa.String(200), nullable=False)    # e.g. "ratebook" or "written_premium"
    content = sa.Column(sa.Text, nullable=False)           # searchable text blob
    metadata_json = sa.Column(sa.Text, nullable=True)      # full JSON payload
    content_hash = sa.Column(sa.String(64), nullable=False, unique=True)
    embedding_blob = sa.Column(sa.Text, nullable=True)     # JSON float list


_engine: Optional[sa.engine.Engine] = None
_Session: Optional[Any] = None


def _get_session():
    global _engine, _Session
    if _engine is None:
        _KB_DIR.mkdir(parents=True, exist_ok=True)
        _engine = sa.create_engine(
            f"sqlite:///{_KB_PATH}",
            connect_args={"check_same_thread": False},
        )
        KBBase.metadata.create_all(_engine)
        _Session = sessionmaker(bind=_engine)
    return _Session()


# ---------------------------------------------------------------------------
# Embedding helpers (same pattern as rag_service.py)
# ---------------------------------------------------------------------------


def _embed(text: str) -> np.ndarray:
    """Embed text via LLMService; returns empty array on failure."""
    try:
        from services.llm import LLMService
        vec = LLMService().embed(text)
        return vec if vec is not None else np.array([])
    except Exception as e:
        logger.debug("KB embed failed (%s), returning empty", e)
        return np.array([])


def _vec_to_blob(vec: np.ndarray) -> str:
    return json.dumps(vec.tolist())


def _blob_to_vec(blob: str) -> Optional[np.ndarray]:
    if not blob:
        return None
    try:
        return np.array(json.loads(blob), dtype=float)
    except Exception:
        return None


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) or 1.0) * (np.linalg.norm(b) or 1.0)
    return float(np.dot(a, b) / denom)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def _build_dataset_type_text(item: Dict[str, Any]) -> str:
    """Build a rich searchable text blob for a dataset type entry."""
    parts = [
        f"Dataset type: {item['label']}",
        f"Description: {item['description']}",
        "Column name signals: " + ", ".join(item.get("column_name_signals", [])),
        "Expected dimensions: " + ", ".join(
            item.get("structural_hints", {}).get("expected_dimensions", [])
        ),
        "Expected measures: " + ", ".join(
            item.get("structural_hints", {}).get("expected_measures", [])
        ),
        "Value hints: " + " | ".join(item.get("value_distribution_hints", [])),
        "Disqualifying signals: " + ", ".join(item.get("disqualifying_signals", [])),
    ]
    return "\n".join(parts)


def _build_column_text(item: Dict[str, Any]) -> str:
    """Build a rich searchable text blob for a column dictionary entry."""
    parts = [
        f"Standard role: {item['standard_role']}",
        f"Category: {item['category']}",
        f"Description: {item['description']}",
        "Aliases: " + ", ".join(item.get("aliases", [])),
        "Applicable dataset types: " + ", ".join(item.get("applicable_dataset_types", [])),
    ]
    return "\n".join(parts)


def _build_kpi_text(item: Dict[str, Any]) -> str:
    """Build a rich searchable text blob for a KPI dependency entry."""
    parts = [
        f"KPI: {item['kpi_name']} ({item['kpi_code']})",
        f"Description: {item['description']}",
        f"Formula: {item.get('formula', '')}",
        "Required roles: " + ", ".join(item.get("required_roles", [])),
        "Optional roles: " + ", ".join(item.get("optional_roles", [])),
        "Required dataset types: " + ", ".join(item.get("required_dataset_types", [])),
        f"Category: {item.get('category', '')}",
    ]
    return "\n".join(parts)


def _upsert_document(
    db,
    doc_type: str,
    doc_key: str,
    content: str,
    metadata: Dict[str, Any],
) -> None:
    h = _hash(content)
    existing = db.query(KBDocument).filter(KBDocument.content_hash == h).first()
    if existing:
        return

    vec = _embed(content)
    blob = _vec_to_blob(vec) if vec.size > 0 else None

    doc = KBDocument(
        doc_type=doc_type,
        doc_key=doc_key,
        content=content,
        metadata_json=json.dumps(metadata),
        content_hash=h,
        embedding_blob=blob,
    )
    db.add(doc)


def init_kb(force_reseed: bool = False) -> int:
    """
    Seed the knowledge base from the JSON files in src/knowledge/seed/.
    Returns the total number of documents in the KB after seeding.
    Idempotent — skips documents whose content_hash already exists.
    """
    db = _get_session()

    if force_reseed:
        db.query(KBDocument).delete()
        db.commit()

    # Load seed files
    dataset_types_path = _SEED_DIR / "dataset_types.json"
    column_dict_path = _SEED_DIR / "column_dictionary.json"
    kpi_deps_path = _SEED_DIR / "kpi_dependencies.json"

    for path in (dataset_types_path, column_dict_path, kpi_deps_path):
        if not path.exists():
            logger.warning("KB seed file not found: %s", path)

    try:
        if dataset_types_path.exists():
            items = json.loads(dataset_types_path.read_text(encoding="utf-8"))
            for item in items:
                text = _build_dataset_type_text(item)
                _upsert_document(db, "dataset_type", item["type"], text, item)

        if column_dict_path.exists():
            items = json.loads(column_dict_path.read_text(encoding="utf-8"))
            for item in items:
                text = _build_column_text(item)
                _upsert_document(db, "column", item["standard_role"], text, item)

        if kpi_deps_path.exists():
            items = json.loads(kpi_deps_path.read_text(encoding="utf-8"))
            for item in items:
                text = _build_kpi_text(item)
                _upsert_document(db, "kpi", item["kpi_code"], text, item)

        db.commit()
        total = db.query(KBDocument).count()
        logger.info("KB seeded: %d documents total", total)
        return total
    except Exception as e:
        db.rollback()
        logger.error("KB seeding failed: %s", e)
        raise


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def _search(
    query_text: str,
    doc_type: Optional[str],
    top_k: int,
) -> List[Tuple[float, KBDocument]]:
    """Embed query and return top-k documents by cosine similarity."""
    db = _get_session()
    q_vec = _embed(query_text)

    filters = []
    if doc_type:
        filters.append(KBDocument.doc_type == doc_type)

    rows = db.query(KBDocument)
    if filters:
        rows = rows.filter(*filters)
    rows = rows.all()

    if not rows:
        return []

    if q_vec.size == 0:
        # No embedding available — fall back to keyword substring match
        ql = query_text.lower()
        scored = [
            (1.0 if ql in r.content.lower() else 0.0, r)
            for r in rows
        ]
    else:
        scored: List[Tuple[float, KBDocument]] = []
        for row in rows:
            vec = _blob_to_vec(row.embedding_blob)
            if vec is None or vec.size == 0:
                # Re-embed on the fly
                vec = _embed(row.content)
                if vec.size > 0:
                    try:
                        row.embedding_blob = _vec_to_blob(vec)
                        db.add(row)
                    except Exception:
                        pass
                else:
                    scored.append((0.0, row))
                    continue
            sim = _cosine_sim(q_vec, vec)
            scored.append((sim, row))
        try:
            db.commit()
        except Exception:
            db.rollback()

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def query_dataset_types(
    column_names: List[str],
    sample_text: str = "",
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Find the best-matching dataset types for the given column names.

    Returns a list of {type, label, confidence, metadata} dicts sorted by confidence.
    """
    query_text = "Dataset with columns: " + ", ".join(column_names)
    if sample_text:
        query_text += "\nSample data: " + sample_text[:500]

    results = _search(query_text, doc_type="dataset_type", top_k=top_k)
    output = []
    for sim, doc in results:
        meta = json.loads(doc.metadata_json) if doc.metadata_json else {}
        output.append({
            "type": doc.doc_key,
            "label": meta.get("label", doc.doc_key),
            "confidence": round(sim, 4),
            "metadata": meta,
        })
    return output


def query_column_role(
    raw_name: str,
    dataset_type: Optional[str] = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Find the best-matching standard roles for a raw column name.

    Returns a list of {standard_role, category, confidence, aliases, description} dicts.
    """
    query_text = f"Column named '{raw_name}'"
    if dataset_type:
        query_text += f" in a {dataset_type} dataset"

    results = _search(query_text, doc_type="column", top_k=top_k)
    output = []
    for sim, doc in results:
        meta = json.loads(doc.metadata_json) if doc.metadata_json else {}
        output.append({
            "standard_role": doc.doc_key,
            "category": meta.get("category", ""),
            "confidence": round(sim, 4),
            "aliases": meta.get("aliases", []),
            "description": meta.get("description", ""),
        })
    return output


def query_kpi_coverage(
    available_roles: List[str],
) -> List[Dict[str, Any]]:
    """
    Given a list of available standard roles, return all KPIs annotated with
    coverage status (calculable / partial / unavailable).
    """
    db = _get_session()
    kpi_docs = db.query(KBDocument).filter(KBDocument.doc_type == "kpi").all()

    results = []
    for doc in kpi_docs:
        meta = json.loads(doc.metadata_json) if doc.metadata_json else {}
        required = set(meta.get("required_roles", []))
        optional = set(meta.get("optional_roles", []))
        available_set = set(available_roles)

        matched_required = required & available_set
        matched_optional = optional & available_set
        missing_required = required - available_set

        if not missing_required:
            status = "calculable"
        elif matched_required:
            status = "partial"
        else:
            status = "unavailable"

        results.append({
            "kpi_code": meta.get("kpi_code", doc.doc_key),
            "kpi_name": meta.get("kpi_name", doc.doc_key),
            "description": meta.get("description", ""),
            "formula": meta.get("formula", ""),
            "category": meta.get("category", ""),
            "format": meta.get("format", ""),
            "required_roles": list(required),
            "optional_roles": list(optional),
            "matched_roles": list(matched_required | matched_optional),
            "missing_roles": list(missing_required),
            "status": status,
            "required_dataset_types": meta.get("required_dataset_types", []),
        })

    # Sort: calculable first, then partial, then unavailable
    order = {"calculable": 0, "partial": 1, "unavailable": 2}
    results.sort(key=lambda x: order.get(x["status"], 3))
    return results


def get_all_kpi_metadata() -> List[Dict[str, Any]]:
    """Return full metadata for all KPIs in the KB."""
    db = _get_session()
    kpi_docs = db.query(KBDocument).filter(KBDocument.doc_type == "kpi").all()
    return [
        json.loads(doc.metadata_json)
        for doc in kpi_docs
        if doc.metadata_json
    ]


def get_dataset_type_metadata(dataset_type: str) -> Optional[Dict[str, Any]]:
    """Return full metadata for a dataset type by its key."""
    db = _get_session()
    doc = (
        db.query(KBDocument)
        .filter(
            KBDocument.doc_type == "dataset_type",
            KBDocument.doc_key == dataset_type,
        )
        .first()
    )
    if doc and doc.metadata_json:
        return json.loads(doc.metadata_json)
    return None
