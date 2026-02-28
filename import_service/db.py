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

from import_service.cache import get_upload_store
from import_service.transform import clean_dataframe, melt_to_long, build_default_plan
from import_service.ingest import ingest_tabular_bytes

def append_import_log(
    session,
    event: str,
    message: str,
    *,
    import_job_id: Optional[int] = None,
    preview_id: Optional[str] = None,
    level: str = "info",
    payload: Optional[Dict[str, Any]] = None,
    created_by: Optional[str] = None,
    auto_commit: bool = False,
) -> ImportLog:
    row = ImportLog(
        import_job_id=import_job_id,
        preview_id=preview_id,
        event=event,
        level=level,
        message=message,
        payload_json=json.dumps(payload or {}, default=str) if payload is not None else None,
        created_by=created_by,
    )
    session.add(row)
    if auto_commit:
        session.commit()
    return row


def save_import_job(
    session,
    *,
    name: str,
    source_type: str,
    source_ref: Optional[str],
    df_long: pd.DataFrame,
    options_json: Optional[Dict[str, Any]],
    created_by: Optional[str],
    status: str = "completed",
    error_message: Optional[str] = None,
) -> ImportJob:
    job = ImportJob(
        name=name or "Imported dataset",
        source_type=source_type,
        source_ref=source_ref,
        created_by=created_by,
        status=status,
        row_count=int(len(df_long.index)) if df_long is not None else 0,
        variable_count=int(df_long["variable"].nunique()) if df_long is not None and not df_long.empty else 0,
        options_json=json.dumps(options_json or {}, default=str),
        error_message=error_message,
    )
    session.add(job)
    session.flush()

    if df_long is not None and not df_long.empty:
        CHUNK = 20000
        work = df_long[["row_ord", "variable", "value", "period", "entity_id"]].copy()
        work["row_ord"] = work["row_ord"].fillna(0).astype(int)
        work["variable"] = work["variable"].fillna("").astype(str)
        work["import_job_id"] = job.id
        for start in range(0, len(work), CHUNK):
            chunk = work.iloc[start:start + CHUNK]
            session.bulk_insert_mappings(ImportRow, chunk.to_dict("records"))
            session.flush()
    return job


def _plan_to_normalized_columns(plan: Dict[str, Any], col_map: Dict[str, str]) -> Dict[str, Any]:
    id_columns = [
        _normalize_plan_column_name(c, col_map)
        for c in (plan.get("id_columns") or [])
        if c is not None
    ]
    period_column = plan.get("period_column")
    if period_column:
        period_column = _normalize_plan_column_name(period_column, col_map)
    value_columns = [
        _normalize_plan_column_name(c, col_map)
        for c in (plan.get("value_columns") or [])
        if c is not None
    ]
    return {
        "id_columns": id_columns,
        "period_column": period_column,
        "value_columns": value_columns,
        "cleaning_options": plan.get("cleaning_options") or {},
    }


def confirm_import_from_preview(
    session,
    *,
    preview_payload: Dict[str, Any],
    name: str,
    source_type: str,
    source_ref: Optional[str],
    created_by: Optional[str],
    final_plans: List[Dict[str, Any]],
    preview_id: Optional[str] = None,
) -> List[ImportJob]:
    jobs: List[ImportJob] = []
    tables = preview_payload.get("tables") or []
    plan_by_key = {p.get("table_key"): p for p in final_plans if isinstance(p, dict)}
    for idx, table in enumerate(tables, start=1):
        table_key = table.get("table_key") or f"table_{idx}"
        plan = plan_by_key.get(table_key) or table.get("default_plan") or build_default_plan(table.get("columns") or [])
        records = table.get("records") or []
        if not records and table.get("records_capped") and preview_id:
            file_bytes = get_upload_store().load(preview_id)
            if file_bytes is None:
                raise ValueError("Uploaded file expired. Please re-upload and try again.")
            re_tables = ingest_tabular_bytes(
                file_bytes=file_bytes,
                filename=preview_payload.get("source_ref") or "upload",
                source_type=preview_payload.get("source_type"),
                options=preview_payload.get("ingest_options"),
            )
            matched = next((t for t in re_tables if t.get("table_key") == table_key), None)
            if matched is None and re_tables:
                matched = re_tables[0]
            if matched:
                records = matched["df"].to_dict(orient="records")
        raw_df = pd.DataFrame(records)
        cleaned_df, col_map = clean_dataframe(raw_df, plan.get("cleaning_options") or {}, return_column_map=True)
        normalized_plan = _plan_to_normalized_columns(plan, col_map)
        long_df = melt_to_long(
            cleaned_df,
            id_columns=normalized_plan.get("id_columns") or [],
            period_column=normalized_plan.get("period_column"),
            value_columns=normalized_plan.get("value_columns") or [],
        )

        suffix = f" - {table.get('table_name')}" if len(tables) > 1 else ""
        job = save_import_job(
            session,
            name=(name or "Imported dataset") + suffix,
            source_type=source_type,
            source_ref=source_ref,
            df_long=long_df,
            options_json={
                "table_key": table_key,
                "table_name": table.get("table_name"),
                "range_ref": table.get("range_ref"),
                "final_plan": normalized_plan,
            },
            created_by=created_by,
            status="completed",
        )
        append_import_log(
            session,
            event="confirm_import",
            message=f"Imported table '{table.get('table_name')}' into long form.",
            import_job_id=job.id,
            preview_id=preview_id,
            payload={
                "table_key": table_key,
                "source_type": source_type,
                "row_count": job.row_count,
                "variable_count": job.variable_count,
            },
            created_by=created_by,
        )
        jobs.append(job)

    session.commit()
    return jobs


def list_import_jobs(session, limit: int = 200) -> List[Dict[str, Any]]:
    rows = (
        session.query(ImportJob)
        .order_by(ImportJob.created_at.desc(), ImportJob.id.desc())
        .limit(max(1, min(limit, 1000)))
        .all()
    )
    out = []
    for r in rows:
        out.append(
            {
                "id": r.id,
                "name": r.name,
                "source_type": r.source_type,
                "source_ref": r.source_ref,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "created_by": r.created_by,
                "status": r.status,
                "row_count": r.row_count,
                "variable_count": r.variable_count,
                "error_message": r.error_message,
            }
        )
    return out


def get_import_job_detail(session, job_id: int) -> Optional[Dict[str, Any]]:
    row = session.query(ImportJob).filter(ImportJob.id == job_id).first()
    if not row:
        return None
    opts = {}
    if row.options_json:
        try:
            opts = json.loads(row.options_json)
        except Exception:
            opts = {}
    return {
        "id": row.id,
        "name": row.name,
        "source_type": row.source_type,
        "source_ref": row.source_ref,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "created_by": row.created_by,
        "status": row.status,
        "row_count": row.row_count,
        "variable_count": row.variable_count,
        "options": opts,
        "error_message": row.error_message,
    }


def get_import_rows_long(
    session,
    job_id: int,
    page: int = 1,
    per_page: int = 100,
    variable: Optional[str] = None,
) -> Dict[str, Any]:
    page = max(1, int(page or 1))
    per_page = max(1, min(1000, int(per_page or 100)))
    q = session.query(ImportRow).filter(ImportRow.import_job_id == job_id)
    if variable:
        q = q.filter(ImportRow.variable == variable)
    total = q.count()
    rows = (
        q.order_by(ImportRow.row_ord.asc(), ImportRow.id.asc())
        .limit(per_page)
        .offset((page - 1) * per_page)
        .all()
    )
    data = [
        {
            "id": r.id,
            "row_ord": r.row_ord,
            "variable": r.variable,
            "value": r.value,
            "period": r.period,
            "entity_id": r.entity_id,
        }
        for r in rows
    ]
    return {"form": "long", "total": total, "page": page, "per_page": per_page, "data": data}


def get_import_rows_wide(
    session,
    job_id: int,
    page: int = 1,
    per_page: int = 100,
) -> Dict[str, Any]:
    from sqlalchemy import distinct, func as sa_func
    page = max(1, int(page or 1))
    per_page = max(1, min(100000, int(per_page or 100)))

    total = (
        session.query(sa_func.count(distinct(ImportRow.row_ord)))
        .filter(ImportRow.import_job_id == job_id)
        .scalar()
    ) or 0

    page_row_ords = (
        session.query(distinct(ImportRow.row_ord))
        .filter(ImportRow.import_job_id == job_id)
        .order_by(ImportRow.row_ord.asc())
        .limit(per_page)
        .offset((page - 1) * per_page)
        .all()
    )
    ord_set = {r[0] for r in page_row_ords}
    if not ord_set:
        return {"form": "wide", "total": total, "page": page, "per_page": per_page, "data": []}

    rows = (
        session.query(ImportRow)
        .filter(ImportRow.import_job_id == job_id, ImportRow.row_ord.in_(ord_set))
        .order_by(ImportRow.row_ord.asc(), ImportRow.id.asc())
        .all()
    )
    by_row: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        rec = by_row.setdefault(r.row_ord, {"row_ord": r.row_ord, "period": r.period, "entity_id": r.entity_id})
        rec[r.variable] = r.value
    data = [by_row[k] for k in sorted(by_row.keys())]
    return {"form": "wide", "total": total, "page": page, "per_page": per_page, "data": data}


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def get_import_rows_summary(session, job_id: int) -> Dict[str, Any]:
    rows = (
        session.query(ImportRow.variable, ImportRow.value)
        .filter(ImportRow.import_job_id == job_id)
        .all()
    )
    stats: Dict[str, Dict[str, Any]] = {}
    for variable, value in rows:
        rec = stats.setdefault(
            variable,
            {
                "variable": variable,
                "count": 0,
                "non_null_count": 0,
                "numeric_count": 0,
                "min": None,
                "max": None,
                "sum": 0.0,
            },
        )
        rec["count"] += 1
        if value is not None and str(value).strip() != "":
            rec["non_null_count"] += 1
        num = _parse_float(value)
        if num is None:
            continue
        rec["numeric_count"] += 1
        rec["sum"] += num
        rec["min"] = num if rec["min"] is None else min(rec["min"], num)
        rec["max"] = num if rec["max"] is None else max(rec["max"], num)
    out = []
    for key in sorted(stats.keys()):
        rec = stats[key]
        mean = rec["sum"] / rec["numeric_count"] if rec["numeric_count"] else None
        out.append(
            {
                "variable": rec["variable"],
                "count": rec["count"],
                "non_null_count": rec["non_null_count"],
                "numeric_count": rec["numeric_count"],
                "min": rec["min"],
                "max": rec["max"],
                "mean": mean,
                "sum": rec["sum"] if rec["numeric_count"] else None,
            }
        )
    return {"form": "summary", "total": len(out), "data": out}


def get_import_logs(session, job_id: Optional[int] = None, limit: int = 200) -> List[Dict[str, Any]]:
    q = session.query(ImportLog)
    if job_id is not None:
        q = q.filter(ImportLog.import_job_id == int(job_id))
    rows = q.order_by(ImportLog.created_at.desc(), ImportLog.id.desc()).limit(max(1, min(limit, 1000))).all()
    out = []
    for r in rows:
        payload = None
        if r.payload_json:
            try:
                payload = json.loads(r.payload_json)
            except Exception:
                payload = r.payload_json
        out.append(
            {
                "id": r.id,
                "import_job_id": r.import_job_id,
                "preview_id": r.preview_id,
                "event": r.event,
                "level": r.level,
                "message": r.message,
                "payload": payload,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "created_by": r.created_by,
            }
        )
    return out


_MEASURE_LABELS = {
    "written_premium": "Written Premium",
    "policy_count": "Policy count",
    "claims_incurred": "Claims Incurred",
    "claim_count": "Claim count",
}


def infer_measure_key(variable_name: str) -> Optional[str]:
    v = (variable_name or "").strip().lower()
    if not v:
        return None
    if "premium" in v or "gwp" in v:
        return "written_premium"
    if v in ("policy_count", "policies", "count_policies") or re.search(r"\bpolicy_?count\b", v):
        return "policy_count"
    if v in ("claim_count", "claims", "count_claims") or re.search(r"\bclaim_?count\b", v):
        return "claim_count"
    if "incurred" in v or "loss_amount" in v or "claim_amount" in v:
        return "claims_incurred"
    if re.fullmatch(r"amount|claims?_incurred(_sum)?", v):
        return "claims_incurred"
    return None


def build_import_measure_rows(session, import_job_ids: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    q = session.query(ImportJob).filter(ImportJob.status == "completed")
    if import_job_ids:
        q = q.filter(ImportJob.id.in_([int(x) for x in import_job_ids]))
    jobs = q.order_by(ImportJob.created_at.desc()).all()
    out: List[Dict[str, Any]] = []
    for job in jobs:
        rows = (
            session.query(ImportRow.variable, ImportRow.value)
            .filter(ImportRow.import_job_id == job.id)
            .all()
        )
        bucket: Dict[str, List[float]] = {}
        for variable, value in rows:
            mk = infer_measure_key(variable or "")
            if not mk:
                continue
            num = _parse_float(value)
            if num is None:
                continue
            bucket.setdefault(mk, []).append(num)
        for mk, values in bucket.items():
            if not values:
                continue
            count = len(values)
            total = float(sum(values))
            out.append(
                {
                    "source": f"Import ({job.id}) {job.name}",
                    "measure": _MEASURE_LABELS.get(mk, mk),
                    "measure_id": mk,
                    "measure_key": mk,
                    "description": f"Imported measure from job '{job.name}'",
                    "is_numeric": True,
                    "min": round(min(values), 2),
                    "max": round(max(values), 2),
                    "count": count,
                    "mean": round(total / count, 2) if count else None,
                    "sum": round(total, 2),
                    "import_job_id": job.id,
                }
            )
    return out

