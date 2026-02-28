"""Async import pipeline worker — called via Flask-Executor.

Handles the initial file import (pre-pipeline). The 5-stage pipeline
(Load → Analyze → Cleanse → Merge → Output) runs separately via
routes/imports.py endpoints after this worker completes.

Worker stages:
  1. LOAD     — read file from tmp/imports/ into a DataFrame
  2. ANALYZE  — extract headers; detect wide-format (basic, no reshape)
  3. MAP      — call Gemini semantic mapping, persist mapped_columns_json
  4. OUTPUT   — rename columns per mapping, bulk-insert into import_rows
"""
import json
import logging
import os
import re

import pandas as pd

from database import ImportJob, ImportRow, get_engine
from sqlalchemy.orm import sessionmaker

log = logging.getLogger(__name__)

_DATE_LIKE = re.compile(
    r"^\d{4}[-/]\d{1,2}([-/]\d{1,2})?$"
    r"|^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _new_session():
    """Create a fresh SQLAlchemy session (safe to call from background threads)."""
    return sessionmaker(bind=get_engine())()


def _set_status(session, job_id: int, status: str, progress: int, error: str = None):
    job = session.get(ImportJob, job_id)
    if job is None:
        return
    job.status = status
    job.step_progress = progress
    if error is not None:
        job.error_message = error
    session.commit()


# ---------------------------------------------------------------------------
# Worker entry-point
# ---------------------------------------------------------------------------

def run_import_worker(job_id: int, file_path: str, skip_mapping: bool = False) -> None:
    """Execute the four-stage async import pipeline.

    Designed to be submitted to Flask-Executor (app context is available).
    On any exception, job status is set to FAILED and the error is logged.
    The temp file is deleted on exit regardless of outcome.

    ``skip_mapping`` bypasses the Vertex AI semantic-mapping call (Stage 3).
    The pipeline page passes True here because it runs its own Phase B.
    """
    session = _new_session()
    try:
        _run(session, job_id, file_path, skip_mapping=skip_mapping)
    except Exception as exc:
        log.error("import_worker failed for job %s: %s", job_id, exc, exc_info=True)
        try:
            _set_status(session, job_id, "FAILED", 0, error=str(exc))
        except Exception:
            pass
    finally:
        session.close()
        _delete_file(file_path)


def _run(session, job_id: int, file_path: str, skip_mapping: bool = False) -> None:
    # ── Stage 1 · LOAD ────────────────────────────────────────────────────
    _set_status(session, job_id, "ANALYZING", 10)

    ext = os.path.splitext(file_path.lower())[1]
    if ext in {".xlsx", ".xlsm", ".xls"}:
        sheet_meta = []
        tagged = []

        try:
            from src.region_detector import detect_regions_openpyxl
            import openpyxl

            wb = openpyxl.load_workbook(file_path, data_only=True)
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                if ws.sheet_state == "hidden":
                    sheet_meta.append({
                        "name": sheet_name,
                        "row_count": 0, "col_count": 0,
                        "columns": [], "empty": True,
                        "hidden": True, "regions": [],
                    })
                    continue

                regions = detect_regions_openpyxl(ws, sheet_name)
                region_metas = []

                for region_info, region_df in regions:
                    if region_df.dropna(how="all").empty:
                        continue
                    tdf = region_df.copy()
                    tdf["_sheet_name"] = sheet_name
                    tdf["_region_id"] = region_info.region_id
                    tagged.append(tdf)
                    region_metas.append({
                        "region_id": region_info.region_id,
                        "start_row": region_info.start_row,
                        "end_row": region_info.end_row,
                        "row_count": region_info.row_count,
                        "col_count": region_info.col_count,
                        "columns": region_info.column_names,
                        "has_title": region_info.has_title_block,
                        "has_footnotes": region_info.has_footnotes,
                    })

                total_rows = sum(r["row_count"] for r in region_metas)
                total_cols = max((r["col_count"] for r in region_metas), default=0)
                all_cols = []
                for r in region_metas:
                    all_cols.extend(r["columns"])

                sheet_meta.append({
                    "name": sheet_name,
                    "row_count": total_rows,
                    "col_count": total_cols,
                    "columns": list(dict.fromkeys(all_cols)),
                    "empty": total_rows == 0,
                    "hidden": False,
                    "regions": region_metas,
                })

            wb.close()

        except Exception as region_exc:
            log.warning(
                "import_worker job %s: region detection failed (%s), falling back to pd.read_excel",
                job_id, region_exc,
            )
            tagged = []
            sheet_meta = []

            sheets = pd.read_excel(file_path, sheet_name=None)
            sheet_meta = [
                {
                    "name": name,
                    "row_count": len(sdf),
                    "col_count": len(sdf.columns),
                    "columns": list(sdf.columns),
                    "empty": sdf.dropna(how="all").empty,
                    "hidden": False,
                    "regions": [],
                }
                for name, sdf in sheets.items()
            ]
            for name, sdf in sheets.items():
                if sdf.dropna(how="all").empty:
                    continue
                sdf = sdf.copy()
                sdf["_sheet_name"] = name
                tagged.append(sdf)

        if tagged:
            df = pd.concat(tagged, ignore_index=True)
        else:
            df = pd.DataFrame()

        log.info(
            "import_worker job %s: read %d sheets, %d regions detected",
            job_id, len(sheet_meta), sum(len(s.get("regions", [])) for s in sheet_meta),
        )

        job = session.get(ImportJob, job_id)
        if job:
            try:
                existing_opts = json.loads(job.options_json or "{}")
            except Exception:
                existing_opts = {}
            existing_opts["sheets_meta"] = sheet_meta
            job.options_json = json.dumps(existing_opts)
            session.commit()
    else:
        df = pd.read_csv(file_path)

    headers = list(df.columns)
    _set_status(session, job_id, "ANALYZING", 25)

    # No reshape/unpivot here — that is the pipeline Merge stage's job
    _set_status(session, job_id, "ANALYZING", 40)

    # ── Stage 3 · MAP — semantic column mapping via Gemini ────────────────
    _set_status(session, job_id, "MAPPING", 45)

    mapping: dict = {}
    if skip_mapping:
        log.info("import_worker job %s: semantic mapping skipped (skip_mapping=True)", job_id)
    else:
        try:
            from services.semantic_mapping import map_columns
            mapping = map_columns(headers)
            log.info("import_worker job %s: mapped %d / %d headers", job_id, len(mapping), len(headers))
        except Exception as exc:
            log.warning("import_worker job %s: semantic mapping skipped (%s)", job_id, exc)

    job = session.get(ImportJob, job_id)
    if job:
        job.mapped_columns_json = json.dumps(mapping)
        session.commit()

    _set_status(session, job_id, "MAPPING", 65)

    # ── Stage 4a · STANDARDIZE — rename columns per mapping ───────────────
    rename_map = {
        raw: std
        for raw, std in mapping.items()
        if std and std != "UNMAPPED" and raw in df.columns
    }
    if rename_map:
        df = df.rename(columns=rename_map)
    final_headers = list(df.columns)

    _set_status(session, job_id, "MAPPING", 75)

    # ── Stage 4b · OUTPUT — bulk-insert into import_rows ──────────────────
    chunk: list[dict] = []
    for row_idx, row_data in enumerate(df.to_dict(orient="records")):
        for col, val in row_data.items():
            str_val = None
            if val is not None:
                s = str(val)
                if s not in ("nan", "None", ""):
                    str_val = s
            chunk.append({
                "import_job_id": job_id,
                "row_ord": row_idx,
                "variable": str(col),
                "value": str_val,
            })
        if len(chunk) >= 20_000:
            session.bulk_insert_mappings(ImportRow, chunk)
            session.commit()
            chunk.clear()

    if chunk:
        session.bulk_insert_mappings(ImportRow, chunk)

    job = session.get(ImportJob, job_id)
    if job:
        job.row_count = len(df)
        job.variable_count = len(final_headers)
    session.commit()

    _set_status(session, job_id, "COMPLETED", 100)
    log.info("import_worker job %s: COMPLETED (%d rows, %d cols)", job_id, len(df), len(final_headers))


def _delete_file(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception as exc:
        log.warning("import_worker: could not delete temp file %s: %s", path, exc)
