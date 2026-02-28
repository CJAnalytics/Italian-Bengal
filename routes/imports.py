"""Data import routes (file upload, preview, AI analysis, confirm, Databricks, Snowflake)."""
import os
import io
import csv
import json
import threading
import time
import uuid
from datetime import datetime

from flask import Blueprint, jsonify, request, Response, session, render_template, g

from database import ImportJob
from api_helpers import api_error
from utils.decorators import handle_errors, require_roles
import import_service as import_svc

imports_bp = Blueprint("imports", __name__)

# ---------------------------------------------------------------------------
# In-process pipeline run registry (keyed by run_id)
# Replace with Redis for multi-process / multi-worker deployments.
# ---------------------------------------------------------------------------
_PIPELINE_RUNS: dict = {}


def _parse_import_options_from_form() -> dict:
    options = {}
    raw_options = request.form.get("options_json")
    if raw_options:
        try:
            parsed = json.loads(raw_options)
            if isinstance(parsed, dict):
                options.update(parsed)
        except Exception:
            raise ValueError("options_json must be valid JSON.")
    for key in ("header_row", "skip_rows_before", "skip_rows_after"):
        raw = request.form.get(key)
        if raw is not None and str(raw).strip() != "":
            try:
                options[key] = int(raw)
            except Exception:
                raise ValueError(f"{key} must be an integer.")
    ranges_raw = request.form.get("ranges")
    if ranges_raw:
        options["ranges"] = import_svc.parse_ranges(ranges_raw)
    return options


def _serialize_preview_payload(preview_id: str, payload: dict) -> dict:
    tables = []
    for t in payload.get("tables") or []:
        tables.append({
            "table_key": t.get("table_key"),
            "table_name": t.get("table_name"),
            "range_ref": t.get("range_ref"),
            "row_count": t.get("row_count"),
            "column_count": t.get("column_count"),
            "columns": t.get("columns") or [],
            "dtypes": t.get("dtypes") or {},
            "sample_rows": t.get("sample_rows") or [],
            "default_plan": t.get("default_plan") or {},
        })
    return {
        "preview_id": preview_id,
        "source_type": payload.get("source_type"),
        "source_ref": payload.get("source_ref"),
        "tables": tables,
        "llm_enabled": import_svc.is_llm_enabled(),
        "expires_in_seconds": import_svc.PREVIEW_TTL_SECONDS,
    }


def _ingest_file_to_preview_payload(file_storage, source_type: str, sheet: str, options: dict) -> dict:
    filename = file_storage.filename or "upload"
    ext = os.path.splitext(filename.lower())[1]
    allowed = {".csv", ".xlsx", ".xlsm", ".xls"}
    if ext not in allowed:
        raise ValueError("Unsupported file extension. Allowed: .csv, .xlsx, .xlsm, .xls")
    file_bytes = file_storage.read()
    max_upload_bytes = 50 * 1024 * 1024
    if len(file_bytes) > max_upload_bytes:
        raise ValueError("File exceeds max size (50 MB).")

    source_type = (source_type or "").strip().lower()
    if not source_type:
        source_type = "excel" if ext in {".xlsx", ".xlsm", ".xls"} else "csv"

    ingested_tables = import_svc.ingest_tabular_bytes(
        file_bytes=file_bytes,
        filename=filename,
        source_type=source_type,
        sheet_name=sheet or None,
        options=options or {},
    )
    tables = []
    for t in ingested_tables:
        preview = import_svc.dataframe_preview(
            t["df"],
            table_key=t["table_key"],
            table_name=t["table_name"],
        )
        preview["range_ref"] = t.get("range_ref")
        tables.append(preview)
    return {
        "source_type": source_type,
        "source_ref": filename,
        "tables": tables,
        "ingest_options": options or {},
        "_file_bytes": file_bytes,
    }


def _preview_payload_from_query_df(df, source_type: str, source_ref: str) -> dict:
    table = import_svc.dataframe_preview(df, table_key="table_1", table_name=f"{source_type} query")
    return {"source_type": source_type, "source_ref": source_ref, "tables": [table], "created_by": session.get("user")}


def _resolve_table_from_preview(body, preview):
    """Extract a single table from the preview payload, selected by table_key or defaulting to first."""
    table_key = body.get("table_key")
    tables = preview.get("tables") or []
    table = None
    if table_key:
        for t in tables:
            if t.get("table_key") == table_key:
                table = t
                break
    if table is None and tables:
        table = tables[0]
    return table


@imports_bp.route('/import')
@require_roles("admin", "analyst")
def import_page():
    return render_template('import.html')


@imports_bp.route('/api/import/preview', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_preview():
    if "file" not in request.files:
        return api_error("file is required", 400)
    f = request.files["file"]
    if not f.filename:
        return api_error("filename is required", 400)
    try:
        source_type = request.form.get("source_type") or ""
        sheet = request.form.get("sheet") or ""
        options = _parse_import_options_from_form()
        payload = _ingest_file_to_preview_payload(f, source_type=source_type, sheet=sheet, options=options)
        file_bytes = payload.pop("_file_bytes", None)
        payload["created_by"] = session.get("user")
        preview_id = import_svc.cache_preview(payload)
        if file_bytes and any(t.get("records_capped") for t in payload.get("tables") or []):
            import_svc.get_upload_store().save(preview_id, file_bytes)
        db = g.db
        import_svc.append_import_log(
            db,
            event="preview_created",
            message=f"Created preview for '{payload.get('source_ref')}'.",
            preview_id=preview_id,
            payload={
                "source_type": payload.get("source_type"),
                "table_count": len(payload.get("tables") or []),
            },
            created_by=session.get("user"),
            auto_commit=True,
        )
        return jsonify(_serialize_preview_payload(preview_id, payload))
    except Exception as e:
        db = g.db
        if db:
            db.rollback()
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/suggest-plan', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_suggest_plan():
    body = request.get_json() or {}
    preview_id = (body.get("preview_id") or "").strip()
    if not preview_id:
        return api_error("preview_id is required", 400)
    preview = import_svc.get_preview(preview_id)
    if not preview:
        return api_error("preview not found or expired", 404)
    table = _resolve_table_from_preview(body, preview)
    if table is None:
        return api_error("preview has no tables", 400)
    user_hint = body.get("user_hint") or ""
    actor_key = session.get("user") or request.remote_addr or "anonymous"
    try:
        suggested = import_svc.suggest_plan(table, user_hint=user_hint, actor_key=actor_key)
        db = g.db
        import_svc.append_import_log(
            db,
            event="suggest_plan",
            message=f"Generated suggested plan for table '{table.get('table_name')}'.",
            preview_id=preview_id,
            payload={"table_key": table.get("table_key"), "suggestion_source": suggested.get("suggestion_source")},
            created_by=session.get("user"),
            auto_commit=True,
        )
        return jsonify({
            "preview_id": preview_id,
            "table_key": table.get("table_key"),
            "suggested_plan": suggested,
        })
    except Exception as e:
        db = g.db
        if db:
            db.rollback()
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/analyze', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_analyze():
    body = request.get_json() or {}
    preview_id = (body.get("preview_id") or "").strip()
    if not preview_id:
        return api_error("preview_id is required", 400)
    preview = import_svc.get_preview(preview_id)
    if not preview:
        return api_error("preview not found or expired", 404)
    table = _resolve_table_from_preview(body, preview)
    if table is None:
        return api_error("preview has no tables", 400)
    actor_key = session.get("user") or request.remote_addr or "anonymous"
    try:
        insights = import_svc.analyze_data(table, actor_key=actor_key)
        return jsonify({
            "preview_id": preview_id,
            "table_key": table.get("table_key"),
            "insights": insights,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/chat', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_chat():
    body = request.get_json() or {}
    preview_id = (body.get("preview_id") or "").strip()
    if not preview_id:
        return api_error("preview_id is required", 400)
    preview = import_svc.get_preview(preview_id)
    if not preview:
        return api_error("preview not found or expired", 404)
    table = _resolve_table_from_preview(body, preview)
    if table is None:
        return api_error("preview has no tables", 400)
    messages = body.get("messages") or []
    current_plan = body.get("current_plan") or {}
    actor_key = session.get("user") or request.remote_addr or "anonymous"
    try:
        result = import_svc.chat_import(
            messages=messages,
            preview_table=table,
            current_plan=current_plan,
            actor_key=actor_key,
        )
        return jsonify({
            "preview_id": preview_id,
            "table_key": table.get("table_key"),
            "message": result.get("message", ""),
            "plan_update": result.get("plan_update"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/confirm', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_confirm():
    body = request.get_json() or {}
    preview_id = (body.get("preview_id") or "").strip()
    if not preview_id:
        return api_error("preview_id is required", 400)
    preview = import_svc.get_preview(preview_id)
    if not preview:
        return api_error("preview not found or expired", 404)
    name = (body.get("name") or "").strip() or "Imported dataset"
    final_plan = body.get("final_plan")
    table_plans = body.get("table_plans") if isinstance(body.get("table_plans"), list) else []

    final_plans = []
    if table_plans:
        final_plans = [p for p in table_plans if isinstance(p, dict)]
    elif isinstance(final_plan, dict):
        for t in preview.get("tables") or []:
            p = dict(final_plan)
            p["table_key"] = t.get("table_key")
            final_plans.append(p)
    else:
        for t in preview.get("tables") or []:
            final_plans.append({
                "table_key": t.get("table_key"),
                **(t.get("default_plan") or {}),
            })

    db = g.db
    try:
        jobs = import_svc.confirm_import_from_preview(
            db,
            preview_payload=preview,
            name=name,
            source_type=preview.get("source_type") or "csv",
            source_ref=preview.get("source_ref"),
            created_by=session.get("user"),
            final_plans=final_plans,
            preview_id=preview_id,
        )
        import_svc.pop_preview(preview_id)
        return jsonify({
            "preview_id": preview_id,
            "jobs": [{
                "id": j.id,
                "name": j.name,
                "row_count": j.row_count,
                "variable_count": j.variable_count,
                "source_type": j.source_type,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            } for j in jobs],
            "job_id": jobs[0].id if len(jobs) == 1 else None,
        })
    except Exception as e:
        db.rollback()
        return jsonify({"error": str(e)}), 400


_TMP_IMPORTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tmp", "imports")


@imports_bp.route('/api/import/upload', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_upload():
    """Async upload: save file, create PENDING job, dispatch background worker.

    Returns 202 Accepted with {"job_id": <id>}.
    Poll GET /api/import/status/<job_id> for progress.
    """
    if "file" not in request.files:
        return api_error("file is required", 400)
    f = request.files["file"]
    if not f.filename:
        return api_error("filename is required", 400)

    filename = f.filename
    ext = os.path.splitext(filename.lower())[1]
    allowed = {".csv", ".xlsx", ".xlsm", ".xls"}
    if ext not in allowed:
        return api_error("Unsupported file extension. Allowed: .csv, .xlsx, .xlsm, .xls", 400)

    os.makedirs(_TMP_IMPORTS, exist_ok=True)
    safe_name = f"{uuid.uuid4()}{ext}"
    file_path = os.path.join(_TMP_IMPORTS, safe_name)
    f.save(file_path)

    name = (request.form.get("name") or "").strip() or filename
    source_type = "excel" if ext in {".xlsx", ".xlsm", ".xls"} else "csv"
    skip_mapping = request.form.get("skip_mapping") in ("1", "true", "yes")

    db = g.db
    job = ImportJob(
        name=name,
        source_type=source_type,
        source_ref=filename,
        status="PENDING",
        step_progress=0,
        row_count=0,
        variable_count=0,
        created_by=session.get("user"),
    )
    db.add(job)
    db.commit()
    job_id = job.id

    from flask import current_app
    from services.import_worker import run_import_worker
    current_app.extensions["executor"].submit(run_import_worker, job_id, file_path, skip_mapping)

    return jsonify({"job_id": job_id}), 202


@imports_bp.route('/api/import/status/<int:job_id>')
@handle_errors()
def api_import_status(job_id):
    """Return async job progress: {job_id, status, step_progress, error}."""
    db = g.db
    job = db.query(ImportJob).filter(ImportJob.id == job_id).first()
    if not job:
        return api_error("Job not found", 404)
    return jsonify({
        "job_id": job.id,
        "status": job.status,
        "step_progress": job.step_progress,
        "error": job.error_message,
    })


@imports_bp.route('/api/import/databricks', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_databricks():
    body = request.get_json() or {}
    query = body.get("query") or ""
    if not query.strip():
        return api_error("query is required", 400)
    preview_only = bool(body.get("preview_only", True))
    try:
        df = import_svc.run_databricks_query(query)
        payload = _preview_payload_from_query_df(df, source_type="databricks", source_ref="databricks_query")
        if preview_only:
            preview_id = import_svc.cache_preview(payload)
            db = g.db
            import_svc.append_import_log(
                db,
                event="preview_created",
                message="Created Databricks preview.",
                preview_id=preview_id,
                payload={"source_type": "databricks", "rows": len(df.index)},
                created_by=session.get("user"),
                auto_commit=True,
            )
            return jsonify(_serialize_preview_payload(preview_id, payload))
        db = g.db
        plan = body.get("final_plan") if isinstance(body.get("final_plan"), dict) else payload["tables"][0].get("default_plan") or {}
        jobs = import_svc.confirm_import_from_preview(
            db,
            preview_payload=payload,
            name=(body.get("name") or "").strip() or "Databricks import",
            source_type="databricks",
            source_ref="databricks_query",
            created_by=session.get("user"),
            final_plans=[{"table_key": payload["tables"][0]["table_key"], **plan}],
        )
        return jsonify({"job_id": jobs[0].id, "jobs": [{"id": j.id, "name": j.name} for j in jobs]})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/snowflake', methods=['POST'])
@require_roles("admin", "analyst")
def api_import_snowflake():
    body = request.get_json() or {}
    query = body.get("query") or ""
    if not query.strip():
        return api_error("query is required", 400)
    preview_only = bool(body.get("preview_only", True))
    try:
        df = import_svc.run_snowflake_query(query)
        payload = _preview_payload_from_query_df(df, source_type="snowflake", source_ref="snowflake_query")
        if preview_only:
            preview_id = import_svc.cache_preview(payload)
            db = g.db
            import_svc.append_import_log(
                db,
                event="preview_created",
                message="Created Snowflake preview.",
                preview_id=preview_id,
                payload={"source_type": "snowflake", "rows": len(df.index)},
                created_by=session.get("user"),
                auto_commit=True,
            )
            return jsonify(_serialize_preview_payload(preview_id, payload))
        db = g.db
        plan = body.get("final_plan") if isinstance(body.get("final_plan"), dict) else payload["tables"][0].get("default_plan") or {}
        jobs = import_svc.confirm_import_from_preview(
            db,
            preview_payload=payload,
            name=(body.get("name") or "").strip() or "Snowflake import",
            source_type="snowflake",
            source_ref="snowflake_query",
            created_by=session.get("user"),
            final_plans=[{"table_key": payload["tables"][0]["table_key"], **plan}],
        )
        return jsonify({"job_id": jobs[0].id, "jobs": [{"id": j.id, "name": j.name} for j in jobs]})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@imports_bp.route('/api/import/jobs')
@handle_errors()
def api_import_jobs():
    db = g.db
    return jsonify(import_svc.list_import_jobs(db, limit=int(request.args.get("limit", 200))))


@imports_bp.route('/api/import/jobs/<int:job_id>')
@handle_errors()
def api_import_job_detail(job_id):
    db = g.db
    detail = import_svc.get_import_job_detail(db, job_id)
    if not detail:
        return jsonify({"error": "Not found"}), 404
    return jsonify(detail)


@imports_bp.route('/api/import/jobs/<int:job_id>/data')
@handle_errors()
def api_import_job_data(job_id):
    form = (request.args.get("form") or "long").strip().lower()
    page = max(1, int(request.args.get("page", 1)))
    per_page = max(1, min(1000, int(request.args.get("per_page", 100))))
    variable = request.args.get("variable") or None
    db = g.db
    exists = db.query(ImportJob.id).filter(ImportJob.id == job_id).first()
    if not exists:
        return jsonify({"error": "Not found"}), 404
    if form == "wide":
        return jsonify(import_svc.get_import_rows_wide(db, job_id, page=page, per_page=per_page))
    if form == "summary":
        return jsonify(import_svc.get_import_rows_summary(db, job_id))
    return jsonify(import_svc.get_import_rows_long(db, job_id, page=page, per_page=per_page, variable=variable))


@imports_bp.route('/api/import/jobs/<int:job_id>/export')
@handle_errors()
def api_import_job_export(job_id):
    form = (request.args.get("form") or "long").strip().lower()
    db = g.db
    if form == "wide":
        payload = import_svc.get_import_rows_wide(db, job_id, page=1, per_page=100000)
    elif form == "summary":
        payload = import_svc.get_import_rows_summary(db, job_id)
    else:
        payload = import_svc.get_import_rows_long(db, job_id, page=1, per_page=100000)
    rows = payload.get("data") or []
    if not rows:
        return Response("", mimetype="text/csv")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": f"attachment; filename=import_job_{job_id}_{form}.csv"},
    )


@imports_bp.route('/api/import/logs')
@handle_errors()
def api_import_logs():
    db = g.db
    job_id_raw = request.args.get("import_job_id")
    job_id = int(job_id_raw) if job_id_raw not in (None, "") else None
    limit = int(request.args.get("limit", 200))
    return jsonify(import_svc.get_import_logs(db, job_id=job_id, limit=limit))


# ---------------------------------------------------------------------------
# Pipeline routes (Stage 1-4 progress panel)
# ---------------------------------------------------------------------------

@imports_bp.route('/api/pipeline/run', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_run():
    body = request.get_json() or {}
    job_id = body.get("job_id")
    if not job_id:
        return api_error("job_id is required", 400)
    try:
        job_id = int(job_id)
    except (TypeError, ValueError):
        return api_error("job_id must be an integer", 400)

    skip_llm = bool(body.get("skip_llm", False))

    run_id = str(uuid.uuid4())
    started_at = datetime.utcnow().isoformat()

    _PIPELINE_RUNS[run_id] = _make_run_dict(run_id, job_id, skip_llm=skip_llm, started_at=started_at)

    from flask import current_app
    _app = current_app._get_current_object()
    t = threading.Thread(target=_run_pipeline_background, args=(run_id, job_id, _app), daemon=True)
    t.start()
    return jsonify({"run_id": run_id, "started_at": started_at})


@imports_bp.route('/api/pipeline/status/<run_id>')
def api_pipeline_status(run_id):
    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return api_error("Pipeline run not found", 404)
    return jsonify(run)


@imports_bp.route('/api/pipeline/guardrail/<run_id>', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_guardrail(run_id):
    body = request.get_json() or {}
    action = body.get("action")
    if action not in ("OK", "STOP"):
        return api_error("action must be OK or STOP", 400)
    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return api_error("Pipeline run not found", 404)
    run["guardrail_resolution"] = action
    run["guardrail_resolved"] = True
    if action == "STOP":
        run["status"] = "complete"
        run["completed_at"] = datetime.utcnow().isoformat()
    return jsonify({"ok": True})


@imports_bp.route('/api/pipeline/model/<run_id>', methods=['GET'])
@require_roles("admin", "analyst")
def api_pipeline_model_get(run_id):
    """
    Stage 3 (v4) — MODELLING: get auto-suggested joins.

    Returns a ModellingProposal with suggested cross-table joins detected
    by the modeller (deterministic: column-name matching + KB role alias matching).
    LLM escalation is only used when zero heuristic suggestions are found.

    Returns:
        { "run_id": "...", "join_suggestions": [...], "rationale": "..." }
    """
    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return api_error("Pipeline run not found", 404)

    tables_dict, excluded = _get_filtered_tables(run_id, run)
    if not tables_dict:
        return api_error("No tables available for modelling", 400)

    # If only 1 table or allow_skip_modelling is set, return empty proposal
    allow_skip = run.get("_allow_skip_modelling", False)
    if len(tables_dict) <= 1 or allow_skip:
        return jsonify({
            "run_id": run_id,
            "join_suggestions": [],
            "rationale": "Single table — modelling stage skipped.",
            "skipped": True,
        })

    try:
        from src.modeller import propose_joins

        table_meta = _build_table_type_index(run)
        promoted_tables = _get_promoted_table_names(run_id, run, table_meta)
        if not promoted_tables:
            return jsonify({
                "run_id": run_id,
                "join_suggestions": [],
                "rationale": "No promoted tables available — modelling skipped.",
                "skipped": True,
            })

        tables_dict = {
            tname: df for tname, df in tables_dict.items()
            if tname in promoted_tables
        }
        if len(tables_dict) <= 1:
            return jsonify({
                "run_id": run_id,
                "join_suggestions": [],
                "rationale": "Fewer than two promoted tables — modelling skipped.",
                "skipped": True,
            })

        # Build per-table metadata from analysis results + user overrides
        table_metadata = {}
        ad = run.get("analysis_detail") or {}
        user_overrides = run.get("_user_overrides") or {}
        for tr in ad.get("table_results", []):
            tname = tr.get("table_name", "")
            ovr = user_overrides.get(tname, {})
            dt = ovr.get("dataset_type") or tr.get("detected_dataset_type") or tr.get("detected_type")
            grain = ovr.get("grain") or tr.get("grain", "unknown")
            if isinstance(dt, list):
                dt = dt[0] if dt else "unknown"
            table_metadata[tname] = {"dataset_type": dt or "unknown", "grain": grain}

        proposal = propose_joins(
            run_id=run_id, tables=tables_dict, table_metadata=table_metadata,
        )
        return jsonify(proposal.model_dump())
    except Exception as exc:
        return api_error(f"Modelling proposal failed: {exc}", 500)


@imports_bp.route('/api/pipeline/model/<run_id>/confirm', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_model_confirm(run_id):
    """
    Stage 3 (v4) — MODELLING: confirm joins and apply them.

    Request body: { "joins_confirmed": [ {...JoinSuggestion...}, ... ] }
    An empty list means "proceed without joining" (skip modelling).

    After applying joins the pipeline state is updated and the run is ready
    for Stage 4 (CLEANSE).

    Returns: updated run state with modelling_result populated.
    """
    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return api_error("Pipeline run not found", 404)

    body = request.get_json() or {}
    joins_confirmed = body.get("approved_joins") or body.get("joins_confirmed", [])

    tables_dict, _ = _get_filtered_tables(run_id, run)
    if not tables_dict:
        return api_error("No tables available for modelling", 400)

    try:
        from src.modeller import apply_joins
        from src.models.schemas import JoinSuggestion

        parsed_joins = []
        for j in joins_confirmed:
            try:
                parsed_joins.append(JoinSuggestion(**j))
            except Exception:
                pass

        modelling_result, merged_tables = apply_joins(
            run_id=run_id,
            source_id=run.get("_source_id", ""),
            tables=tables_dict,
            joins=parsed_joins,
        )

        # Write merged tables back to cache
        _df_cache_write(run_id, merged_tables)
        _df_snapshot_write(run_id, "model", merged_tables)

        run["_modelling_result"] = modelling_result.model_dump()
        run["status"] = "paused"
        _set_stage(run, "model", "complete")

        return jsonify({**run, "run_id": run_id, "modelling_result": modelling_result.model_dump()})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Stage-by-stage endpoints — each runs a single pipeline stage synchronously
# and returns the full updated run-state JSON immediately.
# ---------------------------------------------------------------------------

def _get_or_create_run(body: dict) -> tuple:
    """
    Return (run, run_id, job_id, error_response).

    If run_id is provided the existing run is returned. If absent a new run
    dict is created from job_id. Returns (None, None, None, response) on error.
    """
    run_id = (body.get("run_id") or "").strip()
    job_id_raw = body.get("job_id")

    if run_id:
        run = _PIPELINE_RUNS.get(run_id)
        if not run:
            return None, None, None, (jsonify({"error": "run_id not found"}), 404)
        job_id = run.get("job_id")
    else:
        if not job_id_raw:
            return None, None, None, (jsonify({"error": "job_id or run_id is required"}), 400)
        try:
            job_id = int(job_id_raw)
        except (TypeError, ValueError):
            return None, None, None, (jsonify({"error": "job_id must be an integer"}), 400)
        run_id = str(uuid.uuid4())
        _PIPELINE_RUNS[run_id] = _make_run_dict(run_id, job_id)
        run = _PIPELINE_RUNS[run_id]

    return run, run_id, job_id, None


def _get_filtered_tables(run_id: str, run: dict) -> tuple:
    """Return (filtered_tables_dict, list_of_excluded_names)."""
    import pandas as pd
    tables_dict = _df_cache_read(run_id)
    if isinstance(tables_dict, pd.DataFrame):
        tables_dict = {"main": tables_dict}
    
    # Check for metadata classification in architect results
    arch_results = run.get("_architect_results", {})
    metadata_tables = [
        tname for tname, res in arch_results.items() 
        if res.get("classification") == "metadata"
    ]
    
    # Also check analysis detail verdicts
    ad = run.get("analysis_detail") or {}
    for tr in ad.get("table_results", []):
        if tr.get("verdict") == "exclude" and tr.get("table_name") not in metadata_tables:
            metadata_tables.append(tr.get("table_name"))

    filtered = {
        tname: df for tname, df in tables_dict.items() 
        if tname not in metadata_tables
    }
    return filtered, metadata_tables


def _normalize_table_type(value) -> str:
    if isinstance(value, list):
        return value[0] if value else ""
    return str(value or "")


def _build_table_type_index(run: dict) -> dict:
    """
    Return table_name -> {table_type, table_type_label}.
    Preference order: user overrides > insurance_match > detected_dataset_type.
    """
    table_meta: dict = {}

    overrides = run.get("_user_overrides") or {}
    analysis_raw = run.get("_analysis_result")
    if analysis_raw:
        try:
            from src.models.schemas import AnalysisResult
            ar = AnalysisResult(**analysis_raw)
            for tr in ar.table_results:
                tname = tr.table_name
                ovr = overrides.get(tname, {})
                table_type = _normalize_table_type(ovr.get("dataset_type"))
                table_type_label = ""
                if not table_type and tr.insurance_match:
                    table_type = tr.insurance_match.table_type or ""
                    table_type_label = tr.insurance_match.table_type_label or ""
                if not table_type and tr.detected_dataset_type:
                    table_type = _normalize_table_type(tr.detected_dataset_type)
                if not table_type_label:
                    table_type_label = table_type
                table_meta[tname] = {
                    "table_type": table_type or "unknown",
                    "table_type_label": table_type_label or "",
                }
        except Exception:
            pass

    if not table_meta:
        ad = run.get("analysis_detail") or {}
        for tr in ad.get("table_results", []):
            tname = tr.get("table_name", "")
            ovr = overrides.get(tname, {})
            table_type = _normalize_table_type(ovr.get("dataset_type"))
            table_type_label = ""
            if not table_type:
                im = tr.get("insurance_match") or {}
                table_type = im.get("table_type") or ""
                table_type_label = im.get("table_type_label") or ""
            if not table_type:
                table_type = _normalize_table_type(
                    tr.get("detected_dataset_type") or tr.get("detected_type")
                )
            if not table_type_label:
                table_type_label = table_type
            if tname:
                table_meta[tname] = {
                    "table_type": table_type or "unknown",
                    "table_type_label": table_type_label or "",
                }

    return table_meta


def _get_promoted_table_names(run_id: str, run: dict, table_meta: dict) -> set:
    """Return table names marked as promoted/current for this run."""
    promoted = set(run.get("_promoted_tables") or [])
    try:
        from src.promotion_registry import get_current_promotions
        types = {m.get("table_type") for m in table_meta.values() if m.get("table_type")}
        current = get_current_promotions(types)
        for tname, meta in table_meta.items():
            c = current.get(meta.get("table_type", ""))
            if c and c.get("run_id") == run_id and c.get("table_name") == tname:
                promoted.add(tname)
    except Exception:
        pass
    return promoted


def _normalize_promote_tables(value) -> list:
    if not value:
        return []
    if isinstance(value, list):
        names = []
        for item in value:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                name = item.get("table_name") or item.get("name")
                if name:
                    names.append(name)
        return names
    if isinstance(value, str):
        return [value]
    return []


def _apply_promotions_and_build_summary(
    run: dict,
    run_id: str,
    output_result,
    tables_dict,
    promote_to_current: bool = False,
    promote_tables=None,
) -> tuple:
    """Apply promotions and return (summary, promotion_results, promoted_names)."""
    table_meta = _build_table_type_index(run)
    promote_list = _normalize_promote_tables(promote_tables)

    if promote_to_current and not promote_list:
        if isinstance(tables_dict, dict):
            promote_list = list(tables_dict.keys())
        else:
            promote_list = list(table_meta.keys())

    promotion_results = []
    promoted_names = []
    if promote_to_current or promote_list:
        try:
            from src.promotion_registry import set_current_promotion
            for tname in promote_list:
                meta = table_meta.get(tname, {})
                table_type = meta.get("table_type") or ""
                table_type_label = meta.get("table_type_label") or ""
                if not table_type or table_type == "unknown":
                    continue
                res = set_current_promotion(
                    table_type=table_type,
                    table_name=tname,
                    run_id=run_id,
                    source_id=run.get("_source_id", ""),
                    table_type_label=table_type_label,
                )
                if res:
                    promotion_results.append(res)
                    promoted_names.append(tname)
        except Exception:
            pass

    if promoted_names:
        run["_promoted_tables"] = promoted_names

    summary = []
    try:
        from src.promotion_registry import get_current_promotions
        types = {m.get("table_type") for m in table_meta.values() if m.get("table_type")}
        current = get_current_promotions(types)
    except Exception:
        current = {}

    table_results = getattr(output_result, "table_results", None) or []
    if table_results:
        for tr in table_results:
            tname = tr.table_name
            meta = table_meta.get(tname, {})
            table_type = tr.insurance_type or meta.get("table_type", "")
            table_type_label = tr.insurance_type_label or meta.get("table_type_label", "")
            cur = current.get(table_type) if table_type else None
            is_current = bool(cur and cur.get("table_name") == tname)
            summary.append({
                "table_name": tname,
                "table_type": table_type or "unknown",
                "table_type_label": table_type_label or "",
                "row_count": tr.row_count,
                "col_count": tr.col_count,
                "is_current": is_current,
                "promoted_at": cur.get("promoted_at") if is_current and cur else None,
                "promoted_in_run": tname in promoted_names,
            })
    elif isinstance(tables_dict, dict):
        for tname, df in tables_dict.items():
            meta = table_meta.get(tname, {})
            table_type = meta.get("table_type", "")
            table_type_label = meta.get("table_type_label", "")
            cur = current.get(table_type) if table_type else None
            is_current = bool(cur and cur.get("table_name") == tname)
            summary.append({
                "table_name": tname,
                "table_type": table_type or "unknown",
                "table_type_label": table_type_label or "",
                "row_count": len(df) if df is not None else 0,
                "col_count": len(df.columns) if df is not None else 0,
                "is_current": is_current,
                "promoted_at": cur.get("promoted_at") if is_current and cur else None,
                "promoted_in_run": tname in promoted_names,
            })

    return summary, promotion_results, promoted_names


@imports_bp.route('/api/pipeline/stage/load', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_load():
    """
    Stage 1 — LOAD.

    Reads the confirmed import data from the DB into a DataFrame, writes
    a Parquet cache to tmp/pipeline/{run_id}.parquet, and returns load_detail.

    Request body: { "job_id": int }  OR  { "run_id": "...", "job_id": int }
    Returns: full run state including load_detail.
    """
    import pandas as pd
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    run["status"] = "running"
    _set_stage(run, "load", "running")

    # v4: capture optional intent fields from request payload
    data_type_hint = body.get("data_type")            # e.g. "premium_listing"
    grain_hint = body.get("grain")                    # e.g. "policy"
    sheet_mode = body.get("sheet_mode", "auto")       # "single_sheet" | "multi_sheet" | "auto"
    allow_skip_modelling = bool(body.get("allow_skip_modelling", False))

    try:
        import json as _json
        db = g.db

        # Read ImportJob metadata so we can surface accurate source info
        job = db.query(ImportJob).filter(ImportJob.id == job_id).first()
        if not job:
            raise ValueError(f"Import job #{job_id} not found.")

        job_source_type = (job.source_type or "csv").lower()
        job_source_ref  = job.source_ref or ""
        job_mapped_cols = {}
        try:
            if job.mapped_columns_json:
                job_mapped_cols = _json.loads(job.mapped_columns_json)
        except Exception:
            pass

        # Derive sheet names from options_json if available
        job_options = {}
        try:
            if job.options_json:
                job_options = _json.loads(job.options_json)
        except Exception:
            pass

        wide = import_svc.get_import_rows_wide(db, job_id, page=1, per_page=500_000)
        rows = wide.get("data") or []
        if not rows:
            raise ValueError(f"Import job #{job_id} has no data rows.")

        df = pd.DataFrame(rows)
        source_id = str(uuid.uuid4())

        # Split by _sheet_name (and _region_id when present) so each
        # sheet/region is an independently viewable table.
        meta_cols = []
        if "_sheet_name" in df.columns:
            meta_cols.append("_sheet_name")
        if "_region_id" in df.columns:
            meta_cols.append("_region_id")

        if meta_cols:
            tables_dict = {}
            for group_key, sdf in df.groupby(meta_cols, sort=False):
                if isinstance(group_key, tuple):
                    label = "__".join(str(k) for k in group_key)
                else:
                    label = str(group_key)
                cleaned = sdf.drop(columns=meta_cols, errors="ignore").reset_index(drop=True)
                cleaned = cleaned.dropna(axis=1, how="all")
                tables_dict[label] = cleaned
        else:
            tables_dict = {f"import_job_{job_id}": df}

        from src.models.schemas import LoadResult, SourceType, TableLoadMeta, SheetLoadResult, DataRegion
        src_type_enum = SourceType.EXCEL if job_source_type in ("excel", "xlsx", "xls") else SourceType.CSV
        
        tables_meta = []
        sheets_res = []
        
        # Build TableLoadMeta and SheetLoadResult if we have sheet metadata
        sheets_meta = None
        if job_source_type in ("excel", "xlsx", "xls"):
            sheets_meta = job_options.get("sheets_meta") or None
            
            if sheets_meta:
                for sm in sheets_meta:
                    sheet_name = sm.get("name", "")
                    regions = []
                    for rm in sm.get("regions", []):
                        r_id = rm.get("region_id", "")
                        r_cols = rm.get("columns", [])
                        region_obj = DataRegion(
                            region_id=r_id,
                            sheet_name=sheet_name,
                            start_row=rm.get("start_row", 0),
                            end_row=rm.get("end_row", 0),
                            row_count=rm.get("row_count", 0),
                            col_count=rm.get("col_count", 0),
                            column_names=r_cols,
                            has_title_block=rm.get("has_title", False),
                            has_footnotes=rm.get("has_footnotes", False)
                        )
                        regions.append(region_obj)
                        
                        table_key = f"{sheet_name}__{r_id}"
                        tdf = tables_dict.get(table_key)
                        if tdf is not None:
                            tables_meta.append(TableLoadMeta(
                                table_name=table_key,
                                sheet_name=sheet_name,
                                region_id=r_id,
                                row_count=len(tdf),
                                col_count=len(tdf.columns),
                                column_names=list(tdf.columns),
                                dtypes={c: str(tdf[c].dtype) for c in tdf.columns},
                                region=region_obj
                            ))
                            
                    # If there's no regions but it has data (e.g. fallback)
                    if not regions and not sm.get("empty", True):
                        tdf = tables_dict.get(sheet_name)
                        if tdf is not None:
                            tables_meta.append(TableLoadMeta(
                                table_name=sheet_name,
                                sheet_name=sheet_name,
                                row_count=len(tdf),
                                col_count=len(tdf.columns),
                                column_names=list(tdf.columns),
                                dtypes={c: str(tdf[c].dtype) for c in tdf.columns},
                            ))
                            
                    sheets_res.append(SheetLoadResult(
                        sheet_name=sheet_name,
                        regions=regions,
                        tables={t.table_name: t for t in tables_meta if t.sheet_name == sheet_name},
                        is_hidden=sm.get("hidden", False),
                        raw_row_count=sm.get("row_count", 0),
                        raw_col_count=sm.get("col_count", 0)
                    ))
        
        # If no sheets_meta (CSV or missing), just populate tables_meta from tables_dict
        if not tables_meta:
            for tname, tdf in tables_dict.items():
                tables_meta.append(TableLoadMeta(
                    table_name=tname,
                    row_count=len(tdf),
                    col_count=len(tdf.columns),
                    column_names=list(tdf.columns),
                    dtypes={c: str(tdf[c].dtype) for c in tdf.columns}
                ))

        load_result = LoadResult(
            source_id=source_id,
            run_id=run_id,
            source_type=src_type_enum,
            row_count=len(df),
            col_count=len(df.columns),
            schema_name="raw_landing",
            table_name=f"import_job_{job_id}",
            column_names=list(df.columns),
            tables=tables_meta,
            sheets=sheets_res,
        )

        cache_path = _df_cache_write(run_id, tables_dict)
        _df_snapshot_write(run_id, "load", tables_dict)
        run["_df_cache_path"] = cache_path
        run["_load_result"] = load_result.model_dump()
        run["_source_id"] = load_result.source_id

        # Capture raw samples for LLM Architect (first 15 rows as CSV text)
        raw_samples = {}
        for tname, tdf in tables_dict.items():
            raw_samples[tname] = tdf.head(15).to_csv(index=False)
        run["_raw_samples"] = raw_samples
        run["total_rows"] = len(df)

        # Build sheet/table breakdown for Excel files
        sheets_meta = None
        if job_source_type in ("excel", "xlsx", "xls"):
            # sheets_meta is stored by the import worker into options_json
            sheets_meta = job_options.get("sheets_meta") or None

        # Auto-set allow_skip_modelling when only 1 table is loaded (unless caller overrode)
        table_count = len(tables_dict)
        if table_count == 1 and not allow_skip_modelling:
            allow_skip_modelling = True

        run["_data_type_hint"] = data_type_hint
        run["_grain_hint"] = grain_hint
        run["_sheet_mode"] = sheet_mode
        run["_allow_skip_modelling"] = allow_skip_modelling

        run["load_detail"] = {
            "source_type":          job_source_type,
            "file_name":            job_source_ref,
            "job_name":             job.name,
            "row_count":            len(df),
            "col_count":            len(df.columns),
            "column_names":         list(df.columns),
            "schema_name":          "raw_landing",
            "table_name":           f"import_job_{job_id}",
            "variable_count":       job.variable_count,
            "sheets_meta":          sheets_meta,
            "table_names":          list(tables_dict.keys()),
            "table_row_counts":     {k: len(v) for k, v in tables_dict.items()},
            "pre_mapped_cols":      job_mapped_cols,
            "import_job_status":    job.status,
            "data_type_hint":       data_type_hint,
            "grain_hint":           grain_hint,
            "sheet_mode":           sheet_mode,
            "allow_skip_modelling": allow_skip_modelling,
        }
        _set_stage(run, "load", "complete", row_count=len(df))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "load", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/analyze', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_analyze():
    """
    Stage 2 — ANALYZE.

    Profiles the DataFrame (shape, grain, attribute count, guardrail).
    Requires Stage 1 to have completed (run_id must exist with _load_result).

    Request body: { "run_id": "...", "user_overrides": {...} }
    Returns: full run state including analysis_detail. If guardrail fires,
             status is set to "paused" and guardrail_event is populated.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    # Persist user overrides (dataset_type, grain per table) from UI
    if body.get("user_overrides"):
        run["_user_overrides"] = body["user_overrides"]
    if body.get("dataset_type"):
        run["_data_type_hint"] = body["dataset_type"]
    if body.get("grain"):
        run["_grain_hint"] = body["grain"]

    if not run.get("_load_result"):
        return jsonify({"error": "Stage 1 (load) must be completed first"}), 400

    run["status"] = "running"
    _set_stage(run, "analyze", "running")

    # #region agent log
    import json as _dbg_json, time as _dbg_time
    _dbg_payload = {
        "sessionId": "0f39ff", "runId": "post-fix-2",
        "timestamp": int(_dbg_time.time() * 1000),
        "location": "routes/imports.py:analyze",
        "hypothesisId": "analyze_llm",
        "message": "analyze stage called (post-fix-2)",
        "data": {
            "user_overrides_keys": list(run.get("_user_overrides", {}).keys()),
            "data_type_hint": run.get("_data_type_hint"),
            "body_dataset_type": body.get("dataset_type"),
            "user_overrides_sample": {k: v for k, v in list(run.get("_user_overrides", {}).items())[:3]},
        }
    }
    with open("debug-0f39ff.log", "a") as _f:
        _f.write(_dbg_json.dumps(_dbg_payload) + "\n")
    # #endregion

    try:
        import pandas as pd
        cached = _df_cache_read(run_id)

        # Support both dict (5-stage) and single DataFrame (legacy)
        if isinstance(cached, pd.DataFrame):
            tables_dict = {"main": cached}
            df = cached
        else:
            tables_dict = cached
            df = next(iter(cached.values())) if cached else pd.DataFrame()

        from src.models.schemas import LoadResult
        load_result = LoadResult(**run["_load_result"])

        from src.analyzer import analyze, analyze_tables, analyze_table
        t0 = time.monotonic()

        # Resolve per-table declared_type from user_overrides
        user_ovr = run.get("_user_overrides", {})
        global_type_hint = run.get("_data_type_hint")
        if isinstance(global_type_hint, str):
            global_type_hint = [global_type_hint]

        def _resolve_type_for_table(tname):
            """Look up declared type for a table from user_overrides, falling back to global."""
            ovr = user_ovr.get(tname, {})
            dt = ovr.get("dataset_type")
            if dt:
                return dt if isinstance(dt, list) else [dt]
            # Try matching by sheet prefix (e.g. "Base Rates__abc" -> "Base Rates")
            prefix = tname.split("__")[0] if "__" in tname else tname
            ovr2 = user_ovr.get(prefix, {})
            dt2 = ovr2.get("dataset_type")
            if dt2:
                return dt2 if isinstance(dt2, list) else [dt2]
            # Fall back to __global__ or __bulk__
            for gkey in ("__global__", "__bulk__"):
                govr = user_ovr.get(gkey, {})
                gdt = govr.get("dataset_type")
                if gdt:
                    return gdt if isinstance(gdt, list) else [gdt]
            return global_type_hint

        def _resolve_grain_for_table(tname):
            ovr = user_ovr.get(tname, {})
            if ovr.get("grain"):
                return ovr["grain"]
            prefix = tname.split("__")[0] if "__" in tname else tname
            ovr2 = user_ovr.get(prefix, {})
            if ovr2.get("grain"):
                return ovr2["grain"]
            for gkey in ("__global__", "__bulk__"):
                govr = user_ovr.get(gkey, {})
                if govr.get("grain"):
                    return govr["grain"]
            return run.get("_grain_hint")

        # Build per-table overrides dict so analyze_tables can pass them through
        per_table_overrides = {}
        for tname in tables_dict:
            dt = _resolve_type_for_table(tname)
            gr = _resolve_grain_for_table(tname)
            if dt or gr:
                per_table_overrides[tname] = {"declared_type": dt, "declared_grain": gr}

        if len(tables_dict) > 1:
            analysis = analyze_tables(
                tables_dict,
                load_result,
                declared_type=global_type_hint,
                declared_grain=run.get("_grain_hint"),
                per_table_overrides=per_table_overrides,
            )
        else:
            first_key = next(iter(tables_dict), "main")
            dt_hint = _resolve_type_for_table(first_key)
            gr_hint = _resolve_grain_for_table(first_key)
            analysis = analyze(df, load_result)
            if not analysis.table_results:
                tr = analyze_table(
                    df,
                    first_key,
                    declared_type=dt_hint,
                    declared_grain=gr_hint,
                )
                analysis.table_results = [tr]

        elapsed = time.monotonic() - t0

        load_detail = run.get("load_detail", {})
        sheets_meta = load_detail.get("sheets_meta")
        combined_sheets = sheets_meta if sheets_meta and len(sheets_meta) > 1 else None

        total_rows = sum(len(tdf) for tdf in tables_dict.values())

        run["analysis_detail"] = {
            "shape_type":              analysis.shape_type.value,
            "grain":                   analysis.grain.value,
            "key_columns":             analysis.key_columns,
            "attribute_count":         analysis.attribute_count,
            "numeric_col_count":       analysis.numeric_col_count,
            "total_col_count":         analysis.total_col_count,
            "temporal_columns":        analysis.temporal_columns,
            "guardrail_triggered":     analysis.guardrail_triggered,
            "combined_sheets":         combined_sheets,
            "total_rows_combined":     total_rows if combined_sheets else None,
            "table_results":           [tr.model_dump() for tr in analysis.table_results],
            "numeric_fill_rate":       round(analysis.numeric_fill_rate, 4),
            "all_null_col_count":      analysis.all_null_col_count,
            "duplicate_row_count":     analysis.duplicate_row_count,
            "cross_tab_suspected":     analysis.cross_tab_suspected,
            "cross_tab_row_dims":      analysis.cross_tab_row_dims,
            "cross_tab_col_dims":      analysis.cross_tab_col_dims,
            "import_verdict":          analysis.import_verdict.value,
            "import_verdict_reasons":  analysis.import_verdict_reasons,
        }
        run["_analysis_result"] = analysis.model_dump()

        # Write analyze snapshot so the data preview panel can show post-analyze data
        _df_snapshot_write(run_id, "analyze", tables_dict)

        if analysis.guardrail_triggered:
            run["guardrail_event"] = {
                "event":           "guardrail_triggered",
                "attribute_count": analysis.attribute_count,
                "action_required": "user_confirm",
                "options":         ["OK", "STOP"],
            }
            run["status"] = "paused"
            _set_stage(run, "analyze", "paused", row_count=total_rows, elapsed=round(elapsed, 2))
        else:
            run["status"] = "paused"
            _set_stage(run, "analyze", "complete", row_count=total_rows, elapsed=round(elapsed, 2))

        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "analyze", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/cleanse-reshape', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_cleanse_reshape():
    """
    Stage 3A — CLEANSE RESHAPE (deterministic, no LLM).

    Melts wide-pivoted tables, drops null columns and duplicate rows,
    normalises whitespace. Overwrites the Parquet cache with the reshaped DataFrame.

    Request body: { "run_id": "..." }
    Returns: full run state including cleanse_detail.phase_a.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    _set_stage(run, "cleanse", "running")
    run["status"] = "running"

    try:
        df = _df_cache_read(run_id)

        from src.models.schemas import AnalysisResult
        analysis = AnalysisResult(**run["_analysis_result"])

        from src.cleanser import phase_a_reshape
        t0 = time.monotonic()
        df_staged, phase_a_result = phase_a_reshape(df, analysis)
        elapsed = time.monotonic() - t0

        _df_cache_write(run_id, df_staged)
        _df_snapshot_write(run_id, "reshape", df_staged)
        run["_phase_a_result"] = phase_a_result.model_dump()

        run["cleanse_detail"] = {
            "phase_a": {
                "rows_before":            phase_a_result.row_count_in,
                "rows_after":             phase_a_result.row_count_out,
                "null_cols_dropped":      phase_a_result.null_cols_dropped,
                "duplicate_rows_dropped": phase_a_result.duplicate_rows_dropped,
                "was_pivoted":            phase_a_result.was_pivoted,
                "melted_to_long":         phase_a_result.was_pivoted,
                "elapsed_seconds":        round(elapsed, 2),
            },
            "phase_b": None,
        }
        run["status"] = "paused"
        _set_stage(run, "cleanse", "paused", row_count=phase_a_result.row_count_out, elapsed=round(elapsed, 2))
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "cleanse", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/cleanse-map', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_cleanse_map():
    """
    Stage 3B — CLEANSE MAP (LLM semantic mapping).

    Sends distinct attribute names to OpenAI (gpt-4o-mini) or Anthropic
    (claude-3-haiku, fallback) and maps each to a canonical P&C term.

    Request body: { "run_id": "..." }
    Returns: full run state including cleanse_detail.phase_b and llm_audit.

    llm_audit contains:
      model, provider, system_prompt, user_prompt, raw_response,
      parsed_mappings, total_attributes, mapped_count, unmapped_count,
      invoked_at

    If no LLM key is configured, all attributes are returned as UNMAPPED
    and llm_audit.provider is set to "none".
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_phase_a_result"):
        return jsonify({"error": "Stage 3A (cleanse-reshape) must be completed first"}), 400

    run["status"] = "running"

    try:
        df = _df_cache_read(run_id)

        from src.models.schemas import CleansePhaseAResult
        phase_a_raw = run.get("_phase_a_result")
        if not phase_a_raw:
             return jsonify({"error": "Stage 3A (cleanse-reshape) result is missing or invalid"}), 400
        phase_a_result = CleansePhaseAResult(**phase_a_raw)

        has_llm_key = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))

        from src.cleanser import phase_b_semantic_map, _get_distinct_attributes
        from src.models.prompts import get_system_message, get_user_message

        if has_llm_key:
            t0 = time.monotonic()
            df_mapped, mappings, llm_audit = phase_b_semantic_map(df, phase_a_result)
            elapsed = time.monotonic() - t0
            llm_audit["elapsed_seconds"] = round(elapsed, 2)
        else:
            # No LLM key — return all attributes as UNMAPPED with audit record
            from datetime import datetime as _dt
            attributes = _get_distinct_attributes(df)
            system_prompt = get_system_message()
            user_prompt = get_user_message(attributes)
            mappings = []
            df_mapped = df
            llm_audit = {
                "model": "none",
                "provider": "none",
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "raw_response": None,
                "parsed_mappings": [{"raw": a, "standard": "UNMAPPED", "confidence": 0.0} for a in attributes],
                "total_attributes": len(attributes),
                "mapped_count": 0,
                "unmapped_count": len(attributes),
                "invoked_at": _dt.utcnow().isoformat(),
                "elapsed_seconds": 0,
                "skipped_reason": "No OPENAI_API_KEY or ANTHROPIC_API_KEY set",
            }

        run["llm_audit"] = llm_audit
        _df_cache_write(run_id, df_mapped)
        _df_snapshot_write(run_id, "map", df_mapped)

        unmapped = [m.raw for m in mappings if m.standard == "UNMAPPED"]
        mapped_count = len([m for m in mappings if m.standard != "UNMAPPED"])
        run["attributes_mapped"] = mapped_count
        run["unmapped_count"] = len(unmapped)

        phase_b_detail = {
            "attribute_mappings": [
                {"raw": m.raw, "standard": m.standard, "confidence": m.confidence}
                for m in mappings
            ],
            "unmapped_attributes": unmapped,
        }
        if run.get("cleanse_detail"):
            run["cleanse_detail"]["phase_b"] = phase_b_detail
        else:
            run["cleanse_detail"] = {"phase_a": None, "phase_b": phase_b_detail}

        _set_stage(run, "cleanse", "complete", row_count=len(df_mapped))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "cleanse", "error")
        return jsonify({"error": str(exc), "run": run}), 500


# ---------------------------------------------------------------------------
# 5-stage pipeline endpoints: CLEANSE (no reshape) + MERGE
# ---------------------------------------------------------------------------

@imports_bp.route('/api/pipeline/stage/cleanse', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_cleanse():
    """
    Stage 3 — CLEANSE (5-stage pipeline, no reshape).

    Cleans each table independently: drop null columns, drop duplicate rows,
    normalize whitespace, coerce string-numbers to numeric.
    No melt/reshape — that moves to the Merge stage.

    Request body: { "run_id": "..." }
    Returns: full run state including cleanse_detail with per-table stats.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    run["status"] = "running"
    _set_stage(run, "cleanse", "running")

    try:
        import pandas as pd
        tables_dict, excluded_tables = _get_filtered_tables(run_id, run)

        from src.cleanser import cleanse_tables
        t0 = time.monotonic()
        cleaned_tables, table_results = cleanse_tables(tables_dict)
        elapsed = time.monotonic() - t0

        _df_cache_write(run_id, cleaned_tables)
        # Snapshot using all tables for preview
        _df_snapshot_write(run_id, "cleanse", cleaned_tables)

        total_rows_in = sum(r.row_count_in for r in table_results)
        total_rows_out = sum(r.row_count_out for r in table_results)

        run["cleanse_detail"] = {
            "table_results": [r.model_dump() for r in table_results],
            "excluded_tables": excluded_tables,
            "total_rows_in": total_rows_in,
            "total_rows_out": total_rows_out,
            "total_null_cols_dropped": sum(len(r.null_cols_dropped) for r in table_results),
            "total_dupes_dropped": sum(r.duplicate_rows_dropped for r in table_results),
            "elapsed_seconds": round(elapsed, 2),
        }
        run["total_rows"] = total_rows_out

        _set_stage(run, "cleanse", "complete", row_count=total_rows_out, elapsed=round(elapsed, 2))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "cleanse", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/cleanse-propose', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_cleanse_propose():
    """
    Stage 3A — Non-destructive cleanse scan.

    Scans each table for data quality issues and returns proposed fixes
    without modifying any data. User reviews and selects which fixes to apply.

    Request body: { "run_id": "..." }
    Returns: full run state including cleanse_proposals per table.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    run["status"] = "running"
    _set_stage(run, "cleanse", "running")

    try:
        import pandas as pd
        tables_dict, excluded_tables = _get_filtered_tables(run_id, run)

        from src.cleanser import propose_cleanse_tables
        t0 = time.monotonic()
        proposals = propose_cleanse_tables(tables_dict)
        elapsed = time.monotonic() - t0

        run["_cleanse_proposals"] = {
            tname: p.model_dump() for tname, p in proposals.items()
        }

        total_issues = sum(p.total_issues for p in proposals.values())
        total_critical = sum(p.critical_count for p in proposals.values())

        run["cleanse_detail"] = {
            "status": "proposed",
            "proposals": {tname: p.model_dump() for tname, p in proposals.items()},
            "total_issues": total_issues,
            "total_critical": total_critical,
            "elapsed_seconds": round(elapsed, 2),
        }

        _set_stage(run, "cleanse", "paused", elapsed=round(elapsed, 2))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "cleanse", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/cleanse-apply', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_cleanse_apply():
    """
    Stage 3B — Apply approved cleanse fixes.

    Request body: {
        "run_id": "...",
        "approved_fixes": { "table_name": ["fix_id_1", "fix_id_2", ...], ... }
    }
    If approved_fixes is omitted, only auto-approved fixes are applied.
    Returns: full run state including cleanse_detail with results.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_cleanse_proposals"):
        return jsonify({"error": "Cleanse proposals must be generated first (run cleanse-propose)"}), 400

    run["status"] = "running"

    try:
        import pandas as pd
        tables_dict, excluded_tables = _get_filtered_tables(run_id, run)

        from src.models.schemas import CleanseProposal
        from src.cleanser import apply_cleanse_tables

        proposals = {
            tname: CleanseProposal(**pdata)
            for tname, pdata in run["_cleanse_proposals"].items()
        }

        approved_fix_ids = body.get("approved_fixes")

        t0 = time.monotonic()
        cleaned_tables, table_results = apply_cleanse_tables(
            tables_dict, proposals, approved_fix_ids
        )
        elapsed = time.monotonic() - t0

        _df_cache_write(run_id, cleaned_tables)
        _df_snapshot_write(run_id, "cleanse", cleaned_tables)

        total_rows_out = sum(r.row_count_out for r in table_results)

        cleanse_detail = run.get("cleanse_detail") or {}
        cleanse_detail.update({
            "status": "complete",
            "table_results": [r.model_dump() for r in table_results],
            "total_rows_out": total_rows_out,
            "total_null_cols_dropped": sum(len(r.null_cols_dropped) for r in table_results),
            "total_dupes_dropped": sum(r.duplicate_rows_dropped for r in table_results),
            "apply_elapsed_seconds": round(elapsed, 2),
        })
        run["cleanse_detail"] = cleanse_detail
        run["total_rows"] = total_rows_out

        _set_stage(run, "cleanse", "complete", row_count=total_rows_out, elapsed=round(elapsed, 2))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "cleanse", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/merge-propose', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_merge_propose():
    """
    Stage 4A — MERGE PROPOSE.

    Detects table structures and proposes a merge strategy.
    User reviews and approves before execution.

    Request body: { "run_id": "..." }
    Returns: full run state including merge_detail with proposal.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    cleanse_detail = run.get("cleanse_detail")
    if not cleanse_detail and not run.get("_phase_a_result"):
        return jsonify({"error": "Stage 3 (cleanse) must be completed first"}), 400

    run["status"] = "running"
    _set_stage(run, "merge", "running")

    try:
        import pandas as pd
        tables_dict, excluded_tables = _get_filtered_tables(run_id, run)

        # Build analysis results dict for structure detection
        analysis_dict = {}
        analysis_raw = run.get("_analysis_result")
        if analysis_raw:
            from src.models.schemas import AnalysisResult, TableAnalysisResult
            ar = AnalysisResult(**analysis_raw)
            for tr in ar.table_results:
                if tr.table_name not in excluded_tables:
                    analysis_dict[tr.table_name] = tr
            # If no table_results, create one from aggregate
            if not analysis_dict and tables_dict:
                first_key = next(iter(tables_dict))
                analysis_dict[first_key] = TableAnalysisResult(
                    table_name=first_key,
                    shape_type=ar.shape_type,
                    grain=ar.grain,
                    key_columns=ar.key_columns,
                    attribute_count=ar.attribute_count,
                    temporal_columns=ar.temporal_columns,
                    row_count=ar.total_col_count,
                )

        from src.merger import detect_structure, propose_merge
        structures = detect_structure(tables_dict, analysis_dict)

        source_id = ""
        if run.get("_load_result"):
            source_id = run["_load_result"].get("source_id", "")

        proposal = propose_merge(tables_dict, structures, run_id=run_id, source_id=source_id)

        run["_merge_proposal"] = proposal.model_dump()
        run["merge_detail"] = {
            "status": "proposed",
            "proposal": proposal.model_dump(),
            "structures": {k: v.model_dump() for k, v in structures.items()},
            "table_count": len(tables_dict),
            "excluded_tables": excluded_tables,
        }

        _set_stage(run, "merge", "paused")
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "merge", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/merge-execute', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_merge_execute():
    """
    Stage 4B — RESHAPE EXECUTE.

    Applies per-table reshape (melt wide tables, flatten headers),
    tags columns as dimension/measure, validates inter-table consistency.
    Tables remain separate — no cross-table merge.

    Request body: { "run_id": "..." }
    Returns: full run state including merge_detail with results.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_merge_proposal"):
        return jsonify({"error": "Merge proposal must be generated first (run merge-propose)"}), 400

    run["status"] = "running"
    tables_to_keep = body.get("tables_to_keep")

    try:
        import pandas as pd
        tables_dict, excluded_tables = _get_filtered_tables(run_id, run)

        from src.models.schemas import MergeProposal, AnalysisResult
        from src.merger import execute_reshape
        proposal = MergeProposal(**run["_merge_proposal"])

        if tables_to_keep is not None:
            proposal.table_plans = [
                p for p in proposal.table_plans
                if p.table_name in tables_to_keep
            ]
            tables_dict = {
                k: v for k, v in tables_dict.items()
                if k in tables_to_keep
            }

        analysis_dict = {}
        analysis_raw = run.get("_analysis_result")
        if analysis_raw:
            ar = AnalysisResult(**analysis_raw)
            for tr in ar.table_results:
                analysis_dict[tr.table_name] = tr

        t0 = time.monotonic()
        reshaped_tables, merge_result = execute_reshape(tables_dict, proposal, analysis_dict)
        elapsed = time.monotonic() - t0

        _df_cache_write(run_id, reshaped_tables)
        _df_snapshot_write(run_id, "merge", reshaped_tables)

        run["_merge_result"] = merge_result.model_dump()
        total_rows = sum(len(tdf) for tdf in reshaped_tables.values())
        run["total_rows"] = total_rows

        merge_detail = run.get("merge_detail") or {}
        merge_detail.update({
            "status": "complete",
            "result": merge_result.model_dump(),
            "elapsed_seconds": round(elapsed, 2),
            "consistency_issues": [i.model_dump() for i in merge_result.consistency_issues],
        })
        run["merge_detail"] = merge_detail

        _set_stage(run, "merge", "complete", row_count=total_rows, elapsed=round(elapsed, 2))
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "merge", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/analyze-enhance', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_analyze_enhance():
    """
    Stage 2 optional — ENHANCE WITH AI.

    Sends column names + sample rows to an LLM for semantic descriptions.

    Request body: { "run_id": "...", "table_name": "..." (optional) }
    Returns: enhanced analysis overlay.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    try:
        import pandas as pd
        tables_dict = _df_cache_read(run_id)
        if isinstance(tables_dict, pd.DataFrame):
            tables_dict = {"main": tables_dict}

        from src.models.schemas import AnalysisResult
        ar = AnalysisResult(**run["_analysis_result"])

        from src.analyzer import enhance_with_llm
        target_table = body.get("table_name")
        enhancements = []

        for tr in ar.table_results:
            if target_table and tr.table_name != target_table:
                continue
            tdf = tables_dict.get(tr.table_name)
            if tdf is None:
                continue
            enhanced = enhance_with_llm(tr.table_name, tdf, tr)
            enhancements.append(enhanced.model_dump())

        # If no table_results, enhance the first table
        if not enhancements and not ar.table_results:
            first_key = next(iter(tables_dict), None)
            if first_key:
                from src.models.schemas import TableAnalysisResult
                basic = TableAnalysisResult(table_name=first_key)
                enhanced = enhance_with_llm(first_key, tables_dict[first_key], basic)
                enhancements.append(enhanced.model_dump())

        ad = run.get("analysis_detail") or {}
        ad["ai_enhancements"] = enhancements
        run["analysis_detail"] = ad

        return jsonify({**run, "run_id": run_id, "enhancements": enhancements})

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Load-phase AI suggest — Data Type & Grain hints from column names
# ---------------------------------------------------------------------------


@imports_bp.route('/api/pipeline/stage/load-ai-suggest', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_load_ai_suggest():
    """
    Optional — AI-SUGGEST DATA TYPE & GRAIN FROM COLUMN NAMES.

    A lightweight LLM call that inspects per-table column names (from the load
    cache) and returns suggested dataset_type and grain for each table.
    Tables are classified in parallel for speed.

    Request body: { "run_id": "..." }
    Returns: { "suggestions": { "<table_name>": { "dataset_type": "...", "grain": "..." }, ... } }
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    try:
        import asyncio
        import json as _json
        import os
        import re as _re
        import pandas as pd

        tables_dict = _df_cache_read(run_id)
        if isinstance(tables_dict, pd.DataFrame):
            tables_dict = {"main": tables_dict}

        if not tables_dict:
            return jsonify({"error": "No table data available"}), 400

        VALID_DATASET_TYPES = [
            "ratebook", "premium_listing", "loss_run", "quote_listing",
            "loss_triangle", "reinsurance_summary", "bordereaux",
            "exposure_listing", "unknown",
        ]
        VALID_GRAINS = ["transaction", "coverage", "object", "policy", "aggregate", "unknown"]

        def _build_prompt(table_name, df):
            columns = list(df.columns)[:60]
            sample_vals = {}
            for col in columns[:10]:
                try:
                    sample_vals[col] = df[col].dropna().head(3).astype(str).tolist()
                except Exception:
                    sample_vals[col] = []
            return (
                f"You are a P&C insurance data analyst. Classify this table: '{table_name}'.\n"
                f"Column names: {columns}\n"
                f"Sample values (first 10 columns): {_json.dumps(sample_vals)}\n\n"
                "Return ONLY a JSON object (no markdown):\n"
                '{\n'
                '  "dataset_type": one of ' + str(VALID_DATASET_TYPES) + ',\n'
                '  "grain": one of ' + str(VALID_GRAINS) + ',\n'
                '  "rationale": "one sentence"\n'
                '}'
            )

        def _call_llm_sync(prompt):
            """Synchronous LLM call — will be wrapped in asyncio.to_thread."""
            if os.environ.get("GOOGLE_API_KEY"):
                from google import genai
                client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
                model_id = os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")
                resp = client.models.generate_content(
                    model=model_id,
                    contents=f"Return only valid JSON.\n\n{prompt}",
                )
                return resp.text or "{}"
            elif os.environ.get("OPENAI_API_KEY"):
                import openai
                client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_tokens=256,
                )
                return resp.choices[0].message.content or "{}"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                import anthropic
                client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
                msg = client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=256,
                    system="Return only valid JSON.",
                    messages=[{"role": "user", "content": prompt}],
                )
                return msg.content[0].text if msg.content else "{}"
            else:
                return None

        def _parse_response(raw):
            cleaned = _re.sub(r"^```[a-z]*\n?|```$", "", raw.strip(), flags=_re.MULTILINE).strip()
            parsed = _json.loads(cleaned)
            dt = parsed.get("dataset_type", "unknown")
            gr = parsed.get("grain", "unknown")
            return {
                "dataset_type": dt if dt in VALID_DATASET_TYPES else "unknown",
                "grain": gr if gr in VALID_GRAINS else "unknown",
                "rationale": parsed.get("rationale", ""),
            }

        async def _classify_table(table_name, df, sem):
            async with sem:
                prompt = _build_prompt(table_name, df)
                try:
                    raw = await asyncio.to_thread(_call_llm_sync, prompt)
                    if raw is None:
                        return table_name, {"dataset_type": "unknown", "grain": "unknown",
                                            "rationale": "No LLM API key configured."}
                    return table_name, _parse_response(raw)
                except Exception as exc:
                    return table_name, {"dataset_type": "unknown", "grain": "unknown",
                                        "rationale": f"LLM error: {exc}"}

        async def _classify_all():
            sem = asyncio.Semaphore(5)
            tasks = [_classify_table(tname, df, sem) for tname, df in tables_dict.items()]
            return await asyncio.gather(*tasks)

        results = asyncio.run(_classify_all())
        suggestions = {tname: result for tname, result in results}

        return jsonify({"run_id": run_id, "suggestions": suggestions})

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# LLM Architect endpoints — AI-generated data cleaning
# ---------------------------------------------------------------------------


@imports_bp.route('/api/pipeline/stage/architect-run-all', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_architect_run_all():
    """Headless run-all: generate, execute, and apply cleaning for ALL tables.

    Uses ThreadPoolExecutor to call the LLM for all tables in parallel (up to
    5 concurrent requests), then applies results sequentially.

    Request body: { "run_id": "..." }
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    raw_samples = run.get("_raw_samples", {})
    if not raw_samples:
        return jsonify({"error": "No raw data samples found"}), 400

    import asyncio
    from services.llm_architect import (
        get_architect,
        validate_result,
    )
    import pandas as pd

    summary = {
        "tables_processed": 0,
        "tables_applied": 0,
        "tables_skipped_metadata": 0,
        "tables_skipped_failed": 0,
        "per_table": [],
    }

    try:
        architect = get_architect()
        tables_dict = _df_cache_read(run_id)
        if isinstance(tables_dict, pd.DataFrame):
            tables_dict = {"main": tables_dict}

        analysis = run.get("_analysis_result", {})
        table_results = analysis.get("table_results", [])
        hints_by_table = {}
        for tr in table_results:
            tname = tr.get("table_name")
            if tname:
                hints_by_table[tname] = {
                    "shape_type": tr.get("shape_type"),
                    "grain": tr.get("grain"),
                    "all_null_col_count": tr.get("all_null_col_count"),
                    "cross_tab_suspected": tr.get("cross_tab_suspected"),
                    "row_count": tr.get("row_count"),
                    "total_col_count": tr.get("total_col_count"),
                }

        if "_architect_results" not in run:
            run["_architect_results"] = {}

        ad = run.get("analysis_detail") or {}
        if "architect_applied" not in ad:
            ad["architect_applied"] = {}

        # --- Combined Phase 1 (LLM generation) + Phase 2 (sandbox) in single event loop ---
        from src.models.schemas import TableVerdict
        gen_results = {}  # table_name -> ArchitectCodeGenResult
        sandbox_results = {}  # table_name -> (result_df, validation, arch_entry)

        async def _run_all_phases():
            # Phase 1: parallel LLM generation
            sem = asyncio.Semaphore(10)

            async def _limited_gen(tname, raw_sample, hints):
                async with sem:
                    return await architect.generate_cleaning_code_async(tname, raw_sample, hints)

            gen_tasks = []
            for tname, raw_sample in raw_samples.items():
                hints = hints_by_table.get(tname, {})
                gen_tasks.append(_limited_gen(tname, raw_sample, hints))

            results = await asyncio.gather(*gen_tasks, return_exceptions=True)

            for tname, result in zip(raw_samples.keys(), results):
                if isinstance(result, Exception):
                    logger.error(f"Generation failed for {tname}: {result}")
                    gen_results[tname] = None
                    summary["tables_skipped_failed"] += 1
                    summary["per_table"].append({"table_name": tname, "status": "error", "error": str(result)})
                else:
                    gen_results[tname] = result

            # Phase 2: filter tables and run sandbox execution
            sandbox_tasks = []
            sandbox_meta = []  # parallel list of (table_name, arch_entry) for matching results

            for table_name in raw_samples:
                summary["tables_processed"] += 1
                result = gen_results.get(table_name)
                if result is None:
                    continue

                arch_entry = result.model_dump()

                if result.classification == "metadata":
                    summary["tables_skipped_metadata"] += 1
                    arch_entry["status"] = "skipped_metadata"
                    run["_architect_results"][table_name] = arch_entry
                    for tr in ad.get("table_results", []):
                        if tr.get("table_name") == table_name:
                            tr["verdict"] = TableVerdict.EXCLUDE.value
                            tr["verdict_reasons"] = tr.get("verdict_reasons", []) + ["Architect: classified as metadata"]
                            break
                    analysis_raw = run.get("_analysis_result") or {}
                    for tr in analysis_raw.get("table_results", []):
                        if tr.get("table_name") == table_name:
                            tr["verdict"] = TableVerdict.EXCLUDE.value
                            break
                    summary["per_table"].append({"table_name": table_name, "status": "metadata"})
                    continue

                code = result.generated_code
                if not code:
                    summary["tables_skipped_failed"] += 1
                    arch_entry["status"] = "failed_no_code"
                    run["_architect_results"][table_name] = arch_entry
                    summary["per_table"].append({"table_name": table_name, "status": "failed_no_code"})
                    continue

                original_df = tables_dict.get(table_name)
                orig_rows = len(original_df) if original_df is not None else 0
                orig_cols = len(original_df.columns) if original_df is not None else 0
                full_raw_text = original_df.to_csv(index=False) if original_df is not None else ""

                async def _exec_one(tname, c, raw_txt, o_rows, o_cols, entry):
                    try:
                        result_df = await architect.execute_in_sandbox_async(c, raw_txt, timeout=30)
                        validation = validate_result(result_df, o_rows)
                        validation.col_count_before = o_cols
                        return tname, result_df, validation, entry
                    except Exception as exc:
                        return tname, None, str(exc), entry

                sandbox_tasks.append(_exec_one(table_name, code, full_raw_text, orig_rows, orig_cols, arch_entry))

            if sandbox_tasks:
                sb_results = await asyncio.gather(*sandbox_tasks)

                for res in sb_results:
                    tname, result_df, validation_or_error, arch_entry = res
                    if result_df is not None:
                        sandbox_results[tname] = (result_df, validation_or_error, arch_entry)
                    else:
                        error_msg = validation_or_error
                        summary["tables_skipped_failed"] += 1
                        arch_entry["status"] = "failed_error"
                        arch_entry["error_message"] = error_msg
                        summary["per_table"].append({"table_name": tname, "status": "error", "error": error_msg})
                        run["_architect_results"][tname] = arch_entry

        asyncio.run(_run_all_phases())

        # Apply validated results sequentially (mutates shared dicts)
        for table_name, (result_df, validation, arch_entry) in sandbox_results.items():
            result = gen_results.get(table_name)
            code = result.generated_code if result else ""
            original_df = tables_dict.get(table_name)
            orig_rows = len(original_df) if original_df is not None else 0
            orig_cols = len(original_df.columns) if original_df is not None else 0
            arch_entry["validation"] = validation.model_dump()

            if validation.passed:
                tables_dict[table_name] = result_df
                ad["architect_applied"][table_name] = {
                    "applied": True,
                    "rows_before": orig_rows,
                    "rows_after": len(result_df),
                    "cols_before": orig_cols,
                    "cols_after": len(result_df.columns),
                    "columns_after": list(result_df.columns),
                    "code": code,
                }
                summary["tables_applied"] += 1
                arch_entry["status"] = "applied"
                summary["per_table"].append({"table_name": table_name, "status": "applied"})
                run["_raw_samples"][table_name] = result_df.head(15).to_csv(index=False)
            else:
                summary["tables_skipped_failed"] += 1
                arch_entry["status"] = "failed_validation"
                summary["per_table"].append({"table_name": table_name, "status": "failed_validation"})

            run["_architect_results"][table_name] = arch_entry

        # Finalise changes
        run["analysis_detail"] = ad
        _df_cache_write(run_id, tables_dict)
        _df_snapshot_write(run_id, "analyze", tables_dict)

        response_data = {
            "run_id": run_id,
            "summary": summary,
            "run": run,
        }

        return jsonify(response_data)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@imports_bp.route('/api/pipeline/stage/architect-generate', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_architect_generate():
    """Generate a cleaning script for a specific table using Gemini Flash.

    Request body: { "run_id": "...", "table_name": "...",
                    "feedback": "..." (optional), "previous_code": "..." (optional) }
    Returns: { run_id, table_name, code_gen: {...} }
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    if not run.get("_analysis_result"):
        return jsonify({"error": "Stage 2 (analyze) must be completed first"}), 400

    table_name = body.get("table_name")
    if not table_name:
        return jsonify({"error": "table_name is required"}), 400

    raw_samples = run.get("_raw_samples", {})
    raw_sample = raw_samples.get(table_name)
    if not raw_sample:
        return jsonify({"error": f"No raw sample available for table '{table_name}'"}), 400

    try:
        import asyncio
        from services.llm_architect import get_architect
        architect = get_architect()

        feedback = body.get("feedback")
        previous_code = body.get("previous_code")

        if feedback and previous_code:
            from src.models.schemas import ArchitectValidationResult
            # Build a minimal validation result from the feedback
            prev_architect = (run.get("_architect_results") or {}).get(table_name, {})
            prev_validation = prev_architect.get("validation")
            if prev_validation:
                val_result = ArchitectValidationResult(**prev_validation)
            else:
                val_result = ArchitectValidationResult(
                    passed=False,
                    checks=[],
                    row_count_before=0,
                    row_count_after=0,
                )
            attempt = prev_architect.get("attempt_number", 1) + 1
            result = asyncio.run(architect.repair_code_async(previous_code, val_result, raw_sample,
                                 feedback=feedback, attempt=attempt))
            result.table_name = table_name
        else:
            # Extract analysis hints for the target table
            analysis = run.get("_analysis_result", {})
            table_results = analysis.get("table_results", [])
            hints = {}
            for tr in table_results:
                if tr.get("table_name") == table_name:
                    hints = {
                        "shape_type": tr.get("shape_type"),
                        "grain": tr.get("grain"),
                        "all_null_col_count": tr.get("all_null_col_count"),
                        "cross_tab_suspected": tr.get("cross_tab_suspected"),
                        "row_count": tr.get("row_count"),
                        "total_col_count": tr.get("total_col_count"),
                    }
                    break

            result = asyncio.run(architect.generate_cleaning_code_async(table_name, raw_sample, hints))

        # Store in run state
        if "_architect_results" not in run:
            run["_architect_results"] = {}
        run["_architect_results"][table_name] = result.model_dump()

        return jsonify({
            "run_id": run_id,
            "table_name": table_name,
            "code_gen": result.model_dump(),
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@imports_bp.route('/api/pipeline/stage/architect-execute', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_architect_execute():
    """Execute architect-generated code in a sandbox and validate the result.

    Request body: { "run_id": "...", "table_name": "...", "code": "..." }
    Returns: { run_id, table_name, validation: {...}, preview_rows: [...] }
    Does NOT modify the cached DataFrame — use architect-apply for that.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    table_name = body.get("table_name")
    code = body.get("code")
    if not table_name or not code:
        return jsonify({"error": "table_name and code are required"}), 400

    raw_samples = run.get("_raw_samples", {})
    raw_data = raw_samples.get(table_name)
    if not raw_data:
        return jsonify({"error": f"No raw data for table '{table_name}'"}), 400

    try:
        import pandas as pd
        import asyncio
        from services.llm_architect import get_architect, validate_result
        architect = get_architect()

        tables_dict = _df_cache_read(run_id)
        if isinstance(tables_dict, pd.DataFrame):
            tables_dict = {"main": tables_dict}
        original_df = tables_dict.get(table_name)
        original_row_count = len(original_df) if original_df is not None else 0
        original_col_count = len(original_df.columns) if original_df is not None else 0

        result_df = asyncio.run(architect.execute_in_sandbox_async(code, raw_data, timeout=30))
        validation = validate_result(result_df, original_row_count)
        validation.col_count_before = original_col_count

        # Store validation in architect results
        if "_architect_results" not in run:
            run["_architect_results"] = {}
        arch = run["_architect_results"].get(table_name, {})
        arch["validation"] = validation.model_dump()
        run["_architect_results"][table_name] = arch

        # Convert preview rows safely for JSON
        preview = result_df.head(10).fillna("").to_dict(orient="records")

        return jsonify({
            "run_id": run_id,
            "table_name": table_name,
            "validation": validation.model_dump(),
            "preview_rows": preview,
        })

    except Exception as exc:
        return jsonify({
            "error": str(exc),
            "run_id": run_id,
            "table_name": table_name,
        }), 500


@imports_bp.route('/api/pipeline/stage/architect-apply', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_architect_apply():
    """Apply approved architect code — replace the cached DataFrame.

    Request body: { "run_id": "...", "table_name": "...", "code": "..." }
    Returns: updated run state with architect_applied stats.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    table_name = body.get("table_name")
    code = body.get("code")
    if not table_name or not code:
        return jsonify({"error": "table_name and code are required"}), 400

    raw_data = (run.get("_raw_samples") or {}).get(table_name)
    if not raw_data:
        return jsonify({"error": f"No raw data for table '{table_name}'"}), 400

    try:
        import pandas as pd
        import asyncio
        from services.llm_architect import get_architect, validate_result
        architect = get_architect()

        tables_dict = _df_cache_read(run_id)
        if isinstance(tables_dict, pd.DataFrame):
            tables_dict = {"main": tables_dict}
        original_df = tables_dict.get(table_name)
        original_row_count = len(original_df) if original_df is not None else 0
        original_col_count = len(original_df.columns) if original_df is not None else 0

        result_df = asyncio.run(architect.execute_in_sandbox_async(code, raw_data, timeout=30))
        validation = validate_result(result_df, original_row_count)
        validation.col_count_before = original_col_count

        if not validation.passed:
            return jsonify({
                "error": "Validation failed — cannot apply.",
                "validation": validation.model_dump(),
            }), 400

        # Replace the cached DataFrame
        tables_dict[table_name] = result_df
        _df_cache_write(run_id, tables_dict)
        _df_snapshot_write(run_id, "analyze", tables_dict)

        # Update run state with architect-applied metadata
        ad = run.get("analysis_detail") or {}
        if "architect_applied" not in ad:
            ad["architect_applied"] = {}
        ad["architect_applied"][table_name] = {
            "applied": True,
            "rows_before": original_row_count,
            "rows_after": len(result_df),
            "cols_before": original_col_count,
            "cols_after": len(result_df.columns),
            "columns_after": list(result_df.columns),
            "code": code,
        }
        run["analysis_detail"] = ad

        # Update raw sample with cleaned data for any future re-runs
        if "_raw_samples" not in run:
            run["_raw_samples"] = {}
        run["_raw_samples"][table_name] = result_df.head(15).to_csv(index=False)

        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@imports_bp.route('/api/pipeline/analyze/toggle-table', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_analyze_toggle_table():
    """
    Toggle include/exclude for a table in the analysis results.

    Request body: { "run_id": "...", "table_name": "...", "include": bool }
    """
    body = request.get_json() or {}
    run_id = (body.get("run_id") or "").strip()
    table_name = body.get("table_name")
    include = body.get("include", True)

    if not run_id:
        return jsonify({"error": "run_id is required"}), 400

    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return jsonify({"error": "Pipeline run not found"}), 404

    analysis_raw = run.get("_analysis_result")
    if not analysis_raw:
        return jsonify({"error": "Analyze stage not completed yet"}), 400

    from src.models.schemas import TableVerdict
    verdict = TableVerdict.INCLUDE if include else TableVerdict.EXCLUDE

    # Update the stored analysis result
    for tr in analysis_raw.get("table_results", []):
        if tr.get("table_name") == table_name:
            tr["verdict"] = verdict.value
            break

    run["_analysis_result"] = analysis_raw

    # Also update analysis_detail if present
    ad = run.get("analysis_detail") or {}
    for tr in ad.get("table_results", []):
        if tr.get("table_name") == table_name:
            tr["verdict"] = verdict.value
            break

    return jsonify({"ok": True, "table_name": table_name, "verdict": verdict.value})


@imports_bp.route('/api/pipeline/stage/improve', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_improve():
    """
    Stage 5 (v4) — IMPROVE.

    Runs tiered column mapping (heuristic + KB + optional LLM), anomaly detection,
    metric derivation, and KPI gap analysis.

    Request body: { "run_id": "..." }
    Optional: { "dataset_type": "premium_listing" }  — overrides auto-detected type.
    Returns: full run state including improve_detail.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    _set_stage(run, "improve", "running")

    # Persist user overrides if sent
    if body.get("user_overrides"):
        run["_user_overrides"] = body["user_overrides"]
    if body.get("dataset_type"):
        run["_data_type_hint"] = body["dataset_type"]

    dataset_type_hint = body.get("dataset_type") or run.get("_data_type_hint")

    try:
        tables_dict, excluded = _get_filtered_tables(run_id, run)
        if not tables_dict:
            raise ValueError("No tables available for Improve stage.")

        from src.improve import improve_tables
        source_id = run.get("_source_id", "")
        enriched_tables, improve_results = improve_tables(
            tables=tables_dict,
            run_id=run_id,
            source_id=source_id,
            dataset_type_hint=dataset_type_hint,
        )

        # Write enriched tables back to cache
        _df_cache_write(run_id, enriched_tables)
        _df_snapshot_write(run_id, "improve", enriched_tables)

        run["_improve_results"] = [r.model_dump() for r in improve_results]
        run["improve_detail"] = {
            "table_count": len(improve_results),
            "tables": [
                {
                    "table_name": r.table_name,
                    "total_columns": len(r.column_results),
                    "mapped_columns": sum(1 for c in r.column_results if c.standard_role != "UNMAPPED"),
                    "unmapped_columns": sum(1 for c in r.column_results if c.standard_role == "UNMAPPED"),
                    "mapping_complete": r.mapping_complete,
                    "partial_mapping": r.partial_mapping,
                    "llm_fallback_used": r.llm_fallback_used,
                    "anomalies_detected": r.anomalies_detected,
                    "derived_metrics": r.derived_metrics,
                }
                for r in improve_results
            ],
        }
        _set_stage(run, "improve", "complete")
        run["status"] = "paused"
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "improve", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/stage/output', methods=['POST'])
@require_roles("admin", "analyst")
def api_pipeline_stage_output():
    """
    Stage 6 (v4) — OUTPUT.

    Executes SQL materialisation assets (or dbt) and writes pipeline_run_metadata.
    When SNOWFLAKE_ACCOUNT is absent, execution is skipped gracefully and the
    logical view names are still reported.

    Request body: { "run_id": "..." }
    Returns: full run state including output_detail.
    """
    body = request.get_json() or {}
    run, run_id, job_id, err = _get_or_create_run(body)
    if err:
        return err

    promote_to_current = bool(body.get("promote_to_current", False))
    promote_tables = body.get("promote_tables")

    # Works with both old flow (needs _phase_a_result) and new 5-stage flow (needs _merge_result or cleanse_detail)
    has_merge = bool(run.get("_merge_result"))
    has_old_cleanse = bool(run.get("_phase_a_result"))
    has_new_cleanse = bool(run.get("cleanse_detail") and run["cleanse_detail"].get("table_results"))

    if not has_merge and not has_old_cleanse and not has_new_cleanse:
        return jsonify({"error": "A prior stage (cleanse or merge) must be completed first"}), 400

    run["status"] = "running"
    _set_stage(run, "output", "running")

    try:
        _cached = None
        try:
            _cached, _excluded = _get_filtered_tables(run_id, run)
        except Exception:
            try:
                _cached = _df_cache_read(run_id)
            except Exception:
                pass

        import pandas as pd

        if has_merge:
            from src.models.schemas import MergeResult, AnalysisResult
            merge_result = MergeResult(**run["_merge_result"])

            # Build analysis_results dict for per-table output (excluding metadata)
            analysis_dict = {}
            analysis_raw = run.get("_analysis_result")
            arch_results = run.get("_architect_results", {})
            metadata_tables = {t for t, r in arch_results.items() if r.get("classification") == "metadata"}
            if analysis_raw:
                ar = AnalysisResult(**analysis_raw)
                for tr in ar.table_results:
                    if tr.table_name not in metadata_tables:
                        analysis_dict[tr.table_name] = tr

            if isinstance(_cached, dict) and len(_cached) > 0:
                from src.output import materialize_tables
                load_detail = run.get("load_detail") or {}
                t0 = time.monotonic()
                output_result = materialize_tables(
                    _cached,
                    merge_result,
                    analysis_results=analysis_dict,
                    source_file=load_detail.get("file_name"),
                )
                elapsed = time.monotonic() - t0
            else:
                _out_df = _cached if isinstance(_cached, pd.DataFrame) else (
                    next(iter(_cached.values()), pd.DataFrame()) if isinstance(_cached, dict) else pd.DataFrame()
                )
                from src.output import materialize_merged
                t0 = time.monotonic()
                output_result = materialize_merged(
                    _out_df,
                    merge_result,
                    analysis_detail=run.get("analysis_detail"),
                )
                elapsed = time.monotonic() - t0
        else:
            _out_df = _cached if isinstance(_cached, pd.DataFrame) else (
                next(iter(_cached.values()), pd.DataFrame()) if isinstance(_cached, dict) else pd.DataFrame()
            )
            from src.models.schemas import CleanseResult, CleansePhaseAResult, AttributeMapping
            
            # Fallback if phase_a result is missing (e.g. if Stage 3A was skipped or failed)
            phase_a_raw = run.get("_phase_a_result")
            if phase_a_raw:
                phase_a_result = CleansePhaseAResult(**phase_a_raw)
                source_id = phase_a_result.source_id
            else:
                source_id = run.get("source_id") or f"src_{run_id[:8]}"
                row_count = len(_out_df) if _out_df is not None else 0
                phase_a_result = CleansePhaseAResult(
                    run_id=run_id,
                    source_id=source_id,
                    staging_table=f"stg_{source_id[:8]}",
                    row_count_in=row_count,
                    row_count_out=row_count,
                )

            mappings_raw = (run.get("cleanse_detail") or {}).get("phase_b") or {}
            mappings = [
                AttributeMapping(**m)
                for m in (mappings_raw.get("attribute_mappings") or [])
            ]

            cleanse_result = CleanseResult(
                run_id=run_id,
                source_id=source_id,
                phase_a=phase_a_result,
                attribute_mappings=mappings,
                cleansed_table=f"cln_{source_id[:8]}",
                row_count_final=run.get("total_rows") or 0,
            )

            from src.output import materialize
            t0 = time.monotonic()
            output_result = materialize(
                cleanse_result,
                df=_out_df,
                analysis_detail=run.get("analysis_detail"),
            )
            elapsed = time.monotonic() - t0

        summary, promotion_results, promoted_names = _apply_promotions_and_build_summary(
            run=run,
            run_id=run_id,
            output_result=output_result,
            tables_dict=_cached if isinstance(_cached, dict) else {},
            promote_to_current=promote_to_current,
            promote_tables=promote_tables,
        )

        _local_id = None
        for _mv in output_result.materialized_views:
            if "pipeline_results#" in _mv:
                try:
                    _local_id = int(_mv.split("#")[1].split(" ")[0])
                except Exception:
                    pass

        manifest_data = None
        if output_result.manifest:
            manifest_data = output_result.manifest.model_dump()

        run["output_detail"] = {
            "target":               "snowflake" if os.environ.get("SNOWFLAKE_ACCOUNT") else "local_sqlite",
            "materialization":      "dbt" if os.environ.get("USE_DBT") else ("direct_sql" if os.environ.get("SNOWFLAKE_ACCOUNT") else "local_sqlite"),
            "materialized_views":   output_result.materialized_views,
            "local_result_id":      _local_id,
            "elapsed_seconds":      round(elapsed, 2),
            "table_results":        [tr.model_dump() for tr in output_result.table_results],
            "manifest":             manifest_data,
            "summary":              summary,
            "promotion":            {
                "promoted_tables": promoted_names,
                "results": promotion_results,
            },
            "pipeline_run_metadata": {
                "run_id":    run_id,
                "stage":     "output",
                "status":    "complete",
                "row_count": output_result.row_count,
            },
        }
        # Write output snapshot so preview stays available after cache cleanup
        if isinstance(_cached, dict) and _cached:
            _df_snapshot_write(run_id, "output", _cached)
        elif isinstance(_cached, pd.DataFrame) and len(_cached) > 0:
            _df_snapshot_write(run_id, "output", _cached)

        # Register output tables with the post-pipeline data catalog
        _register_tables_in_catalog(run, run_id, _cached)

        _set_stage(run, "output", "complete", row_count=output_result.row_count, elapsed=round(elapsed, 2))
        run["status"] = "complete"
        run["completed_at"] = datetime.utcnow().isoformat()
        # Only delete the main cache file; keep snapshots for preview
        _df_cache_delete_main(run_id)
        return jsonify({**run, "run_id": run_id})

    except Exception as exc:
        run["status"] = "error"
        run["error_message"] = str(exc)
        _set_stage(run, "output", "error")
        return jsonify({"error": str(exc), "run": run}), 500


@imports_bp.route('/api/pipeline/export/<run_id>', methods=['GET'])
@require_roles("admin", "analyst")
def api_pipeline_export(run_id: str):
    """
    Export pipeline results as CSV zip or multi-sheet Excel.

    Query params:
        format: "csv" (default) or "excel"
    """
    import pandas as pd
    export_format = (request.args.get("format") or "csv").strip().lower()

    run = _PIPELINE_RUNS.get(run_id)
    if not run:
        return api_error("Pipeline run not found", 404)

    try:
        cached = _df_cache_read(run_id)
    except FileNotFoundError:
        try:
            cached = _df_snapshot_read(run_id, "output")
        except FileNotFoundError:
            try:
                cached = _df_snapshot_read(run_id, "merge")
            except FileNotFoundError:
                return api_error("No pipeline data available for export", 404)

    if isinstance(cached, pd.DataFrame):
        tables_dict = {"table_1": cached}
    elif isinstance(cached, dict):
        tables_dict = cached
    else:
        return api_error("Unexpected data format in cache", 500)

    from src.output import export_tables_csv_zip, export_tables_excel

    if export_format == "excel":
        data = export_tables_excel(tables_dict)
        return Response(
            data,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename=pipeline_{run_id[:8]}.xlsx"},
        )
    else:
        data = export_tables_csv_zip(tables_dict)
        return Response(
            data,
            mimetype="application/zip",
            headers={"Content-Disposition": f"attachment; filename=pipeline_{run_id[:8]}_csv.zip"},
        )


@imports_bp.route('/api/pipeline/preview/<run_id>/<stage>', methods=['GET'])
@require_roles("admin", "analyst")
def api_pipeline_preview(run_id: str, stage: str):
    """
    Return a data preview (up to 200 rows) for a pipeline stage snapshot.

    Query params:
        table  — name of a specific table/sheet to preview (from `available_tables`).
                 If omitted, returns the first table.

    Returns: { columns, dtypes, rows, total_rows, stage, current_table, available_tables }
    """
    import pandas as pd
    import math

    MAX_PREVIEW_ROWS = 200
    requested_table = request.args.get("table", None)

    def _df_to_preview(df, available=None, current=None):
        cols = list(df.columns)
        dtypes = {c: str(df[c].dtype) for c in cols}
        total = len(df)
        sample = df.head(MAX_PREVIEW_ROWS)

        def _safe(v):
            if v is None:
                return None
            try:
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return None
            except Exception:
                pass
            return v

        rows = [[_safe(row[c]) for c in cols] for row in sample.to_dict(orient="records")]
        result = {"columns": cols, "dtypes": dtypes, "rows": rows, "total_rows": total, "stage": stage}
        if available is not None:
            result["available_tables"] = available
        if current is not None:
            result["current_table"] = current
        return result

    def _pick_from_dict(tables_dict):
        """Select a single DataFrame from a dict based on requested_table param.
        Supports exact match and prefix match (e.g. 'Sheet1' matches 'Sheet1__region_0')."""
        names = list(tables_dict.keys())
        if requested_table:
            if requested_table in tables_dict:
                return tables_dict[requested_table], names, requested_table
            prefix = requested_table + "__"
            matches = [k for k in names if k.startswith(prefix)]
            if matches:
                return tables_dict[matches[0]], names, matches[0]
        first_key = names[0] if names else None
        df = tables_dict[first_key] if first_key else pd.DataFrame()
        return df, names, first_key

    valid_stages = ("load", "reshape", "map", "analyze", "cleanse", "merge", "output")
    if stage not in valid_stages:
        return jsonify({"error": f"Invalid stage '{stage}'. Must be one of: {valid_stages}"}), 400

    # Try named snapshot file first
    try:
        data = _df_snapshot_read(run_id, stage)
        if isinstance(data, dict):
            df, avail, cur = _pick_from_dict(data)
        else:
            df, avail, cur = data, None, None
        return jsonify(_df_to_preview(df, avail, cur))
    except FileNotFoundError:
        pass
    except Exception as exc:
        return jsonify({"error": f"Snapshot read error: {exc}"}), 500

    # Fallback: try the main DataFrame cache (covers merge, output, etc.)
    try:
        cached = _df_cache_read(run_id)
        if isinstance(cached, dict):
            df, avail, cur = _pick_from_dict(cached)
        else:
            df, avail, cur = cached, None, None
        return jsonify(_df_to_preview(df, avail, cur))
    except FileNotFoundError:
        pass
    except Exception as exc:
        return jsonify({"error": f"Cache fallback error: {exc}"}), 500

    # Last resort for 'load': read from DB import_rows
    if stage == "load":
        try:
            run = _PIPELINE_RUNS.get(run_id)
            job_id = run.get("job_id") if run else None
            if not job_id:
                return jsonify({"error": "No cached snapshot and job_id not in run state"}), 404
            wide = import_svc.get_import_rows_wide(g.db, int(job_id), page=1, per_page=500_000)
            rows_data = wide.get("data") or []
            if not rows_data:
                return jsonify({"error": "No import rows found in DB"}), 404
            df = pd.DataFrame(rows_data)
            return jsonify(_df_to_preview(df))
        except Exception as exc:
            return jsonify({"error": f"DB fallback error: {exc}"}), 500

    return jsonify({"error": f"No snapshot available for run_id={run_id} stage={stage}"}), 404


def _set_stage(run: dict, name: str, status: str, row_count=None, elapsed=None) -> None:
    for s in run["stages"]:
        if s["stage"] == name:
            s["status"] = status
            if row_count is not None:
                s["row_count"] = row_count
            if elapsed is not None:
                s["elapsed_seconds"] = elapsed
            break




def _make_run_dict(run_id: str, job_id: int, skip_llm: bool = False, started_at: str = None) -> dict:
    """Return a fresh pipeline run state dict."""
    return {
        "run_id": run_id,
        "job_id": job_id,
        "status": "pending",
        "skip_llm": skip_llm,
        "stages": [
            {"stage": "load",    "status": "pending", "row_count": None, "elapsed_seconds": None},
            {"stage": "analyze", "status": "pending", "row_count": None, "elapsed_seconds": None},
            {"stage": "model",   "status": "pending", "row_count": None, "elapsed_seconds": None},
            {"stage": "cleanse", "status": "pending", "row_count": None, "elapsed_seconds": None},
            {"stage": "improve", "status": "pending", "row_count": None, "elapsed_seconds": None},
            {"stage": "output",  "status": "pending", "row_count": None, "elapsed_seconds": None},
        ],
        "guardrail_event":     None,
        "guardrail_resolved":  False,
        "guardrail_resolution": None,
        "total_rows":          0,
        "attributes_mapped":   0,
        "unmapped_count":      0,
        "started_at":          started_at or datetime.utcnow().isoformat(),
        "completed_at":        None,
        "error_message":       None,
        "load_detail":         None,
        "analysis_detail":     None,
        "model_detail":        None,
        "cleanse_detail":      None,
        "improve_detail":      None,
        "merge_detail":        None,
        "output_detail":       None,
        "llm_audit":           None,
        # Internal state for stage-by-stage execution
        "_load_result":        None,
        "_analysis_result":    None,
        "_phase_a_result":     None,
        "_merge_proposal":     None,
        "_merge_result":       None,
        "_source_id":          "",
        "_df_cache_path":      None,
        "_raw_samples":        {},   # table_name -> first 15 rows as CSV text
        "_user_overrides":     {},   # table_name -> {dataset_type, grain}
        "_architect_results":  {},   # table_name -> ArchitectCodeGenResult dict
        "_promoted_tables":    [],   # table_name list promoted to current
    }


# ---------------------------------------------------------------------------
# DataFrame cache helpers (Parquet on disk, keyed by run_id)
# ---------------------------------------------------------------------------

_PIPELINE_TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tmp", "pipeline")

# Valid snapshot stage names for per-stage cache files
_SNAPSHOT_STAGES = ("load", "reshape", "map", "analyze", "cleanse", "merge", "output")


def _register_tables_in_catalog(run: dict, run_id: str, cached_tables) -> None:
    """Register pipeline output tables with the post-pipeline MetadataCatalog.

    Best-effort: logs warnings on failure so the output stage still succeeds.
    """
    import logging
    import pandas as pd
    _log = logging.getLogger(__name__)

    try:
        from src.data_layer.models import DataLayerConfig
        from src.data_layer.catalog import MetadataCatalog

        catalog = MetadataCatalog(DataLayerConfig())
        load_detail = run.get("load_detail") or {}
        source_file = load_detail.get("file_name", "")
        arch_results = run.get("_architect_results", {})
        metadata_tables = {
            t for t, r in arch_results.items()
            if r.get("classification") == "metadata"
        }

        if isinstance(cached_tables, pd.DataFrame):
            tables_iter = {"main": cached_tables}
        elif isinstance(cached_tables, dict):
            tables_iter = cached_tables
        else:
            _log.warning("catalog_register_skip: no valid tables to register")
            return

        registered = []
        for table_name, df in tables_iter.items():
            if table_name in metadata_tables:
                continue
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                continue

            parts = table_name.split("__")
            source_sheet = parts[0] if len(parts) > 1 else ""
            region_idx = 0
            if len(parts) > 1:
                try:
                    region_idx = int(parts[-1].replace("table_", ""))
                except (ValueError, IndexError):
                    pass

            ct = catalog.register_table(
                df,
                table_name=table_name,
                source_file=source_file,
                source_sheet=source_sheet,
                region_index=region_idx,
            )
            registered.append(ct.table_name)

        run["_catalog_registered"] = registered
        _log.info("catalog_registered tables=%s run_id=%s", registered, run_id)

    except Exception as exc:
        _log.warning("catalog_register_error: %s", exc, exc_info=True)


def _df_cache_write(run_id: str, df) -> str:
    """Persist df to tmp/pipeline/{run_id}.pkl using pickle; return the file path."""
    import pickle
    os.makedirs(_PIPELINE_TMP, exist_ok=True)
    path = os.path.join(_PIPELINE_TMP, f"{run_id}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _df_cache_read(run_id: str):
    """Read back the cached DataFrame for run_id."""
    import pickle
    path = os.path.join(_PIPELINE_TMP, f"{run_id}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No DataFrame cache found for run_id {run_id} at {path}")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _df_snapshot_write(run_id: str, stage: str, df) -> None:
    """Write a named stage snapshot: tmp/pipeline/{run_id}_{stage}.pkl."""
    import pickle
    if stage not in _SNAPSHOT_STAGES:
        return
    os.makedirs(_PIPELINE_TMP, exist_ok=True)
    path = os.path.join(_PIPELINE_TMP, f"{run_id}_{stage}.pkl")
    try:
        with open(path, "wb") as fh:
            pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def _df_snapshot_read(run_id: str, stage: str):
    """Read a named stage snapshot; raises FileNotFoundError if absent."""
    import pickle
    if stage not in _SNAPSHOT_STAGES:
        raise ValueError(f"Unknown snapshot stage: {stage}")
    path = os.path.join(_PIPELINE_TMP, f"{run_id}_{stage}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No snapshot for run_id={run_id} stage={stage}")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _df_cache_delete_main(run_id: str) -> None:
    """Remove only the main cached pickle file; keep stage snapshots for preview."""
    path = os.path.join(_PIPELINE_TMP, f"{run_id}.pkl")
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def _df_cache_delete(run_id: str) -> None:
    """Remove the main cached pickle file and all stage snapshots after the pipeline completes."""
    paths = [os.path.join(_PIPELINE_TMP, f"{run_id}.pkl")]
    for stage in _SNAPSHOT_STAGES:
        paths.append(os.path.join(_PIPELINE_TMP, f"{run_id}_{stage}.pkl"))
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


def _run_pipeline_background(run_id: str, job_id: int, app) -> None:
    """
    Execute the 4-stage pipeline against an existing import job.

    Stage 1 (LOAD) is a pass-through — the data is already stored in the DB.
    Stages 2-4 run the src/ pipeline modules on the recovered DataFrame.
    Phase B (LLM semantic map) is skipped gracefully when no API key is set.
    Runs inside an explicit app context so DB sessions work in background threads.
    """
    import pandas as pd

    run = _PIPELINE_RUNS[run_id]
    run["status"] = "running"

    with app.app_context():
        from database import get_session_factory
        db = get_session_factory()()
        try:
            _execute_pipeline_stages(run, run_id, job_id, db)
        finally:
            db.close()
            _df_cache_delete(run_id)


def _execute_pipeline_stages(run: dict, run_id: str, job_id: int, db) -> None:
    """Core 5-stage pipeline: Load → Analyze → Cleanse → Merge → Output."""
    import pandas as pd

    try:
        # ── Stage 1: LOAD (data already in DB) ──────────────────────────
        t0 = time.monotonic()
        _set_stage(run, "load", "running")

        import json as _json
        job = db.query(ImportJob).filter(ImportJob.id == job_id).first()
        if not job:
            raise ValueError(f"Import job #{job_id} not found.")
        job_source_type = (job.source_type or "csv").lower()
        job_source_ref  = job.source_ref or ""
        job_mapped_cols = {}
        try:
            if job.mapped_columns_json:
                job_mapped_cols = _json.loads(job.mapped_columns_json)
        except Exception:
            pass
        job_options_bg = {}
        try:
            if job.options_json:
                job_options_bg = _json.loads(job.options_json)
        except Exception:
            pass

        wide = import_svc.get_import_rows_wide(db, job_id, page=1, per_page=500_000)
        rows = wide.get("data") or []
        if not rows:
            raise ValueError(f"Import job #{job_id} has no data rows.")

        df = pd.DataFrame(rows)
        source_id = str(uuid.uuid4())
        table_name_key = f"import_job_{job_id}"

        # Split by _sheet_name (and _region_id) so each sheet/region is separate
        meta_cols = []
        if "_sheet_name" in df.columns:
            meta_cols.append("_sheet_name")
        if "_region_id" in df.columns:
            meta_cols.append("_region_id")

        if meta_cols:
            tables_dict = {}
            for group_key, sdf in df.groupby(meta_cols, sort=False):
                if isinstance(group_key, tuple):
                    label = "__".join(str(k) for k in group_key)
                else:
                    label = str(group_key)
                cleaned = sdf.drop(columns=meta_cols, errors="ignore").reset_index(drop=True)
                cleaned = cleaned.dropna(axis=1, how="all")
                tables_dict[label] = cleaned
        else:
            tables_dict = {table_name_key: df}

        from src.models.schemas import LoadResult, SourceType, TableLoadMeta, SheetLoadResult, DataRegion
        src_type_enum = SourceType.EXCEL if job_source_type in ("excel", "xlsx", "xls") else SourceType.CSV
        
        tables_meta = []
        sheets_res = []
        
        _bg_sheets_meta = None
        if job_source_type in ("excel", "xlsx", "xls"):
            _bg_sheets_meta = job_options_bg.get("sheets_meta") or None
            
            if _bg_sheets_meta:
                for sm in _bg_sheets_meta:
                    sheet_name = sm.get("name", "")
                    regions = []
                    for rm in sm.get("regions", []):
                        r_id = rm.get("region_id", "")
                        r_cols = rm.get("columns", [])
                        region_obj = DataRegion(
                            region_id=r_id,
                            sheet_name=sheet_name,
                            start_row=rm.get("start_row", 0),
                            end_row=rm.get("end_row", 0),
                            row_count=rm.get("row_count", 0),
                            col_count=rm.get("col_count", 0),
                            column_names=r_cols,
                            has_title_block=rm.get("has_title", False),
                            has_footnotes=rm.get("has_footnotes", False)
                        )
                        regions.append(region_obj)
                        
                        table_key = f"{sheet_name}__{r_id}"
                        tdf = tables_dict.get(table_key)
                        if tdf is not None:
                            tables_meta.append(TableLoadMeta(
                                table_name=table_key,
                                sheet_name=sheet_name,
                                region_id=r_id,
                                row_count=len(tdf),
                                col_count=len(tdf.columns),
                                column_names=list(tdf.columns),
                                dtypes={c: str(tdf[c].dtype) for c in tdf.columns},
                                region=region_obj
                            ))
                            
                    if not regions and not sm.get("empty", True):
                        tdf = tables_dict.get(sheet_name)
                        if tdf is not None:
                            tables_meta.append(TableLoadMeta(
                                table_name=sheet_name,
                                sheet_name=sheet_name,
                                row_count=len(tdf),
                                col_count=len(tdf.columns),
                                column_names=list(tdf.columns),
                                dtypes={c: str(tdf[c].dtype) for c in tdf.columns},
                            ))
                            
                    sheets_res.append(SheetLoadResult(
                        sheet_name=sheet_name,
                        regions=regions,
                        tables={t.table_name: t for t in tables_meta if t.sheet_name == sheet_name},
                        is_hidden=sm.get("hidden", False),
                        raw_row_count=sm.get("row_count", 0),
                        raw_col_count=sm.get("col_count", 0)
                    ))
        
        if not tables_meta:
            for tname, tdf in tables_dict.items():
                tables_meta.append(TableLoadMeta(
                    table_name=tname,
                    row_count=len(tdf),
                    col_count=len(tdf.columns),
                    column_names=list(tdf.columns),
                    dtypes={c: str(tdf[c].dtype) for c in tdf.columns}
                ))

        load_result = LoadResult(
            source_id=source_id,
            run_id=run_id,
            source_type=src_type_enum,
            row_count=len(df),
            col_count=len(df.columns),
            schema_name="raw_landing",
            table_name=table_name_key,
            column_names=list(df.columns),
            tables=tables_meta,
            sheets=sheets_res,
        )
        elapsed_load = time.monotonic() - t0

        _bg_sheets_meta = None
        if job_source_type in ("excel", "xlsx", "xls"):
            _bg_sheets_meta = job_options_bg.get("sheets_meta") or None

        run["load_detail"] = {
            "source_type":       job_source_type,
            "file_name":         job_source_ref,
            "job_name":          job.name,
            "row_count":         len(df),
            "col_count":         len(df.columns),
            "column_names":      list(df.columns),
            "schema_name":       "raw_landing",
            "table_name":        table_name_key,
            "variable_count":    job.variable_count,
            "sheets_meta":       _bg_sheets_meta,
            "table_names":       list(tables_dict.keys()),
            "table_row_counts":  {k: len(v) for k, v in tables_dict.items()},
            "pre_mapped_cols":   job_mapped_cols,
            "import_job_status": job.status,
        }
        run["_load_result"] = load_result.model_dump()
        _set_stage(run, "load", "complete", row_count=len(df), elapsed=round(elapsed_load, 2))
        run["total_rows"] = len(df)

        cache_path = _df_cache_write(run_id, tables_dict)
        _df_snapshot_write(run_id, "load", tables_dict)
        run["_df_cache_path"] = cache_path

        # ── Stage 2: ANALYZE ────────────────────────────────────────────
        t1 = time.monotonic()
        _set_stage(run, "analyze", "running")

        from src.analyzer import analyze, analyze_table
        analysis = analyze(df, load_result)
        if not analysis.table_results:
            tr = analyze_table(df, table_name_key)
            analysis.table_results = [tr]
        elapsed_analyze = time.monotonic() - t1

        _load_detail = run.get("load_detail", {})
        _sheets_meta = _load_detail.get("sheets_meta")
        _combined_sheets = _sheets_meta if _sheets_meta and len(_sheets_meta) > 1 else None

        run["analysis_detail"] = {
            "shape_type":              analysis.shape_type.value,
            "grain":                   analysis.grain.value,
            "key_columns":             analysis.key_columns,
            "attribute_count":         analysis.attribute_count,
            "numeric_col_count":       analysis.numeric_col_count,
            "total_col_count":         analysis.total_col_count,
            "temporal_columns":        analysis.temporal_columns,
            "guardrail_triggered":     analysis.guardrail_triggered,
            "combined_sheets":         _combined_sheets,
            "total_rows_combined":     len(df) if _combined_sheets else None,
            "table_results":           [tr.model_dump() for tr in analysis.table_results],
            "numeric_fill_rate":       round(analysis.numeric_fill_rate, 4),
            "all_null_col_count":      analysis.all_null_col_count,
            "duplicate_row_count":     analysis.duplicate_row_count,
            "cross_tab_suspected":     analysis.cross_tab_suspected,
            "cross_tab_row_dims":      analysis.cross_tab_row_dims,
            "cross_tab_col_dims":      analysis.cross_tab_col_dims,
            "import_verdict":          analysis.import_verdict.value,
            "import_verdict_reasons":  analysis.import_verdict_reasons,
        }
        run["_analysis_result"] = analysis.model_dump()

        if analysis.guardrail_triggered:
            run["guardrail_event"] = {
                "event":            "guardrail_triggered",
                "attribute_count":  analysis.attribute_count,
                "action_required":  "user_confirm",
                "options":          ["OK", "STOP"],
            }
            run["status"] = "paused"
            _set_stage(run, "analyze", "paused", row_count=len(df), elapsed=round(elapsed_analyze, 2))

            for _ in range(600):
                time.sleep(0.5)
                if run.get("guardrail_resolved"):
                    break

            if run.get("guardrail_resolution") == "STOP" or not run.get("guardrail_resolved"):
                run["status"] = "complete"
                run["completed_at"] = datetime.utcnow().isoformat()
                _set_stage(run, "analyze", "complete", row_count=len(df), elapsed=round(elapsed_analyze, 2))
                return

            run["status"] = "running"
            run["guardrail_event"] = None

        _set_stage(run, "analyze", "complete", row_count=len(df), elapsed=round(elapsed_analyze, 2))

        # ── Stage 3: CLEANSE (clean only, no reshape) ───────────────────
        t2 = time.monotonic()
        _set_stage(run, "cleanse", "running")

        from src.cleanser import cleanse_tables
        cleaned_tables, cleanse_results = cleanse_tables(tables_dict)
        elapsed_cleanse = time.monotonic() - t2

        _df_cache_write(run_id, cleaned_tables)
        _df_snapshot_write(run_id, "cleanse", cleaned_tables)

        total_rows_out = sum(r.row_count_out for r in cleanse_results)
        run["cleanse_detail"] = {
            "table_results": [r.model_dump() for r in cleanse_results],
            "total_rows_in": sum(r.row_count_in for r in cleanse_results),
            "total_rows_out": total_rows_out,
            "total_null_cols_dropped": sum(len(r.null_cols_dropped) for r in cleanse_results),
            "total_dupes_dropped": sum(r.duplicate_rows_dropped for r in cleanse_results),
            "elapsed_seconds": round(elapsed_cleanse, 2),
        }
        _set_stage(run, "cleanse", "complete", row_count=total_rows_out, elapsed=round(elapsed_cleanse, 2))

        # ── Stage 4: RESHAPE & VALIDATE (per-table, no concat) ─────────
        t3 = time.monotonic()
        _set_stage(run, "merge", "running")

        from src.merger import detect_structure, propose_merge, execute_reshape
        analysis_dict = {tr.table_name: tr for tr in analysis.table_results} if analysis.table_results else {}
        structures = detect_structure(cleaned_tables, analysis_dict)
        proposal = propose_merge(cleaned_tables, structures, run_id=run_id, source_id=source_id)
        reshaped_tables, merge_result = execute_reshape(cleaned_tables, proposal, analysis_dict)
        elapsed_merge = time.monotonic() - t3

        _df_cache_write(run_id, reshaped_tables)
        _df_snapshot_write(run_id, "merge", reshaped_tables)
        run["_merge_result"] = merge_result.model_dump()
        run["_merge_proposal"] = proposal.model_dump()
        total_rows_reshape = sum(len(tdf) for tdf in reshaped_tables.values())
        run["total_rows"] = total_rows_reshape

        run["merge_detail"] = {
            "status": "complete",
            "proposal": proposal.model_dump(),
            "result": merge_result.model_dump(),
            "structures": {k: v.model_dump() for k, v in structures.items()},
            "table_count": len(reshaped_tables),
            "consistency_issues": [i.model_dump() for i in merge_result.consistency_issues],
            "elapsed_seconds": round(elapsed_merge, 2),
        }
        _set_stage(run, "merge", "complete", row_count=total_rows_reshape, elapsed=round(elapsed_merge, 2))

        # ── Stage 5: OUTPUT (per-table) ──────────────────────────────────
        t4 = time.monotonic()
        _set_stage(run, "output", "running")

        from src.output import materialize_tables
        _load_detail = run.get("load_detail") or {}
        output_result = materialize_tables(
            reshaped_tables,
            merge_result,
            analysis_results=analysis_dict,
            source_file=_load_detail.get("file_name"),
        )
        elapsed_output = time.monotonic() - t4

        summary, promotion_results, promoted_names = _apply_promotions_and_build_summary(
            run=run,
            run_id=run_id,
            output_result=output_result,
            tables_dict=reshaped_tables,
            promote_to_current=False,
            promote_tables=None,
        )

        manifest_data = output_result.manifest.model_dump() if output_result.manifest else None
        run["output_detail"] = {
            "target":               "snowflake" if os.environ.get("SNOWFLAKE_ACCOUNT") else "local_sqlite",
            "materialization":      "dbt" if os.environ.get("USE_DBT") else ("direct_sql" if os.environ.get("SNOWFLAKE_ACCOUNT") else "local_sqlite"),
            "materialized_views":   output_result.materialized_views,
            "table_results":        [tr.model_dump() for tr in output_result.table_results],
            "manifest":             manifest_data,
            "summary":              summary,
            "promotion":            {
                "promoted_tables": promoted_names,
                "results": promotion_results,
            },
            "elapsed_seconds":      round(elapsed_output, 2),
            "pipeline_run_metadata": {
                "run_id":    run_id,
                "stage":     "output",
                "status":    "complete",
                "row_count": output_result.row_count,
            },
        }
        _set_stage(run, "output", "complete", row_count=total_rows_reshape, elapsed=round(elapsed_output, 2))

        _register_tables_in_catalog(run, run_id, reshaped_tables)

        run["status"]       = "complete"
        run["completed_at"] = datetime.utcnow().isoformat()

    except Exception as exc:
        import traceback as _tb
        run["status"]       = "error"
        run["error_message"] = str(exc)
        run["completed_at"] = datetime.utcnow().isoformat()
        for s in run["stages"]:
            if s["status"] in ("running", "pending"):
                s["status"] = "error"
                break
