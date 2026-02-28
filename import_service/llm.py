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

from import_service.cache import _is_truthy, is_llm_enabled
from import_service.transform import build_default_plan, _to_jsonable

def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidate = raw[start : end + 1]
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _check_suggest_rate_limit(actor_key: str) -> bool:
    now = _utcnow()
    bucket = now.strftime("%Y%m%d%H")
    with _suggest_lock:
        rate = _suggest_rate.setdefault(actor_key or "anonymous", {})
        # prune old hourly buckets
        old_keys = [k for k in rate.keys() if k != bucket]
        for k in old_keys:
            rate.pop(k, None)
        used = int(rate.get(bucket, 0))
        if used >= SUGGEST_PLAN_LIMIT_PER_HOUR:
            return False
        rate[bucket] = used + 1
        return True


def suggest_plan(preview_table: Dict[str, Any], user_hint: str = "", actor_key: str = "anonymous") -> Dict[str, Any]:
    columns = preview_table.get("columns") or []
    dtypes = preview_table.get("dtypes") or {}
    sample_rows = preview_table.get("sample_rows") or []
    default_plan = build_default_plan(columns, dtypes=dtypes, sample_rows=sample_rows)
    if not is_llm_enabled():
        return {**default_plan, "suggestion_source": "default", "note": "LLM suggestion is disabled."}
    if not _check_suggest_rate_limit(actor_key):
        return {
            **default_plan,
            "suggestion_source": "default",
            "note": f"Suggest-plan limit reached ({SUGGEST_PLAN_LIMIT_PER_HOUR}/hour).",
        }

    schema = {
        "columns": columns,
        "dtypes": preview_table.get("dtypes") or {},
        "sample_rows": preview_table.get("sample_rows") or [],
    }
    prompt = (
        "You are helping configure a tabular data import.\n"
        "Return JSON only with keys: id_columns (array of strings), period_column (string|null), "
        "value_columns (array of strings), cleaning_options (object with booleans: drop_all_null_rows, "
        "drop_all_null_columns, infer_types, parse_dates, drop_duplicates).\n"
        f"Schema summary:\n{json.dumps(schema, indent=2)}\n"
        f"User hint (optional): {user_hint or ''}\n"
        "Keep only columns present in schema.columns."
    )
    try:
        from services.llm import LLMService
        raw = LLMService().invoke(prompt, max_tokens=700, temperature=0.1)
    except Exception:
        raw = ""
    parsed = _extract_json_object(raw or "")
    if not parsed:
        return {**default_plan, "suggestion_source": "default", "note": "Could not parse model output."}

    id_columns = [c for c in (parsed.get("id_columns") or []) if c in columns]
    period_column = parsed.get("period_column")
    if period_column not in columns:
        period_column = None
    value_columns = [c for c in (parsed.get("value_columns") or []) if c in columns and c not in set(id_columns)]
    if period_column in value_columns:
        value_columns = [c for c in value_columns if c != period_column]
    if not value_columns:
        value_columns = default_plan["value_columns"]

    cleaning_defaults = default_plan["cleaning_options"]
    cleaning_options = dict(cleaning_defaults)
    model_cleaning = parsed.get("cleaning_options") or {}
    for k in cleaning_defaults.keys():
        if k in model_cleaning:
            cleaning_options[k] = bool(model_cleaning[k])

    return {
        "id_columns": id_columns or default_plan["id_columns"],
        "period_column": period_column,
        "value_columns": value_columns,
        "cleaning_options": cleaning_options,
        "suggestion_source": "llm",
    }


def analyze_data(preview_table: Dict[str, Any], actor_key: str = "anonymous") -> Dict[str, Any]:
    """Generate AI insights about a preview table: column descriptions, quality notes, summary."""
    fallback: Dict[str, Any] = {
        "column_descriptions": {},
        "quality_notes": [],
        "sheet_summary": "",
        "suggested_dataset_name": "",
    }
    if not is_llm_enabled():
        return {**fallback, "source": "disabled"}
    if not _check_suggest_rate_limit(actor_key):
        return {**fallback, "source": "rate_limited"}

    schema = {
        "columns": preview_table.get("columns") or [],
        "dtypes": preview_table.get("dtypes") or {},
        "sample_rows": (preview_table.get("sample_rows") or [])[:10],
        "row_count": preview_table.get("row_count", 0),
        "table_name": preview_table.get("table_name", ""),
    }
    prompt = (
        "You are an expert data analyst helping configure a tabular data import for "
        "prudenceAI, an insurance and actuarial analytics platform.\n\n"
        "Analyze the following table and return JSON only with these keys:\n"
        "- column_descriptions: object mapping each column name to a concise 1-line description\n"
        "- quality_notes: array of up to 5 short strings noting data quality observations "
        "(high null %, mixed types, potential outliers, formatting issues)\n"
        "- sheet_summary: 1 sentence describing what this table likely represents\n"
        "- suggested_dataset_name: a short human-friendly name for this dataset\n\n"
        f"Schema:\n{json.dumps(schema, indent=2)}\n\n"
        "Return ONLY valid JSON, no markdown fences."
    )
    try:
        from services.llm import LLMService
        raw = LLMService().invoke(prompt, max_tokens=1000, temperature=0.1)
    except Exception:
        raw = ""
    parsed = _extract_json_object(raw or "")
    if not parsed:
        return {**fallback, "source": "llm_error"}
    return {
        "column_descriptions": parsed.get("column_descriptions") or {},
        "quality_notes": (parsed.get("quality_notes") or [])[:5],
        "sheet_summary": parsed.get("sheet_summary") or "",
        "suggested_dataset_name": parsed.get("suggested_dataset_name") or "",
        "source": "llm",
    }


def chat_import(
    messages: List[Dict[str, str]],
    preview_table: Dict[str, Any],
    current_plan: Dict[str, Any],
    actor_key: str = "anonymous",
) -> Dict[str, Any]:
    """Conversational AI copilot for import plan refinement."""
    if not is_llm_enabled():
        return {"message": "AI features are currently disabled.", "plan_update": None}
    if not _check_suggest_rate_limit(actor_key):
        return {"message": "Rate limit reached. Please try again later.", "plan_update": None}

    columns = preview_table.get("columns") or []
    schema = {
        "columns": columns,
        "dtypes": preview_table.get("dtypes") or {},
        "sample_rows": (preview_table.get("sample_rows") or [])[:5],
    }
    system_msg = (
        "You are an AI assistant embedded in prudenceAI, an insurance and actuarial analytics platform.\n"
        "You are helping the user configure a data import. You have access to the table schema and the "
        "user's current import plan.\n\n"
        f"Table schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Current import plan:\n{json.dumps(current_plan, indent=2)}\n\n"
        "RULES:\n"
        "- When the user asks you to change the plan (add/remove columns, change roles, etc.), "
        "include a JSON block in your response with key 'plan_update' containing the FULL updated plan "
        "with keys: id_columns, period_column, value_columns, cleaning_options.\n"
        "- Wrap the plan JSON in ```json ... ``` fences.\n"
        "- When answering questions without plan changes, respond naturally without JSON.\n"
        "- Be concise and helpful. Only reference columns that exist in the schema.\n"
        "- Keep value_columns limited to numeric/quantitative data where possible."
    )

    api_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role in ("user", "assistant"):
            api_messages.append({"role": role, "content": content})
    if not api_messages:
        return {"message": "No messages provided.", "plan_update": None}

    try:
        from services.llm import LLMService
        raw = LLMService().invoke_messages(api_messages, system=system_msg, max_tokens=1000, temperature=0.2)
    except Exception as e:
        return {"message": f"AI request failed: {e}", "plan_update": None}
    if not raw:
        return {"message": "I wasn't able to generate a response. Please try again.", "plan_update": None}

    plan_update = None
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if json_match:
        plan_update = _extract_json_object(json_match.group(1))
        if plan_update:
            col_set = set(columns)
            plan_update["id_columns"] = [c for c in (plan_update.get("id_columns") or []) if c in col_set]
            pc = plan_update.get("period_column")
            if pc and pc not in col_set:
                plan_update["period_column"] = None
            plan_update["value_columns"] = [c for c in (plan_update.get("value_columns") or []) if c in col_set]
        clean_msg = raw[:json_match.start()].strip()
        if not clean_msg:
            clean_msg = raw[json_match.end():].strip()
        if not clean_msg:
            clean_msg = "Plan updated."
    else:
        clean_msg = raw

    return {"message": clean_msg, "plan_update": plan_update}


