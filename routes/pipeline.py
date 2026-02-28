"""Dedicated Data Import Pipeline page and mock-run endpoint."""
import threading
import time
import uuid
from datetime import datetime

from flask import Blueprint, jsonify, render_template, request

pipeline_bp = Blueprint("pipeline", __name__)

# Shared pipeline run registry — imported lazily to avoid circular imports.
# The real pipeline uses _PIPELINE_RUNS from routes.imports; the mock endpoint
# writes to the same dict so the frontend polling code is identical for both modes.
def _get_runs() -> dict:
    from routes.imports import _PIPELINE_RUNS
    return _PIPELINE_RUNS


def _set_stage(run: dict, name: str, status: str, row_count=None, elapsed=None) -> None:
    for s in run["stages"]:
        if s["stage"] == name:
            s["status"] = status
            if row_count is not None:
                s["row_count"] = row_count
            if elapsed is not None:
                s["elapsed_seconds"] = round(elapsed, 2)
            break


# ---------------------------------------------------------------------------
# Page route
# ---------------------------------------------------------------------------

@pipeline_bp.route('/pipeline')
def pipeline_view():
    return render_template('pipeline.html')


