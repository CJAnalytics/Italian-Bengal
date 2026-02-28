"""Authentication, health, metrics, and system routes."""
import json
import hashlib
import datetime
import logging
import os
from urllib.parse import urlparse, urljoin

from flask import Blueprint, render_template, jsonify, request, Response, session, redirect, url_for, g

from database import init_db, get_session, log_audit, ApiKey
from auth import check_user, get_role

logger = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


def _is_safe_redirect_url(target):
    """Return True if target is same-origin or a relative path (prevents open redirect)."""
    if not target or not target.strip():
        return False
    target = target.strip()
    if target.startswith("/") and not target.startswith("//"):
        return True
    try:
        target_parsed = urlparse(urljoin(request.host_url, target))
        if target_parsed.netloc and target_parsed.netloc != request.host:
            return False
        return target_parsed.scheme in ("", "http", "https")
    except Exception:
        return False


def _login_required():
    """Redirect to login if not authenticated. Skip for login/logout/health. API key or session for /api/."""
    if request.endpoint and request.endpoint in ("auth.login", "auth.logout", "auth.health", "auth.metrics", "auth.openapi_json", "static"):
        return None
    if session.get("user"):
        return None
    if request.path.startswith("/api/") and g.get("api_user"):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "Unauthorized", "login_required": True}), 401
    return redirect(url_for("auth.login", next=request.url))


@auth_bp.before_app_request
def api_key_auth():
    """For /api/* requests, validate X-API-Key and set g.api_user if valid."""
    if not request.path.startswith("/api/"):
        return None
    key = request.headers.get("X-API-Key") or request.args.get("api_key")
    if not key:
        return None
    key_hash = hashlib.sha256(key.encode()).hexdigest()
    try:
        db = g.db
        row = db.query(ApiKey).filter(ApiKey.key_hash == key_hash, ApiKey.is_active == True).first()
        if row:
            g.api_user = row.name
            g.api_key_row = row
            row.last_used_at = datetime.datetime.utcnow()
            row.request_count = (row.request_count or 0) + 1
            try:
                g.api_scopes = json.loads(row.scopes) if row.scopes else []
            except Exception:
                g.api_scopes = []
            db.commit()
    except Exception:
        pass
    return None


@auth_bp.before_app_request
def require_login():
    if not session.get("user"):
        auto = os.environ.get("DEV_AUTO_LOGIN", "").strip().lower()
        if auto and os.environ.get("FLASK_ENV") != "production":
            session["user"] = auto
            session["role"] = get_role(auto)
            session.permanent = True
    if session.get("user") and not session.get("role"):
        session["role"] = get_role(session["user"])
    r = _login_required()
    if r is not None:
        return r


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if session.get("user"):
        return redirect(url_for("pipeline.pipeline_view"))
    if request.method == 'POST':
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if check_user(username, password):
            session["user"] = username.lower()
            session["role"] = get_role(username)
            session.permanent = True
            try:
                db = g.db
                log_audit(db, "login", username=username.lower(), detail="success", ip=request.remote_addr)
            except Exception:
                pass
            next_param = request.args.get("next") or request.form.get("next") or ""
            if next_param and _is_safe_redirect_url(next_param):
                return redirect(urljoin(request.host_url, next_param))
            return redirect(url_for("pipeline.pipeline_view"))
        return render_template("login.html", error="Invalid username or password.")
    return render_template("login.html", error=None)


@auth_bp.route('/logout')
def logout():
    session.pop("user", None)
    return redirect(url_for("auth.login"))


@auth_bp.route('/health')
@auth_bp.route('/healthz')
def health():
    """Health check for load balancers and monitoring (no auth)."""
    try:
        init_db()
        from database import check_connection
        check_connection()
        return jsonify({"status": "ok", "database": "connected"})
    except Exception as e:
        return jsonify({"status": "error", "database": str(e)}), 503


@auth_bp.route('/metrics')
def metrics():
    """Prometheus-format metrics (no auth). Scrape with Prometheus or use for readiness."""
    import os
    lines = [
        "# HELP prudence_app_info Application info",
        "# TYPE prudence_app_info gauge",
        "prudence_app_info{version=\"6.0\"} 1",
    ]
    try:
        init_db()
        lines.append("# HELP prudence_db_connected Database connection status")
        lines.append("# TYPE prudence_db_connected gauge")
        lines.append("prudence_db_connected 1")
    except Exception:
        lines.append("prudence_db_connected 0")
    return Response("\n".join(lines) + "\n", mimetype="text/plain; charset=utf-8")


def get_feature_flags():
    """Feature flags from env (FEATURE_*). E.g. FEATURE_ALERT_FEEDBACK=1."""
    import os
    flags = {}
    for k, v in os.environ.items():
        if k.startswith("FEATURE_") and v and str(v).strip().lower() in ("1", "true", "yes"):
            flags[k[8:].lower()] = True
    return flags


@auth_bp.route('/api/openapi.json')
def openapi_json():
    """OpenAPI 3.0 stub for PrudenceAI API (no auth for doc discovery)."""
    return jsonify({
        "openapi": "3.0.0",
        "info": {"title": "PrudenceAI V6 API", "version": "6.0"},
        "paths": {
            "/api/kpi-summary": {"get": {"summary": "KPI summary for selected period"}},
            "/api/alerts": {"get": {"summary": "List alerts"}},
            "/api/data/generate": {"post": {"summary": "Run data generator"}},
            "/api/import/preview": {"post": {"summary": "Preview tabular file import (no persistence)"}},
            "/api/import/suggest-plan": {"post": {"summary": "Suggest import plan from preview schema"}},
            "/api/import/analyze": {"post": {"summary": "AI analysis of preview table (column descriptions, quality notes)"}},
            "/api/import/chat": {"post": {"summary": "Conversational AI copilot for import plan refinement"}},
            "/api/import/confirm": {"post": {"summary": "Confirm preview and persist import jobs/rows"}},
            "/api/import/jobs": {"get": {"summary": "List import jobs"}},
        },
    })


def current_username():
    """Current user from Flask session or API key."""
    return session.get("user") or g.get("api_user")
