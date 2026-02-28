"""Flask application factory — standalone pipeline app."""
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import os
import re as _re
import secrets
from datetime import timedelta

import numpy as np
from flask import Flask, g, request, jsonify
from flask.json.provider import DefaultJSONProvider
from flask_executor import Executor

from logging_config import configure_logging
from database import get_session_factory, init_db
from routes import register_blueprints

_root = Path(__file__).resolve().parent
configure_logging()


class NumpyJSONProvider(DefaultJSONProvider):
    """Handle NumPy types and NaN/Infinity in JSON responses."""

    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            f = float(o)
            return None if (f != f) else f
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)

    def dumps(self, obj, **kwargs):
        raw = super().dumps(obj, **kwargs)
        return _re.sub(r'\bNaN\b|-?Infinity\b', 'null', raw)


def create_app():
    app = Flask(__name__, root_path=str(_root))

    app.json_provider_class = NumpyJSONProvider
    app.json = NumpyJSONProvider(app)

    init_db()

    secret = os.environ.get("SECRET_KEY")
    if not secret and os.environ.get("FLASK_ENV") == "production":
        raise RuntimeError("SECRET_KEY must be set in production.")
    if not secret:
        secret = secrets.token_hex(32)
    app.secret_key = secret
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)
    app.config.setdefault("EXECUTOR_TYPE", "thread")
    app.config.setdefault("EXECUTOR_MAX_WORKERS", 4)

    register_blueprints(app)
    Executor(app)

    @app.before_request
    def _request_db_session():
        g.db = get_session_factory()()

    @app.teardown_request
    def _teardown_db_session(exc=None):
        if getattr(g, "db", None) is not None:
            g.db.close()
            g.db = None

    import logging
    logger = logging.getLogger(__name__)

    @app.errorhandler(Exception)
    def handle_global_exception(e):
        from werkzeug.exceptions import HTTPException
        if request.path.startswith("/api/"):
            logger.exception("Unhandled exception in API route %s", request.path)
            status_code = e.code if isinstance(e, HTTPException) else 500
            error_msg = e.description if isinstance(e, HTTPException) else str(e)
            return jsonify({"error": error_msg}), status_code
        if isinstance(e, HTTPException):
            return e
        raise e

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # Redirect root to pipeline
    @app.route("/")
    def index():
        from flask import redirect, url_for
        return redirect(url_for("pipeline.pipeline_view"))

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)
