"""
Routes package — standalone pipeline app.
Only the import upload flow, pipeline stage APIs, and auth are registered.
"""

from routes.auth import auth_bp
from routes.imports import imports_bp
from routes.pipeline import pipeline_bp

_blueprints = [
    auth_bp,
    imports_bp,
    pipeline_bp,
]


def register_blueprints(app):
    """Register all route blueprints on the Flask app."""
    for bp in _blueprints:
        app.register_blueprint(bp)


__all__ = ["register_blueprints"]
