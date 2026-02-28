"""
Centralized route decorators: error handling and role authorization.
"""
import functools
import logging

from flask import jsonify, render_template, request, session

logger = logging.getLogger(__name__)


def handle_errors(fallback_status=500, fallback_body=None):
    """Wrap a route in a try/except that returns a JSON error on failure.

    Usage::

        @routes_bp.route('/api/foo')
        @handle_errors()
        def api_foo():
            ...

    ``fallback_body`` lets callers override the error shape for routes that
    must return a non-standard payload on failure (e.g. ``{"items": []}``).
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                logger.exception("%s raised an unhandled exception", fn.__name__)
                if fallback_body is not None:
                    body = dict(fallback_body)
                    body["error"] = str(exc)
                    return jsonify(body), fallback_status
                return jsonify({"error": str(exc)}), fallback_status
        return wrapper
    return decorator


_ROLE_INCLUDES = {
    "admin": {"admin"},
    "analyst": {"analyst", "underwriter", "manager", "director", "vp", "executive", "admin"},
    "viewer": {"viewer", "analyst", "underwriter", "manager", "director", "vp", "executive", "admin"},
}


def require_roles(*allowed_roles):
    """Decorator that gates a route behind one or more RBAC roles.

    Hierarchy-aware: if "analyst" is allowed, all operational roles
    (underwriter, manager, director, vp, executive, admin) also pass.

    Usage::

        @routes_bp.route('/api/admin-thing', methods=['POST'])
        @require_roles("admin", "analyst")
        def admin_thing():
            ...
    """
    effective = set()
    for r in allowed_roles:
        effective |= _ROLE_INCLUDES.get(r, {r})

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            role = session.get("role") or "viewer"
            if role not in effective:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Forbidden", "required_role": list(allowed_roles)}), 403
                return render_template("login.html", error="Insufficient permissions."), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator
