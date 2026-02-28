"""
Simple login for test accounts. Passwords are hashed with werkzeug.
In production (FLASK_ENV=production), load credentials from env PRUDENCE_AUTH_JSON
(json object of username -> password hash). For dev, fallback to in-code test users.
RBAC: roles from PRUDENCE_ROLES_JSON {"username": "role"} or defaults.
Hierarchy: executive > vp > director > manager > analyst|underwriter
"""
import os
import json as _json
import logging
from werkzeug.security import check_password_hash, generate_password_hash

logger = logging.getLogger(__name__)

ROLE_HIERARCHY = ['executive', 'vp', 'director', 'manager', 'analyst', 'underwriter']
LEADERSHIP_ROLES = {'executive', 'vp', 'director'}
ALL_ROLES = {'executive', 'vp', 'director', 'manager', 'analyst', 'underwriter', 'admin', 'viewer'}

_CHRIS_HASH = "scrypt:32768:8:1$c7yv7wvYBjDu24sl$a6152731436eb1002235c45d1b81df0750f8254dc9f282586358bcff5975cad0c56829c0e27c84ed4ddc27b66e93a95a2c51d9ef0203e1e234046483734b9371"

_DEV_ROLES = {
    "admin": "admin",
    "viewer": "viewer",
    "demo": "analyst",
    "josh_allen": "executive",
    "trey_anastasio": "vp",
    "thom_yorke": "director",
    "gregg_allman": "manager",
    "harrison": "analyst",
    "andrew": "underwriter",
}

_DEV_USERS = {
    "demo": "scrypt:32768:8:1$a50tTFx902LgS9hc$73ea0ab8f1cd56a46b6ac7165958785732af830793f99590aaefbe40b8054f30e719e79bc512bf890559a36cf0e79d48c823e20354e3bd2c1a48484c78af25b7",
    "admin": "scrypt:32768:8:1$wup0ljA7qiyxtnEv$13454abca49f39eb480f09755b93069be3a07f03dbaa329a83a0f18d86f7a505165f65fbe45e4ca87d42c43d3f155300f20206895d1710799c8e9fa4957c77d7",
    "viewer": "scrypt:32768:8:1$1KVLnkJ9RxGSdW7P$74bb0140e2baf305c2de667b9c7df3569979bc90fbb14154952e5ca3132d8292d7c0acb67d9ee5b01c6df8d9faf048fd5b61133e5000bb148ae5701d78351723",
    "josh_allen": _CHRIS_HASH,
    "trey_anastasio": _CHRIS_HASH,
    "thom_yorke": _CHRIS_HASH,
    "gregg_allman": _CHRIS_HASH,
    "harrison": _CHRIS_HASH,
    "andrew": _CHRIS_HASH,
}


def _get_users():
    """User store: from PRUDENCE_AUTH_JSON in production, else dev users."""
    if os.environ.get("FLASK_ENV") == "production":
        raw = os.environ.get("PRUDENCE_AUTH_JSON")
        if raw:
            try:
                return _json.loads(raw)
            except (_json.JSONDecodeError, TypeError):
                pass
        return {}
    return _DEV_USERS


def _get_roles():
    """Role store: from PRUDENCE_ROLES_JSON in production, else dev defaults."""
    if os.environ.get("FLASK_ENV") == "production":
        raw = os.environ.get("PRUDENCE_ROLES_JSON")
        if raw:
            try:
                return _json.loads(raw)
            except (_json.JSONDecodeError, TypeError):
                pass
        return {}
    return _DEV_ROLES


def get_role(username: str) -> str:
    """Return role for username. Checks User table first, falls back to dict."""
    if not username:
        return "viewer"
    uname = username.strip().lower()
    try:
        from database import get_session, User
        from flask import has_request_context
        if has_request_context():
            db = get_session()
            user_row = db.query(User).filter(User.username == uname, User.is_active == True).first()
            if user_row and user_row.role:
                return user_row.role
    except Exception:
        pass
    roles = _get_roles()
    r = roles.get(uname)
    if r in ALL_ROLES:
        return r
    return "analyst"


def check_user(username: str, password: str) -> bool:
    """Return True if username exists and password matches. Checks User table first."""
    if not username or not password:
        return False
    uname = username.strip().lower()
    try:
        from database import get_session, User
        from flask import has_request_context
        if has_request_context():
            db = get_session()
            user_row = db.query(User).filter(User.username == uname, User.is_active == True).first()
            if user_row:
                return check_password_hash(user_row.password_hash, password)
    except Exception:
        pass
    users = _get_users()
    stored = users.get(uname)
    if not stored:
        return False
    return check_password_hash(stored, password)


def get_assignable_usernames():
    """Return sorted list of usernames, preferring User table."""
    try:
        from database import get_session, User
        from flask import has_request_context
        if has_request_context():
            db = get_session()
            rows = db.query(User.username).filter(User.is_active == True).all()
            if rows:
                return sorted([r[0] for r in rows])
    except Exception:
        pass
    users = _get_users()
    return sorted(users.keys()) if users else []


def get_user_hierarchy(username: str) -> list:
    """Return chain of managers up to executive: [self, manager, director, vp, exec]."""
    chain = []
    try:
        from database import get_session, User
        db = get_session()
        current = db.query(User).filter(User.username == username.strip().lower()).first()
        visited = set()
        while current and current.username not in visited:
            chain.append({"username": current.username, "display_name": current.display_name, "role": current.role})
            visited.add(current.username)
            if current.reports_to:
                current = db.query(User).filter(User.id == current.reports_to).first()
            else:
                break
    except Exception:
        pass
    return chain


def get_direct_reports(username: str) -> list:
    """Return list of direct reports for a user."""
    try:
        from database import get_session, User
        db = get_session()
        mgr = db.query(User).filter(User.username == (username or "").strip().lower()).first()
        if not mgr:
            return []
        reports = db.query(User).filter(User.reports_to == mgr.id, User.is_active == True).all()
        return [{"username": r.username, "display_name": r.display_name or r.username, "role": r.role} for r in reports]
    except Exception:
        return []


def get_binding_limit(username: str) -> float:
    """Return the underwriter's binding authority limit."""
    try:
        from database import get_session, User
        db = get_session()
        user = db.query(User).filter(User.username == username.strip().lower()).first()
        if user and user.binding_limit is not None:
            return user.binding_limit
    except Exception:
        pass
    return 0.0


def is_leadership_role(role: str) -> bool:
    """Return True if role is executive, vp, or director."""
    return role in LEADERSHIP_ROLES


def role_level(role: str) -> int:
    """Numeric level for role comparison (lower = more senior). Returns 99 for unknown."""
    try:
        return ROLE_HIERARCHY.index(role)
    except ValueError:
        if role == 'admin':
            return 0
        return 99
