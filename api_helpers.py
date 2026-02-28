"""
Shared API helpers: validation, error responses, and common parsers.
"""
from flask import jsonify
import datetime


def api_error(message: str, status: int = 400, code: str = None):
    """Return a consistent JSON error response."""
    body = {"error": message}
    if code:
        body["code"] = code
    return jsonify(body), status


def api_validation_error(fields: dict):
    """Return 400 with field-level validation errors. fields: { field_name: error_message }."""
    return jsonify({"error": "Validation failed", "fields": fields}), 400


def parse_date(value, param_name: str = "date"):
    """Return (date, error_response). error_response is None if valid."""
    if value is None or value == "":
        return None, None
    try:
        if isinstance(value, datetime.date):
            return value, None
        return datetime.date.fromisoformat(str(value).strip()), None
    except (ValueError, TypeError):
        return None, api_error(f"Invalid {param_name}; use YYYY-MM-DD", 400, "INVALID_DATE")


def parse_int(value, param_name: str, min_val=None, max_val=None):
    """Return (int, error_response). error_response is None if valid."""
    if value is None or value == "":
        return None, None
    try:
        n = int(value)
        if min_val is not None and n < min_val:
            return None, api_error(f"{param_name} must be >= {min_val}", 400)
        if max_val is not None and n > max_val:
            return None, api_error(f"{param_name} must be <= {max_val}", 400)
        return n, None
    except (ValueError, TypeError):
        return None, api_error(f"Invalid {param_name}; integer required", 400)


def parse_float(value, param_name: str):
    """Return (float, error_response). error_response is None if valid."""
    if value is None or value == "":
        return None, None
    try:
        return float(value), None
    except (ValueError, TypeError):
        return None, api_error(f"Invalid {param_name}; number required", 400)


def require_json_keys(data: dict, keys: list, allow_extra=True):
    """
    Validate that data has required keys. Return (None, error_response) if invalid.
    If valid, return (data, None). Keys can be "key" or ("key", type) for type check.
    """
    if not isinstance(data, dict):
        return None, api_error("JSON object required", 400)
    missing = []
    for k in keys:
        if isinstance(k, tuple):
            key, typ = k[0], k[1]
        else:
            key, typ = k, None
        if key not in data:
            missing.append(key)
        elif typ is not None and data[key] is not None and not isinstance(data[key], typ):
            return None, api_error(f"'{key}' must be {typ.__name__}", 400)
    if missing:
        return None, api_error("Missing required fields: " + ", ".join(missing), 400)
    return data, None
