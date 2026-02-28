"""
Common request-parsing helpers shared across route modules.
"""
import datetime
from flask import request


def parse_pagination(default_per_page=25, max_per_page=100):
    """Return ``(page, per_page)`` from query string, with safe defaults."""
    try:
        page = max(1, int(request.args.get("page", 1)))
    except (TypeError, ValueError):
        page = 1
    try:
        per_page = max(1, min(max_per_page, int(request.args.get("per_page", default_per_page))))
    except (TypeError, ValueError):
        per_page = default_per_page
    return page, per_page


def parse_date_range(start_param="period_start", end_param="period_end"):
    """Return ``(start_date_str_or_None, end_date_str_or_None)`` from query string."""
    return request.args.get(start_param), request.args.get(end_param)


def parse_limit(default=100, maximum=500):
    """Return a clamped integer ``limit`` from the query string."""
    try:
        return min(maximum, max(1, int(request.args.get("limit", default))))
    except (TypeError, ValueError):
        return default
