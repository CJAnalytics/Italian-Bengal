"""
KPI Gap Engine

Given a list of approved standard column roles (from the column mapper),
determines which KPIs from the knowledge base are:
  - CALCULABLE   — all required roles are present
  - PARTIAL      — some required roles are present (can be partially calculated)
  - UNAVAILABLE  — none of the required roles are present

Also generates human-readable recommendations for each unavailable or partial KPI,
explaining which dataset type would unlock it.

Usage:
    from src.intelligence.kpi_gap_engine import build_coverage_report
    report = build_coverage_report(run_id="...", table_name="...", available_roles=[...])
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from src.knowledge.insurance_kb import query_kpi_coverage
from src.models.schemas import (
    KPICoverageItem,
    KPICoverageReport,
    KPICoverageStatus,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Recommendation templates
# ---------------------------------------------------------------------------

_DATASET_TYPE_LABELS: Dict[str, str] = {
    "ratebook": "a Ratebook",
    "premium_listing": "a Premium / Policy Listing",
    "loss_run": "a Loss Run (Claims data)",
    "quote_listing": "a Quote Listing",
    "loss_triangle": "a Loss Development Triangle",
    "reinsurance_summary": "a Reinsurance Summary",
    "bordereaux": "a Bordereaux",
    "exposure_listing": "an Exposure / TIV Listing",
}


def _build_recommendation(kpi_item: Dict) -> Optional[str]:
    """Generate a human-readable recommendation for a non-calculable KPI."""
    status = kpi_item.get("status", "unavailable")
    missing = kpi_item.get("missing_roles", [])
    req_types = kpi_item.get("required_dataset_types", [])
    kpi_name = kpi_item.get("kpi_name", "this KPI")

    if status == "calculable":
        return None

    if not missing and not req_types:
        return None

    type_labels = [_DATASET_TYPE_LABELS.get(t, t) for t in req_types]

    if status == "partial":
        missing_str = ", ".join(f'"{r}"' for r in missing[:3])
        if type_labels:
            type_str = " or ".join(type_labels)
            return (
                f"{kpi_name} can be partially calculated. To complete it, import "
                f"{type_str} that contains the following fields: {missing_str}."
            )
        return (
            f"{kpi_name} can be partially calculated. Missing required fields: {missing_str}."
        )

    # unavailable
    if type_labels:
        type_str = " or ".join(type_labels)
        return (
            f"To calculate {kpi_name}, import {type_str}. "
            f"Required fields: {', '.join(f'{r}' for r in kpi_item.get('required_roles', [])[:4])}."
        )
    return (
        f"{kpi_name} requires the following data fields not yet imported: "
        + ", ".join(kpi_item.get("required_roles", [])[:4]) + "."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_coverage_report(
    run_id: str,
    table_name: str,
    available_roles: List[str],
) -> KPICoverageReport:
    """
    Build a KPI coverage report for a set of available standard column roles.

    Parameters
    ----------
    run_id:
        The pipeline run ID.
    table_name:
        The primary table name being assessed.
    available_roles:
        List of approved standard roles from the column mapper.

    Returns
    -------
    KPICoverageReport with all KPIs annotated as calculable/partial/unavailable.
    """
    # Query the KB for all KPI coverage given the available roles
    raw_items = query_kpi_coverage(available_roles)

    kpi_items: List[KPICoverageItem] = []
    for item in raw_items:
        recommendation = _build_recommendation(item)

        status_map = {
            "calculable": KPICoverageStatus.CALCULABLE,
            "partial": KPICoverageStatus.PARTIAL,
            "unavailable": KPICoverageStatus.UNAVAILABLE,
        }

        kpi_items.append(KPICoverageItem(
            kpi_code=item.get("kpi_code", ""),
            kpi_name=item.get("kpi_name", ""),
            description=item.get("description", ""),
            formula=item.get("formula", ""),
            category=item.get("category", ""),
            format=item.get("format", "number"),
            status=status_map.get(item.get("status", "unavailable"), KPICoverageStatus.UNAVAILABLE),
            required_roles=item.get("required_roles", []),
            optional_roles=item.get("optional_roles", []),
            matched_roles=item.get("matched_roles", []),
            missing_roles=item.get("missing_roles", []),
            required_dataset_types=item.get("required_dataset_types", []),
            recommendation=recommendation,
            dashboard_enabled=item.get("status") == "calculable",
        ))

    report = KPICoverageReport(
        run_id=run_id,
        table_name=table_name,
        available_roles=available_roles,
        kpi_items=kpi_items,
    )

    logger.info(
        "KPI coverage report for run_id=%s: calculable=%d, partial=%d, unavailable=%d",
        run_id,
        report.calculable_count,
        report.partial_count,
        report.unavailable_count,
    )

    return report


def merge_coverage_reports(reports: List[KPICoverageReport]) -> KPICoverageReport:
    """
    Merge coverage reports from multiple tables into one combined report.

    A KPI is calculable if *any* table provides all required roles.
    The run_id and table_name are taken from the first report.
    """
    if not reports:
        return KPICoverageReport(
            run_id="",
            table_name="combined",
            available_roles=[],
            kpi_items=[],
        )

    if len(reports) == 1:
        return reports[0]

    # Combine all available roles across tables
    combined_roles = list({role for r in reports for role in r.available_roles})

    first = reports[0]
    combined_report = build_coverage_report(
        run_id=first.run_id,
        table_name="combined",
        available_roles=combined_roles,
    )
    return combined_report


def get_enabled_kpi_codes(report: KPICoverageReport) -> List[str]:
    """Return KPI codes that are calculable (suitable for enabling on dashboard)."""
    return [k.kpi_code for k in report.kpi_items if k.status == KPICoverageStatus.CALCULABLE]


def get_coverage_summary(report: KPICoverageReport) -> Dict:
    """Return a JSON-serializable summary dict for API responses."""
    return {
        "run_id": report.run_id,
        "table_name": report.table_name,
        "available_roles": report.available_roles,
        "calculable_count": report.calculable_count,
        "partial_count": report.partial_count,
        "unavailable_count": report.unavailable_count,
        "total_kpis": len(report.kpi_items),
        "coverage_pct": round(
            report.calculable_count / max(len(report.kpi_items), 1) * 100, 1
        ),
        "kpi_items": [
            {
                "kpi_code": k.kpi_code,
                "kpi_name": k.kpi_name,
                "category": k.category,
                "format": k.format,
                "status": k.status.value,
                "matched_roles": k.matched_roles,
                "missing_roles": k.missing_roles,
                "required_dataset_types": k.required_dataset_types,
                "recommendation": k.recommendation,
                "dashboard_enabled": k.dashboard_enabled,
            }
            for k in report.kpi_items
        ],
    }
