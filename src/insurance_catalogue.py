"""
Insurance Data Catalogue — hardcoded reference for P&C insurance table types.

Provides:
- Table type definitions with expected column patterns
- Distribution profiles for numeric columns
- Functions to match a DataFrame against the catalogue
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Distribution profiles
# ---------------------------------------------------------------------------

@dataclass
class DistributionProfile:
    """Statistical fingerprint for a class of numeric column."""

    name: str
    description: str
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    typical_mean_low: Optional[float] = None
    typical_mean_high: Optional[float] = None
    typical_std_low: Optional[float] = None
    typical_std_high: Optional[float] = None
    is_integer: bool = False
    is_non_negative: bool = True
    is_ratio: bool = False


DISTRIBUTION_PROFILES: Dict[str, DistributionProfile] = {
    "factor_like": DistributionProfile(
        name="factor_like",
        description="Multiplicative rating factor, typically clustered around 1.0",
        min_val=0.2, max_val=5.0,
        typical_mean_low=0.7, typical_mean_high=1.5,
        typical_std_low=0.05, typical_std_high=0.6,
    ),
    "premium_like": DistributionProfile(
        name="premium_like",
        description="Dollar premium amounts, log-normally distributed",
        min_val=0.0, max_val=None,
        typical_mean_low=100.0, typical_mean_high=100_000.0,
        typical_std_low=50.0, typical_std_high=None,
    ),
    "loss_ratio_like": DistributionProfile(
        name="loss_ratio_like",
        description="Loss ratio (losses / premiums), typically 0.4–0.8",
        min_val=0.0, max_val=3.0,
        typical_mean_low=0.3, typical_mean_high=0.9,
        typical_std_low=0.05, typical_std_high=0.4,
        is_ratio=True,
    ),
    "count_like": DistributionProfile(
        name="count_like",
        description="Integer counts (claims, policies, exposures)",
        min_val=0.0, max_val=None,
        typical_mean_low=0.0, typical_mean_high=None,
        is_integer=True,
    ),
    "rate_like": DistributionProfile(
        name="rate_like",
        description="Small positive decimal rates (e.g., pure premium rate per exposure)",
        min_val=0.0, max_val=1.0,
        typical_mean_low=0.001, typical_mean_high=0.5,
        typical_std_low=0.001, typical_std_high=0.3,
    ),
    "base_rate_differential": DistributionProfile(
        name="base_rate_differential",
        description="Base rate relativities, clustered around 1.0 with territory outliers",
        min_val=0.1, max_val=10.0,
        typical_mean_low=0.8, typical_mean_high=2.0,
        typical_std_low=0.1, typical_std_high=1.0,
    ),
    "percentage_like": DistributionProfile(
        name="percentage_like",
        description="Percentage values, 0–1 or 0–100 range",
        min_val=0.0, max_val=100.0,
        typical_mean_low=0.0, typical_mean_high=100.0,
        is_ratio=True,
    ),
    "dollar_amount": DistributionProfile(
        name="dollar_amount",
        description="General dollar amounts (loss, expense, reserve)",
        min_val=None, max_val=None,
        typical_mean_low=0.0, typical_mean_high=None,
    ),
    "year_like": DistributionProfile(
        name="year_like",
        description="Calendar or accident year integers",
        min_val=1990, max_val=2030,
        is_integer=True,
    ),
    "age_period_like": DistributionProfile(
        name="age_period_like",
        description="Development period or age (months/quarters/years)",
        min_val=0, max_val=600,
        is_integer=True,
    ),
}


# ---------------------------------------------------------------------------
# Table type definitions
# ---------------------------------------------------------------------------

@dataclass
class ColumnPattern:
    """A regex pattern matching expected column names."""
    pattern: str
    role: str  # "dimension" or "measure"
    distribution: Optional[str] = None
    required: bool = False

    def matches(self, col_name: str) -> bool:
        return bool(re.search(self.pattern, col_name, re.IGNORECASE))


@dataclass
class InsuranceTableType:
    """Definition of a known P&C insurance table type."""

    type_id: str
    label: str
    description: str
    column_patterns: List[ColumnPattern] = field(default_factory=list)
    typical_dimensions: List[str] = field(default_factory=list)
    typical_measures: List[str] = field(default_factory=list)
    min_rows: int = 2
    max_cols: Optional[int] = None
    structural_hints: List[str] = field(default_factory=list)


INSURANCE_TABLE_TYPES: Dict[str, InsuranceTableType] = {

    "rating_factor": InsuranceTableType(
        type_id="rating_factor",
        label="Rating Factor Table",
        description="Multiplicative factors applied to base rates by dimension (territory, class, tier, etc.)",
        column_patterns=[
            ColumnPattern(r"territory|region|state|zip|zone", "dimension", required=True),
            ColumnPattern(r"class|tier|group|segment|category", "dimension"),
            ColumnPattern(r"deductible|ded|deduct", "dimension"),
            ColumnPattern(r"factor|relativity|multiplier|modifier", "measure", "factor_like", required=True),
            ColumnPattern(r"eff.*date|effective", "dimension"),
        ],
        typical_dimensions=["territory", "class", "tier", "deductible"],
        typical_measures=["factor", "relativity"],
        structural_hints=["Narrow table with few columns", "One numeric measure column"],
    ),

    "base_rate": InsuranceTableType(
        type_id="base_rate",
        label="Base Rate Table",
        description="Base premium rates by coverage, line, or territory before factor adjustments",
        column_patterns=[
            ColumnPattern(r"territory|state|region|zone", "dimension", required=True),
            ColumnPattern(r"coverage|line|product|lob", "dimension"),
            ColumnPattern(r"base.*rate|rate|premium.*rate", "measure", "rate_like", required=True),
            ColumnPattern(r"effective|eff.*date", "dimension"),
        ],
        typical_dimensions=["territory", "coverage"],
        typical_measures=["base_rate"],
    ),

    "loss_triangle": InsuranceTableType(
        type_id="loss_triangle",
        label="Loss/Claims Triangle",
        description="Development triangle with accident/policy period rows and development age columns",
        column_patterns=[
            ColumnPattern(r"accident.*year|policy.*year|origin.*year|ay|py", "dimension", required=True),
            ColumnPattern(r"dev.*period|development|age|maturity|lag", "dimension"),
            ColumnPattern(r"incurred|paid|reported|loss|claim|reserve|ibnr", "measure", "dollar_amount", required=True),
            ColumnPattern(r"cum|cumulative|incremental", "measure", "dollar_amount"),
        ],
        typical_dimensions=["accident_year", "development_period"],
        typical_measures=["incurred_loss", "paid_loss", "claim_count"],
        structural_hints=["Often a cross-tab/matrix with years as rows and periods as columns"],
    ),

    "premium_summary": InsuranceTableType(
        type_id="premium_summary",
        label="Premium Summary",
        description="Aggregated premium data by period, line, or coverage grouping",
        column_patterns=[
            ColumnPattern(r"year|period|quarter|month|date", "dimension", required=True),
            ColumnPattern(r"line|lob|coverage|product|segment", "dimension"),
            ColumnPattern(r"written.*prem|earned.*prem|premium|gwp|nwp|nep|gep", "measure", "premium_like", required=True),
            ColumnPattern(r"polic(y|ies)|count|exposure", "measure", "count_like"),
        ],
        typical_dimensions=["year", "line_of_business"],
        typical_measures=["written_premium", "earned_premium", "policy_count"],
    ),

    "exposure_data": InsuranceTableType(
        type_id="exposure_data",
        label="Exposure Data",
        description="Exposure counts or earned exposures by rating dimension",
        column_patterns=[
            ColumnPattern(r"territory|state|region", "dimension"),
            ColumnPattern(r"class|segment|group", "dimension"),
            ColumnPattern(r"year|period|date", "dimension", required=True),
            ColumnPattern(r"exposure|earned.*exp|written.*exp|car.*year|house.*year", "measure", "count_like", required=True),
            ColumnPattern(r"polic(y|ies)|count", "measure", "count_like"),
        ],
        typical_dimensions=["year", "territory", "class"],
        typical_measures=["exposure", "policy_count"],
    ),

    "loss_ratio": InsuranceTableType(
        type_id="loss_ratio",
        label="Loss Ratio Exhibit",
        description="Loss ratio analysis by period or segment",
        column_patterns=[
            ColumnPattern(r"year|period|date|quarter", "dimension", required=True),
            ColumnPattern(r"line|lob|coverage|segment", "dimension"),
            ColumnPattern(r"loss.*ratio|lr|combined.*ratio|cr", "measure", "loss_ratio_like", required=True),
            ColumnPattern(r"premium|earned|written", "measure", "premium_like"),
            ColumnPattern(r"loss|incurred|paid|claim", "measure", "dollar_amount"),
            ColumnPattern(r"expense.*ratio|expense", "measure", "percentage_like"),
        ],
        typical_dimensions=["year", "line_of_business"],
        typical_measures=["loss_ratio", "premium", "incurred_loss"],
    ),

    "experience_rating": InsuranceTableType(
        type_id="experience_rating",
        label="Experience Rating Table",
        description="Experience modification factors by account, risk, or class",
        column_patterns=[
            ColumnPattern(r"account|insured|risk|employer", "dimension"),
            ColumnPattern(r"class.*code|class|ncci|sic|naics", "dimension", required=True),
            ColumnPattern(r"mod|e-?mod|experience.*mod|modification", "measure", "factor_like", required=True),
            ColumnPattern(r"payroll|premium|exposure", "measure", "premium_like"),
            ColumnPattern(r"loss|claim|incurred", "measure", "dollar_amount"),
            ColumnPattern(r"expected|actual|credib", "measure"),
        ],
        typical_dimensions=["class_code", "account"],
        typical_measures=["experience_mod", "payroll", "losses"],
    ),

    "classification_code": InsuranceTableType(
        type_id="classification_code",
        label="Classification / Code Table",
        description="Reference table mapping codes to descriptions or groupings",
        column_patterns=[
            ColumnPattern(r"code|class.*code|sic|naics|ncci|iso", "dimension", required=True),
            ColumnPattern(r"description|desc|name|label|title", "dimension", required=True),
            ColumnPattern(r"group|category|hazard|industry", "dimension"),
            ColumnPattern(r"rate|factor|base", "measure", "rate_like"),
        ],
        typical_dimensions=["code", "description"],
        typical_measures=["rate"],
        structural_hints=["Mostly text columns with a code-description pairing"],
    ),
}


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------


def match_table(
    df: pd.DataFrame,
    table_name: str = "",
) -> Optional[Tuple[str, float, List[str], Dict[str, str]]]:
    """
    Match a DataFrame against all known insurance table types.

    Returns
    -------
    tuple or None
        (type_id, confidence, matched_patterns, distribution_matches)
        Returns the best match, or None if no type scores above threshold.
    """
    col_names = [str(c).strip() for c in df.columns]
    best: Optional[Tuple[str, float, List[str], Dict[str, str]]] = None
    best_score = 0.0

    for type_id, ttype in INSURANCE_TABLE_TYPES.items():
        score, patterns, dist_matches = _score_type(df, col_names, ttype)
        if score > best_score:
            best_score = score
            best = (type_id, score, patterns, dist_matches)

    if best is None or best_score < 0.15:
        return None

    return best


def fingerprint_column(
    series: pd.Series,
) -> Optional[Tuple[str, float]]:
    """
    Match a numeric column's distribution against known profiles.

    Returns (profile_name, match_score) or None.
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 5:
        return None

    best_name: Optional[str] = None
    best_score = 0.0

    for name, profile in DISTRIBUTION_PROFILES.items():
        score = _score_distribution(numeric, profile)
        if score > best_score:
            best_score = score
            best_name = name

    if best_name is None or best_score < 0.3:
        return None

    return best_name, best_score


# ---------------------------------------------------------------------------
# Internal scoring
# ---------------------------------------------------------------------------


def _score_type(
    df: pd.DataFrame,
    col_names: List[str],
    ttype: InsuranceTableType,
) -> Tuple[float, List[str], Dict[str, str]]:
    """Score how well a DataFrame matches a table type definition."""
    matched_patterns: List[str] = []
    required_matched = 0
    required_total = 0
    optional_matched = 0
    optional_total = 0

    for cp in ttype.column_patterns:
        if cp.required:
            required_total += 1
        else:
            optional_total += 1

        for cn in col_names:
            if cp.matches(cn):
                matched_patterns.append(f"{cp.pattern} -> {cn}")
                if cp.required:
                    required_matched += 1
                else:
                    optional_matched += 1
                break

    if required_total > 0 and required_matched == 0:
        return 0.0, [], {}

    req_score = required_matched / max(required_total, 1)
    opt_score = optional_matched / max(optional_total, 1)
    pattern_score = 0.6 * req_score + 0.4 * opt_score

    dist_matches: Dict[str, str] = {}
    dist_score = 0.0
    dist_count = 0
    for cp in ttype.column_patterns:
        if cp.distribution is None:
            continue
        for cn in col_names:
            if cp.matches(cn) and cn in df.columns:
                result = fingerprint_column(df[cn])
                if result is not None:
                    matched_profile, conf = result
                    if matched_profile == cp.distribution:
                        dist_matches[cn] = matched_profile
                        dist_score += conf
                    else:
                        dist_score += conf * 0.3
                    dist_count += 1
                break

    avg_dist = (dist_score / dist_count) if dist_count > 0 else 0.5

    final_score = 0.65 * pattern_score + 0.35 * avg_dist

    return round(final_score, 4), matched_patterns, dist_matches


def _score_distribution(
    values: pd.Series,
    profile: DistributionProfile,
) -> float:
    """Score how well a numeric series matches a distribution profile."""
    if len(values) == 0:
        return 0.0

    score = 0.5
    v_min = float(values.min())
    v_max = float(values.max())
    v_mean = float(values.mean())
    v_std = float(values.std()) if len(values) > 1 else 0.0

    if profile.min_val is not None:
        if v_min >= profile.min_val:
            score += 0.1
        elif v_min >= profile.min_val - abs(profile.min_val) * 0.5:
            score += 0.05
        else:
            score -= 0.15

    if profile.max_val is not None:
        if v_max <= profile.max_val:
            score += 0.1
        elif v_max <= profile.max_val * 1.5:
            score += 0.05
        else:
            score -= 0.15

    if profile.typical_mean_low is not None and profile.typical_mean_high is not None:
        if profile.typical_mean_low <= v_mean <= profile.typical_mean_high:
            score += 0.15
        else:
            score -= 0.1

    if profile.typical_std_low is not None and profile.typical_std_high is not None:
        if profile.typical_std_low <= v_std <= profile.typical_std_high:
            score += 0.1

    if profile.is_integer:
        int_frac = (values == values.round()).mean()
        if int_frac > 0.95:
            score += 0.1
        elif int_frac > 0.8:
            score += 0.05

    if profile.is_non_negative:
        if (values >= 0).all():
            score += 0.05
        else:
            score -= 0.1

    return max(0.0, min(1.0, score))
