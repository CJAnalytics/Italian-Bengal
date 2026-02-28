"""
Semantic Role Registry — canonical vocabulary for column meanings.

Every column in the conformed layer is mapped to a semantic role from this
registry.  The analytics platform and modeling engine use role names to
query data without knowing actual column names.

The registry is extensible: users can add custom roles at runtime via
``register_custom_role``.  Custom roles persist in the catalog.

Categories
----------
identifier  — columns that uniquely identify entities
measure     — numeric values (premiums, amounts, rates)
dimension   — categorical/descriptive attributes
date        — temporal columns
geospatial  — location-related columns
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Role categories
# ---------------------------------------------------------------------------


class RoleCategory(str, Enum):
    IDENTIFIER = "identifier"
    MEASURE = "measure"
    DIMENSION = "dimension"
    DATE = "date"
    GEOSPATIAL = "geospatial"
    CUSTOM = "custom"


# ---------------------------------------------------------------------------
# Built-in roles — each tuple is (role_name, category, keyword_aliases)
#
# keyword_aliases are used by role_assigner.py for fuzzy name matching.
# Order within each group is canonical; first alias is the "primary" form.
# ---------------------------------------------------------------------------

_BUILT_IN: List[Tuple[str, RoleCategory, Tuple[str, ...]]] = [
    # --- Identifiers ---------------------------------------------------------
    ("policy_identifier", RoleCategory.IDENTIFIER, (
        "policy_number", "policy_no", "policy_id", "pol_no", "pol_num",
        "policy_num", "policy_ref", "policy_key", "policy",
    )),
    ("claim_identifier", RoleCategory.IDENTIFIER, (
        "claim_number", "claim_no", "claim_id", "clm_no", "clm_num",
        "claim_num", "claim_ref", "claim_key",
    )),
    ("transaction_identifier", RoleCategory.IDENTIFIER, (
        "transaction_id", "trans_id", "txn_id", "trx_id",
        "transaction_number", "trans_no", "txn_no",
    )),
    ("coverage_identifier", RoleCategory.IDENTIFIER, (
        "coverage_id", "cov_id", "coverage_number", "cov_no", "cov_num",
    )),
    ("broker_identifier", RoleCategory.IDENTIFIER, (
        "broker_id", "broker_code", "broker_no", "agent_id", "producer_id",
        "intermediary_id",
    )),
    ("object_identifier", RoleCategory.IDENTIFIER, (
        "object_id", "vehicle_id", "vin", "property_id", "building_id",
        "location_id", "asset_id", "unit_id", "item_id",
    )),

    # --- Measures ------------------------------------------------------------
    ("written_premium", RoleCategory.MEASURE, (
        "written_premium", "gwp", "gross_written_premium", "written_prem",
        "premium_written", "wp",
    )),
    ("earned_premium", RoleCategory.MEASURE, (
        "earned_premium", "gep", "gross_earned_premium", "earned_prem",
        "premium_earned", "ep",
    )),
    ("total_insured_value", RoleCategory.MEASURE, (
        "total_insured_value", "tiv", "insured_value", "sum_insured",
    )),
    ("claim_amount_incurred", RoleCategory.MEASURE, (
        "incurred", "claim_amount_incurred", "total_incurred",
        "incurred_amount", "incurred_loss",
    )),
    ("claim_amount_paid", RoleCategory.MEASURE, (
        "paid", "claim_amount_paid", "paid_amount", "total_paid",
        "paid_loss", "amount_paid",
    )),
    ("claim_amount_reserved", RoleCategory.MEASURE, (
        "reserved", "claim_amount_reserved", "reserve", "total_reserve",
        "outstanding_reserve", "case_reserve",
    )),
    ("deductible_amount", RoleCategory.MEASURE, (
        "deductible", "deductible_amount", "ded", "ded_amount",
    )),
    ("limit_amount", RoleCategory.MEASURE, (
        "limit", "limit_amount", "coverage_limit", "policy_limit",
    )),
    ("base_rate", RoleCategory.MEASURE, (
        "base_rate", "base_premium", "manual_rate",
    )),
    ("rate_relativity", RoleCategory.MEASURE, (
        "rate_relativity", "relativity", "factor", "rating_factor",
        "rate_factor", "multiplier",
    )),

    # --- Dimensions ----------------------------------------------------------
    ("line_of_business", RoleCategory.DIMENSION, (
        "line_of_business", "lob", "business_line", "line",
        "product_line", "product",
    )),
    ("region", RoleCategory.DIMENSION, (
        "region", "territory", "province", "state", "geography",
        "geo", "zone",
    )),
    ("peril", RoleCategory.DIMENSION, (
        "peril", "cause_of_loss", "loss_cause", "cause",
    )),
    ("coverage_type", RoleCategory.DIMENSION, (
        "coverage_type", "coverage_code", "cov_type", "cov_code",
        "coverage_desc", "coverage_name",
    )),
    ("broker_name", RoleCategory.DIMENSION, (
        "broker_name", "agent_name", "producer_name",
        "intermediary_name", "broker",
    )),
    ("broker_tier", RoleCategory.DIMENSION, (
        "broker_tier", "agent_tier", "broker_level", "broker_segment",
    )),
    ("policy_status", RoleCategory.DIMENSION, (
        "policy_status", "pol_status", "status",
    )),
    ("claim_status", RoleCategory.DIMENSION, (
        "claim_status", "clm_status",
    )),
    ("transaction_type", RoleCategory.DIMENSION, (
        "transaction_type", "trans_type", "txn_type", "trx_type",
        "transaction_code",
    )),
    ("rating_factor_name", RoleCategory.DIMENSION, (
        "rating_factor_name", "factor_name", "rating_variable",
    )),
    ("rating_factor_level", RoleCategory.DIMENSION, (
        "rating_factor_level", "factor_level", "rating_level",
    )),

    # --- Dates ---------------------------------------------------------------
    ("effective_date", RoleCategory.DATE, (
        "effective_date", "eff_date", "inception_date", "inception",
        "policy_effective_date", "start_date",
    )),
    ("expiry_date", RoleCategory.DATE, (
        "expiry_date", "expiration_date", "exp_date", "policy_expiry_date",
        "end_date", "termination_date",
    )),
    ("loss_date", RoleCategory.DATE, (
        "loss_date", "date_of_loss", "dol", "occurrence_date",
        "accident_date", "incident_date",
    )),
    ("transaction_date", RoleCategory.DATE, (
        "transaction_date", "trans_date", "txn_date", "trx_date",
        "posting_date",
    )),
    ("report_date", RoleCategory.DATE, (
        "report_date", "reported_date", "notification_date",
    )),
    ("accounting_date", RoleCategory.DATE, (
        "accounting_date", "acct_date", "accounting_period",
    )),

    # --- Geospatial ----------------------------------------------------------
    ("latitude", RoleCategory.GEOSPATIAL, (
        "latitude", "lat",
    )),
    ("longitude", RoleCategory.GEOSPATIAL, (
        "longitude", "lon", "lng", "long",
    )),
    ("postal_code", RoleCategory.GEOSPATIAL, (
        "postal_code", "zip_code", "zip", "postcode", "fsa",
        "postal", "forward_sortation_area",
    )),
]


# ---------------------------------------------------------------------------
# Registry class
# ---------------------------------------------------------------------------


class SemanticRoleRegistry:
    """In-memory registry of all known semantic roles.

    Initialised with the built-in P&C insurance roles.  Call
    ``register_custom_role`` to extend at runtime.
    """

    def __init__(self) -> None:
        self._roles: Dict[str, RoleCategory] = {}
        self._keywords: Dict[str, Tuple[str, ...]] = {}
        self._keyword_index: Dict[str, str] = {}

        for role_name, category, aliases in _BUILT_IN:
            self._register(role_name, category, aliases)

    def _register(
        self, role_name: str, category: RoleCategory, aliases: Tuple[str, ...]
    ) -> None:
        self._roles[role_name] = category
        self._keywords[role_name] = aliases
        for alias in aliases:
            self._keyword_index[alias.lower()] = role_name

    # -- public API -----------------------------------------------------------

    def register_custom_role(
        self,
        role_name: str,
        category: RoleCategory = RoleCategory.CUSTOM,
        aliases: Tuple[str, ...] = (),
    ) -> None:
        """Add a user-defined role to the registry."""
        self._register(role_name, category, aliases or (role_name,))

    def lookup_by_keyword(self, keyword: str) -> Optional[str]:
        """Return the role name that matches a keyword, or None."""
        return self._keyword_index.get(keyword.lower())

    def category_of(self, role_name: str) -> Optional[RoleCategory]:
        """Return the category for a role, or None if unknown."""
        return self._roles.get(role_name)

    def all_roles(self) -> Dict[str, RoleCategory]:
        """Return a copy of {role_name: category}."""
        return dict(self._roles)

    def keywords_for(self, role_name: str) -> Tuple[str, ...]:
        """Return the keyword aliases registered for a role."""
        return self._keywords.get(role_name, ())

    def all_keywords(self) -> Dict[str, str]:
        """Return a copy of {keyword: role_name}."""
        return dict(self._keyword_index)

    def roles_in_category(self, category: RoleCategory) -> List[str]:
        """Return all role names belonging to a category."""
        return [r for r, c in self._roles.items() if c == category]

    @property
    def identifiers(self) -> FrozenSet[str]:
        return frozenset(self.roles_in_category(RoleCategory.IDENTIFIER))

    @property
    def measures(self) -> FrozenSet[str]:
        return frozenset(self.roles_in_category(RoleCategory.MEASURE))

    @property
    def dimensions(self) -> FrozenSet[str]:
        return frozenset(self.roles_in_category(RoleCategory.DIMENSION))

    @property
    def dates(self) -> FrozenSet[str]:
        return frozenset(self.roles_in_category(RoleCategory.DATE))

    @property
    def geospatial(self) -> FrozenSet[str]:
        return frozenset(self.roles_in_category(RoleCategory.GEOSPATIAL))


# Module-level singleton for convenience
ROLE_REGISTRY = SemanticRoleRegistry()
