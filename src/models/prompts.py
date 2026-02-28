"""
LLM prompt templates for Stage 3 — DATA CLEANSE Phase B.

Kept separate from cleanser.py so prompt text is easy to version and audit.
"""

from typing import List

# Canonical P&C insurance attribute dictionary.
# Extend this list as the data steward discovers additional standard terms.
CANONICAL_TERMS: List[str] = [
    "written_premium",
    "earned_premium",
    "loss_incurred",
    "loss_paid",
    "loss_reserve",
    "alae_paid",
    "alae_reserve",
    "claimant_count",
    "policy_count",
    "exposure",
    "effective_date",
    "expiration_date",
    "policy_number",
    "claim_number",
    "coverage_code",
    "line_of_business",
    "state",
    "zip_code",
    "insured_name",
    "agent_code",
    "renewal_date",
    "cancellation_date",
    "deductible",
    "limit",
    "premium_change",
    "prior_premium",
    "current_premium",
    "underwriting_year",
    "accident_year",
    "report_year",
    "development_period",
    "loss_ratio",
    "combined_ratio",
    "expense_ratio",
    "frequency",
    "severity",
    "pure_premium",
    "territory",
    "risk_score",
    "credit_score",
    "vehicle_vin",
    "vehicle_make",
    "vehicle_model",
    "vehicle_year",
    "driver_age",
    "driver_gender",
    "property_address",
    "construction_type",
    "year_built",
    "square_footage",
    "replacement_cost",
    "actual_cash_value",
]

SYSTEM_PROMPT = """\
You are a P&C insurance data steward. You will receive a list of raw \
column/attribute names extracted from insurance data files. Map each raw name \
to the closest standard P&C term from the canonical dictionary below. \
Return JSON only — no prose, no markdown fences.

Rules:
- Handle typos, abbreviations, and inconsistent casing.
- If no confident match exists, return "UNMAPPED" with a confidence score.
- Never invent standard terms not in the dictionary.

Canonical terms: {canonical_terms}

Respond as:
[{{"raw": "<original>", "standard": "<mapped_term>", "confidence": 0.0-1.0}}]
"""


def build_mapping_prompt(raw_attributes: List[str]) -> str:
    """Return the full user-turn message for the semantic mapping call."""
    terms_str = ", ".join(CANONICAL_TERMS)
    system = SYSTEM_PROMPT.format(canonical_terms=terms_str)
    attribute_list = "\n".join(f"- {attr}" for attr in raw_attributes)
    return f"{system}\n\nAttributes to map:\n{attribute_list}"


def get_system_message() -> str:
    """Return the system message portion only (for models with explicit system role)."""
    return SYSTEM_PROMPT.format(canonical_terms=", ".join(CANONICAL_TERMS))


def get_user_message(raw_attributes: List[str]) -> str:
    """Return the user-turn portion only."""
    return "Attributes to map:\n" + "\n".join(f"- {attr}" for attr in raw_attributes)
