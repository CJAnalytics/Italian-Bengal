"""
Rating model pipeline constants for actuarial MLOps.

Centralises all tuning knobs so that every downstream module references
a single source of truth.  Values are chosen to match existing
RatingFactorLevel bounds and Canadian P&C regulatory requirements.
"""

# ---------------------------------------------------------------------------
# Target column mapping (matches _build_dataset outcome_type strings)
# ---------------------------------------------------------------------------
TARGETS = {
    "frequency": "claim_count",
    "severity": "avg_claim_amount",
    "loss_cost": "incurred",
}

# ---------------------------------------------------------------------------
# Regulatory — prohibited rating variables (Canadian)
# ---------------------------------------------------------------------------
PROHIBITED_COLUMNS: frozenset[str] = frozenset({
    "credit_score",
    "credit_rating",
    "credit_bureau_score",
    "fico",
    "fico_score",
    "beacon_score",
    "equifax_score",
    "transunion_score",
})

# ---------------------------------------------------------------------------
# Differential clamp — must match RatingFactorLevel constraint
# ---------------------------------------------------------------------------
DIFF_CLAMP = (0.01, 10.0)

# ---------------------------------------------------------------------------
# Target encoding (high-cardinality categorical features)
# ---------------------------------------------------------------------------
TE_FOLDS = 5
TE_SMOOTHING = 10.0
HIGH_CARDINALITY_THRESHOLD = 20

# ---------------------------------------------------------------------------
# Spatial smoothing (FSA / postal-code territory)
# ---------------------------------------------------------------------------
SPATIAL_BANDWIDTH = 3
SPATIAL_MIN_EXPOSURE = 30

# ---------------------------------------------------------------------------
# XGBoost defaults (constrained blueprint)
# ---------------------------------------------------------------------------
XGB_MAX_DEPTH = 5
XGB_N_ESTIMATORS = 200
XGB_LEARNING_RATE = 0.05
XGB_MIN_CHILD_WEIGHT = 50

# ---------------------------------------------------------------------------
# Interaction constraint groups
# ---------------------------------------------------------------------------
DEMOGRAPHIC_FACTORS: frozenset[str] = frozenset({
    "age_band",
    "age_group",
    "gender",
    "marital_status",
    "years_licensed",
    "driver_training",
})

TERRITORIAL_FACTORS: frozenset[str] = frozenset({
    "territory",
    "region",
    "province",
    "fsa",
    "postal_prefix",
})

# ---------------------------------------------------------------------------
# Monitoring & validation
# ---------------------------------------------------------------------------
PSI_ALERT_THRESHOLD = 0.20
CV_FOLDS = 5
RANDOM_SEED = 42
