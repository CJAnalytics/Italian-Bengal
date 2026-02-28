"""
Constrained XGBoost blueprint for actuarial rating.

Provides interaction constraints (demographic / territorial / other buckets)
and monotone constraints for interpretability and regulatory compliance.
The resulting ``XGBRegressor`` uses the sklearn-compatible API.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import xgboost as xgb

from src.config import (
    DEMOGRAPHIC_FACTORS,
    RANDOM_SEED,
    TERRITORIAL_FACTORS,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    XGB_MIN_CHILD_WEIGHT,
    XGB_N_ESTIMATORS,
)


def build_interaction_constraints(
    feature_names: list[tuple[str, str]],
    factor_columns: list[tuple[int, str]],
) -> list[list[int]]:
    """Group one-hot feature indices into regulatory interaction buckets.

    Parameters
    ----------
    feature_names : list of (source_column, level_code)
        From ``_encode_X()`` — e.g. ``[("f0", "T1"), ("f0", "T2"), ...]``.
    factor_columns : list of (1-based-index, factor_name)
        From ``_get_factor_structure()``.

    Returns
    -------
    Three index lists ``[demographic_indices, territorial_indices, other_indices]``
    suitable for ``xgb.XGBRegressor(interaction_constraints=...)``.
    """
    col_to_name: dict[str, str] = {
        f"f{idx - 1}": name.lower() for idx, name in factor_columns
    }

    demo: list[int] = []
    terr: list[int] = []
    other: list[int] = []

    demo_lower = {f.lower() for f in DEMOGRAPHIC_FACTORS}
    terr_lower = {f.lower() for f in TERRITORIAL_FACTORS}

    for i, (src_col, _level) in enumerate(feature_names):
        factor_name = col_to_name.get(src_col, "").lower()
        if factor_name in demo_lower:
            demo.append(i)
        elif factor_name in terr_lower:
            terr.append(i)
        else:
            other.append(i)

    return [demo, terr, other]


def build_monotone_constraints(
    feature_names: list[tuple[str, str]],
    factor_columns: list[tuple[int, str]],
    monotone_map: Mapping[str, int] | None = None,
) -> list[int]:
    """Per-feature monotone direction constraints.

    Parameters
    ----------
    monotone_map : dict mapping factor_name -> +1 / -1
        Defaults to ``{"prior_claims": 1, "deductible": -1}``.
        +1 = increasing relationship, -1 = decreasing.

    Returns a list of ``0 / 1 / -1`` with one entry per encoded feature.
    """
    if monotone_map is None:
        monotone_map = {"prior_claims": 1, "deductible": -1}

    col_to_name: dict[str, str] = {
        f"f{idx - 1}": name.lower() for idx, name in factor_columns
    }
    monotone_lower = {k.lower(): v for k, v in monotone_map.items()}

    constraints: list[int] = []
    for src_col, _level in feature_names:
        factor_name = col_to_name.get(src_col, "").lower()
        constraints.append(monotone_lower.get(factor_name, 0))
    return constraints


def create_constrained_xgboost(
    objective: str = "reg:squarederror",
    interaction_constraints: list[list[int]] | None = None,
    monotone_constraints: list[int] | tuple[int, ...] | None = None,
) -> xgb.XGBRegressor:
    """Return an sklearn-compatible ``XGBRegressor`` with actuarial constraints.

    Parameters
    ----------
    objective : str
        XGBoost objective — common choices: ``"count:poisson"``,
        ``"reg:tweedie"``, ``"reg:gamma"``, ``"reg:squarederror"``.
    interaction_constraints : list of index lists, optional
        Output of ``build_interaction_constraints()``.
    monotone_constraints : list of 0/1/-1, optional
        Output of ``build_monotone_constraints()``.
    """
    params: dict = dict(
        objective=objective,
        max_depth=XGB_MAX_DEPTH,
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LEARNING_RATE,
        min_child_weight=XGB_MIN_CHILD_WEIGHT,
        random_state=RANDOM_SEED,
        tree_method="hist",
        verbosity=0,
    )
    if interaction_constraints is not None:
        params["interaction_constraints"] = interaction_constraints
    if monotone_constraints is not None:
        params["monotone_constraints"] = tuple(monotone_constraints)

    return xgb.XGBRegressor(**params)


# ---------------------------------------------------------------------------
# Integration hook — append to predictive_rating.BLUEPRINTS:
#
#   from src.models.train_xgboost import (
#       build_interaction_constraints,
#       build_monotone_constraints,
#       create_constrained_xgboost,
#   )
#
#   BLUEPRINTS.append((
#       "constrained_xgb",
#       "Constrained XGBoost",
#       "best_in_class",
#       lambda: create_constrained_xgboost(objective="count:poisson"),
#   ))
# ---------------------------------------------------------------------------
