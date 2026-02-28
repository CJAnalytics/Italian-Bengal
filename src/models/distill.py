"""
Tree-ensemble distillation into multiplicative factor tables.

Converts an XGBoost (or any sklearn-predict-compatible) model into
per-factor relativities that are compatible with
``RatingFactorLevel.differential`` and the existing ``Premium = base × ∏diff``
engine.

Two extraction strategies:
  * **PDP** (default, robust) — partial-dependence via brute-force marginals.
  * **tree_parse** — direct JSON tree dump main-effect accumulation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from src.config import DIFF_CLAMP


def _geometric_mean(values: np.ndarray) -> float:
    log_vals = np.log(np.clip(values, 1e-12, None))
    return float(np.exp(np.mean(log_vals)))


def _clamp(val: float) -> float:
    return float(np.clip(val, DIFF_CLAMP[0], DIFF_CLAMP[1]))


def _normalize_relativities_geomean(
    relativities: dict[str, float],
) -> dict[str, float]:
    """Normalize so the geometric mean of relativities equals 1.0."""
    if not relativities:
        return relativities
    vals = np.array(list(relativities.values()))
    gm = _geometric_mean(vals)
    if gm == 0:
        return relativities
    return {k: _clamp(v / gm) for k, v in relativities.items()}


def extract_pdp_relativities(
    model,
    X_enc: np.ndarray,
    feature_names: list[tuple[str, str]],
    factor_cols: list[str],
    level_ids_by_factor: dict[int, dict[str, int]],
    factor_columns: list[tuple[int, str]],
) -> dict[int, float]:
    """PDP-based relativity extraction.

    For each factor and each level:
      1. Clone ``X_enc``, set all rows to that level's one-hot encoding.
      2. Predict on the modified matrix.
      3. ``relativity = mean_pred_level / overall_mean_pred``.
      4. Clamp to ``DIFF_CLAMP``, normalise per factor so geometric mean = 1.

    Returns ``{level_id: relativity}`` — compatible with
    ``save_run_and_differentials(indicated_by_level=result)``.
    """
    overall_mean = float(np.mean(model.predict(X_enc)))
    if overall_mean == 0:
        overall_mean = 1e-12

    col_to_name: dict[str, str] = {
        f"f{idx - 1}": name for idx, name in factor_columns
    }
    source_to_indices: dict[str, list[int]] = defaultdict(list)
    source_to_levels: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, (src, level_code) in enumerate(feature_names):
        source_to_indices[src].append(i)
        source_to_levels[src][level_code].append(i)

    result: dict[int, float] = {}

    for factor_idx, factor_name in factor_columns:
        src_col = f"f{factor_idx - 1}"
        if src_col not in source_to_indices:
            continue

        all_feature_idxs = source_to_indices[src_col]
        levels_map = source_to_levels[src_col]
        ids_for_factor = level_ids_by_factor.get(factor_idx, {})

        raw_rels: dict[str, float] = {}
        for level_code, feat_idxs in levels_map.items():
            X_mod = X_enc.copy()
            X_mod[:, all_feature_idxs] = 0.0
            for fi in feat_idxs:
                X_mod[:, fi] = 1.0
            mean_pred = float(np.mean(model.predict(X_mod)))
            raw_rels[level_code] = mean_pred / overall_mean

        normed = _normalize_relativities_geomean(raw_rels)

        for level_code, rel in normed.items():
            level_id = ids_for_factor.get(level_code)
            if level_id is not None:
                result[level_id] = rel

    return result


def extract_xgb_tree_main_effects(
    model,
    feature_names: list[tuple[str, str]],
    factor_cols: list[str],
    factor_columns: list[tuple[int, str]],
) -> dict[str, dict[str, float]]:
    """Parse XGBoost JSON tree dump and accumulate leaf values per feature.

    Returns ``{source_col: {level_code: log_effect}}``.
    """
    booster = model.get_booster()
    trees = booster.get_dump(dump_format="json")

    feature_idx_to_src_level: dict[int, tuple[str, str]] = {
        i: (src, lev) for i, (src, lev) in enumerate(feature_names)
    }

    effects: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    def _walk(node: dict, active_features: set[int]) -> None:
        if "leaf" in node:
            leaf_val = node["leaf"]
            for fi in active_features:
                if fi in feature_idx_to_src_level:
                    src, lev = feature_idx_to_src_level[fi]
                    effects[src][lev].append(leaf_val)
            return
        split_feat = int(node.get("split", "0").replace("f", ""))
        yes_child = node.get("yes", -1)
        no_child = node.get("no", -1)
        for child in node.get("children", []):
            child_id = child.get("nodeid", -1)
            new_active = set(active_features)
            if child_id == yes_child:
                new_active.add(split_feat)
            _walk(child, new_active)

    for tree_json in trees:
        tree = json.loads(tree_json)
        _walk(tree, set())

    result: dict[str, dict[str, float]] = {}
    for src_col, level_dict in effects.items():
        result[src_col] = {
            lev: float(np.mean(vals)) for lev, vals in level_dict.items()
        }
    return result


def log_effects_to_relativities(
    log_effects: dict[str, dict[str, float]],
    level_ids_by_factor: dict[int, dict[str, int]],
    factor_columns: list[tuple[int, str]],
) -> dict[int, float]:
    """Convert log-scale tree effects to multiplicative relativities.

    ``exp()``, geometric-mean normalise per factor, clamp, then map to level IDs.
    """
    result: dict[int, float] = {}
    for factor_idx, factor_name in factor_columns:
        src_col = f"f{factor_idx - 1}"
        if src_col not in log_effects:
            continue
        raw = {lev: np.exp(val) for lev, val in log_effects[src_col].items()}
        normed = _normalize_relativities_geomean(raw)
        ids_for_factor = level_ids_by_factor.get(factor_idx, {})
        for lev, rel in normed.items():
            lid = ids_for_factor.get(lev)
            if lid is not None:
                result[lid] = rel
    return result


def distill_to_factor_table(
    model,
    X_enc: np.ndarray,
    y: np.ndarray,
    feature_names: list[tuple[str, str]],
    factor_cols: list[str],
    level_ids_by_factor: dict[int, dict[str, int]],
    factor_columns: list[tuple[int, str]],
    method: str = "pdp",
) -> dict[int, float]:
    """Main entry point — distil a tree model into a multiplicative factor table.

    Parameters
    ----------
    method : "pdp" | "tree_parse"
        ``"pdp"`` (default) is model-agnostic and robust.
        ``"tree_parse"`` requires an XGBoost model with ``get_booster()``.

    Returns ``{level_id: relativity}`` for
    ``save_run_and_differentials(indicated_by_level=...)``.
    """
    if method == "tree_parse":
        log_eff = extract_xgb_tree_main_effects(
            model, feature_names, factor_cols, factor_columns
        )
        return log_effects_to_relativities(
            log_eff, level_ids_by_factor, factor_columns
        )

    return extract_pdp_relativities(
        model,
        X_enc,
        feature_names,
        factor_cols,
        level_ids_by_factor,
        factor_columns,
    )


def extract_interaction_relativities(
    model,
    X_enc: np.ndarray,
    feature_names: list[tuple[str, str]],
    factor_columns: list[tuple[int, str]],
    interaction_pairs: list[tuple[str, str]],
) -> dict[str, list[dict]]:
    """Two-way PDP interaction relativities.

    Returns ``{interaction_col: [{"cell": "LevA×LevB", "relativity": float,
    "count": int}, ...]}`` matching ``_estimate_interaction_effects()`` format.
    """
    overall_mean = float(np.mean(model.predict(X_enc)))
    if overall_mean == 0:
        overall_mean = 1e-12

    col_to_indices: dict[str, list[int]] = defaultdict(list)
    col_to_levels: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, (src, lev) in enumerate(feature_names):
        col_to_indices[src].append(i)
        col_to_levels[src][lev].append(i)

    col_idx_name: dict[str, str] = {
        f"f{idx - 1}": name for idx, name in factor_columns
    }

    result: dict[str, list[dict]] = {}

    for col_a, col_b in interaction_pairs:
        src_a = col_a if col_a.startswith("f") else None
        src_b = col_b if col_b.startswith("f") else None
        if src_a is None or src_b is None:
            for idx, name in factor_columns:
                if name.lower() == col_a.lower():
                    src_a = f"f{idx - 1}"
                if name.lower() == col_b.lower():
                    src_b = f"f{idx - 1}"
        if src_a is None or src_b is None:
            continue

        all_a = col_to_indices.get(src_a, [])
        all_b = col_to_indices.get(src_b, [])
        if not all_a or not all_b:
            continue

        interaction_key = f"{col_idx_name.get(src_a, src_a)}×{col_idx_name.get(src_b, src_b)}"
        cells: list[dict] = []

        for lev_a, feat_a in col_to_levels[src_a].items():
            for lev_b, feat_b in col_to_levels[src_b].items():
                X_mod = X_enc.copy()
                X_mod[:, all_a] = 0.0
                X_mod[:, all_b] = 0.0
                for fi in feat_a:
                    X_mod[:, fi] = 1.0
                for fi in feat_b:
                    X_mod[:, fi] = 1.0
                mean_pred = float(np.mean(model.predict(X_mod)))
                rel = _clamp(mean_pred / overall_mean)
                cells.append({
                    "cell": f"{lev_a}×{lev_b}",
                    "relativity": rel,
                    "count": len(X_enc),
                })

        cells.sort(key=lambda c: abs(c["relativity"] - 1.0), reverse=True)
        result[interaction_key] = cells[:50]

    return result
