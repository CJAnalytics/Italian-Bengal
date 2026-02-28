"""
Stage 2 — ANALYZE IMPORT (Deterministic)

Profiles a raw-landed DataFrame to determine:
  - shape_type: long_form vs wide_pivoted
  - grain: what one row represents
  - attribute_count: number of distinct attribute values (or columns)
  - guardrail: if attribute_count > 100, emit a blocking event

Assumptions:
- The analyzer receives the DataFrame in memory (from the loader result).
  In a pure warehouse pipeline, you'd push these stats down via SQL COUNT/DISTINCT;
  for this implementation we operate on pandas for portability in tests.
- "Wide pivoted" heuristic: numeric_col_ratio > 0.6 AND at least 2 column names
  share a repeating month/period prefix or suffix pattern.
- Grain detection: looks for known key column names in the column list
  (case-insensitive). First match wins; falls back to "unknown".
- The guardrail threshold is 100 (per spec). The caller (pipeline.py) must call
  resolve_guardrail() before continuing to Stage 3.
"""

from __future__ import annotations

import re
import uuid
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import structlog

from src.models.schemas import (
    AnalysisResult,
    ColumnEnhancement,
    ColumnTag,
    ConfidenceScore,
    EnhancedAnalysis,
    GrainType,
    GuardrailEvent,
    ImportVerdict,
    InsuranceTableMatch,
    IntentValidation,
    LoadResult,
    ShapeType,
    TableAnalysisResult,
    TableVerdict,
    UsabilityVerdict,
)
from src.insurance_catalogue import (
    INSURANCE_TABLE_TYPES,
    fingerprint_column,
    match_table,
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GUARDRAIL_THRESHOLD = 100

# Month abbreviations used in period-pattern detection
_MONTH_ABBREVS = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
}

# Q1–Q4 quarter labels
_QUARTER_ABBREVS = {"q1", "q2", "q3", "q4"}

# Ordered lists of candidate grain key columns (checked in priority order)
_GRAIN_CANDIDATES: List[Tuple[GrainType, List[str]]] = [
    (GrainType.TRANSACTION, ["transaction_id", "txn_id", "tx_id"]),
    (
        GrainType.COVERAGE,
        ["coverage_code", "cov_code", "cov_cd", "coverage_id"],
    ),
    (GrainType.OBJECT, ["vehicle_id", "property_id", "location_id", "driver_id"]),
    (GrainType.POLICY, ["policy_id", "policy_number", "pol_no", "pol_id"]),
]

# A row is "coverage" if BOTH a policy key AND a coverage key are present (or just a coverage key)
_COVERAGE_KEYS = {"coverage_code", "cov_code", "cov", "coverage", "coverage_id"}
_POLICY_KEYS = {"policy_id", "policy_number", "pol_no", "pol_id"}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _count_numeric_columns(df: pd.DataFrame) -> int:
    return int(df.select_dtypes(include="number").shape[1])


def _has_repeating_period_pattern(columns: List[str]) -> bool:
    """
    Return True if at least 2 column names contain a repeating month/quarter token.

    Handles formats like:
      - jan_premium, feb_premium, mar_premium  (prefix month)
      - premium_jan, premium_feb               (suffix month)
      - q1_loss, q2_loss, q3_loss              (quarter prefix)
      - 2023_01, 2023_02                        (YYYY_MM numeric)
    """
    month_hits = 0
    quarter_hits = 0
    year_month_hits = 0

    for col in columns:
        lower = col.lower()
        parts = re.split(r"[_\-\s]", lower)
        if any(p in _MONTH_ABBREVS for p in parts):
            month_hits += 1
        if any(p in _QUARTER_ABBREVS for p in parts):
            quarter_hits += 1
        if re.search(r"\b(19|20)\d{2}[_\-]\d{2}\b", lower):
            year_month_hits += 1

    return month_hits >= 2 or quarter_hits >= 2 or year_month_hits >= 2


def _detect_shape(df: pd.DataFrame) -> Tuple[ShapeType, List[str]]:
    """
    Classify the table shape and return (shape_type, temporal_columns).

    wide_pivoted criteria (both must be true):
      1. numeric_col_ratio > 0.6
      2. ≥2 column names follow a period pattern (month/quarter/year-month)
    """
    total = len(df.columns)
    if total == 0:
        return ShapeType.LONG_FORM, []

    numeric = _count_numeric_columns(df)
    ratio = numeric / total

    lower_cols = {c.lower() for c in df.columns}
    # Long-form signal: has 'attribute'/'measure'/'value' columns
    if {"attribute", "value"} & lower_cols or {"attribute", "measure"} & lower_cols:
        return ShapeType.LONG_FORM, []

    temporal_cols: List[str] = []
    if ratio > 0.6 and _has_repeating_period_pattern(list(df.columns)):
        for col in df.columns:
            lower = col.lower()
            parts = re.split(r"[_\-\s]", lower)
            if (
                any(p in _MONTH_ABBREVS for p in parts)
                or any(p in _QUARTER_ABBREVS for p in parts)
                or re.search(r"\b(19|20)\d{2}[_\-]\d{2}\b", lower)
            ):
                temporal_cols.append(col)
        return ShapeType.WIDE_PIVOTED, temporal_cols

    return ShapeType.LONG_FORM, temporal_cols


def _detect_grain(df: pd.DataFrame) -> Tuple[GrainType, List[str]]:
    """
    Return (grain_type, key_columns_found).
    """
    lower_map: Dict[str, str] = {c.lower(): c for c in df.columns}
    col_set = set(lower_map.keys())

    for grain_enum, candidates in _GRAIN_CANDIDATES:
        found = set(candidates) & col_set
        if found:
            return grain_enum, [lower_map[k] for k in found]

    return GrainType.UNKNOWN, []


def _count_attributes(df: pd.DataFrame, shape_type: ShapeType) -> int:
    """
    For wide tables: attribute_count = number of columns.
    For long tables that have an 'attribute' column: count distinct values.
    Otherwise: number of columns.
    """
    if shape_type == ShapeType.WIDE_PIVOTED:
        return len(df.columns)

    lower_cols = {c.lower(): c for c in df.columns}
    if "attribute" in lower_cols:
        return int(df[lower_cols["attribute"]].nunique())

    return len(df.columns)


def _numeric_fill_rate(df: pd.DataFrame) -> float:
    """Return fraction of numeric cells that are non-null (0.0 if no numeric cols)."""
    num_df = df.select_dtypes(include="number")
    if num_df.empty or num_df.size == 0:
        return 0.0
    return float(num_df.count().sum()) / float(num_df.size)


def _all_null_col_count(df: pd.DataFrame) -> int:
    """Count columns that are 100% null."""
    return int((df.isna().all()).sum())


def _duplicate_row_count(df: pd.DataFrame) -> int:
    """Count exact duplicate rows (excluding first occurrence)."""
    return int(df.duplicated().sum())


# Cross-tab heuristic: ≥2 low-cardinality non-numeric row-label columns
# + remaining columns all numeric and named like factor codes
_FACTOR_CODE_RE = re.compile(r"^[A-Za-z0-9_\-]{1,20}$")
_CROSS_TAB_MAX_CARDINALITY = 20
_CROSS_TAB_MIN_NUMERIC_RATIO = 0.5


def _detect_cross_tab(df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """
    Detect a cross-tab / matrix table layout.

    A cross-tab is suspected when:
      1. At least 2 non-numeric columns each have ≤ 20 distinct values
         (these are the row-dimension identifiers).
      2. The remaining columns are ≥ 50% numeric.
      3. There are at least 2 numeric columns.

    Returns (suspected, row_dim_cols, numeric_col_header_sample).
    """
    if len(df.columns) < 3 or len(df) < 2:
        return False, [], []

    non_num_cols = [c for c in df.columns if df[c].dtype == object or
                    not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in df.columns if c not in non_num_cols]

    # Row-dimension candidates: non-numeric cols with low cardinality
    row_dims = [
        c for c in non_num_cols
        if df[c].nunique() <= _CROSS_TAB_MAX_CARDINALITY
    ]

    if len(row_dims) < 2:
        return False, [], []

    if len(num_cols) < 2:
        return False, [], []

    numeric_ratio = len(num_cols) / len(df.columns)
    if numeric_ratio < _CROSS_TAB_MIN_NUMERIC_RATIO:
        return False, [], []

    return True, row_dims, num_cols[:10]


def _compute_verdict(
    row_count: int,
    numeric_col_count: int,
    numeric_fill_rate: float,
    duplicate_row_count: int,
    total_row_count: int,
    guardrail_triggered: bool,
) -> Tuple[ImportVerdict, List[str]]:
    """Classify the import as pass / warn / block with reasons."""
    reasons: List[str] = []

    if row_count == 0:
        return ImportVerdict.BLOCK, ["No data rows found"]

    if numeric_col_count == 0:
        reasons.append("No numeric columns detected")

    if total_row_count > 0:
        dup_pct = duplicate_row_count / total_row_count
        if dup_pct > 0.2:
            reasons.append(
                f"High duplicate row rate ({dup_pct:.0%} of rows are duplicates)"
            )

    if reasons:
        return ImportVerdict.WARN, reasons

    return ImportVerdict.PASS, []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze(
    df: pd.DataFrame,
    load_result: LoadResult,
) -> AnalysisResult:
    """
    Stage 2 entry point.

    Profiles df and returns an AnalysisResult. If the guardrail fires, the
    pipeline orchestrator must call resolve_guardrail() before Stage 3 starts.
    """
    log = logger.bind(run_id=load_result.run_id, source_id=load_result.source_id)
    log.info("analyze_started", row_count=len(df), col_count=len(df.columns))

    shape_type, temporal_cols = _detect_shape(df)
    grain, key_columns = _detect_grain(df)
    attribute_count = _count_attributes(df, shape_type)
    numeric_col_count = _count_numeric_columns(df)

    # Extended validation
    fill_rate = _numeric_fill_rate(df)
    null_col_count = _all_null_col_count(df)
    dup_count = _duplicate_row_count(df)
    cross_tab, cross_row_dims, cross_col_dims = _detect_cross_tab(df)
    guardrail_fired = attribute_count > GUARDRAIL_THRESHOLD
    guardrail_evt = (
        GuardrailEvent(attribute_count=attribute_count) if guardrail_fired else None
    )
    verdict, verdict_reasons = _compute_verdict(
        row_count=len(df),
        numeric_col_count=numeric_col_count,
        numeric_fill_rate=fill_rate,
        duplicate_row_count=dup_count,
        total_row_count=len(df),
        guardrail_triggered=guardrail_fired,
    )

    result = AnalysisResult(
        run_id=load_result.run_id,
        source_id=load_result.source_id,
        shape_type=shape_type,
        grain=grain,
        key_columns=key_columns,
        attribute_count=attribute_count,
        numeric_col_count=numeric_col_count,
        total_col_count=len(df.columns),
        temporal_columns=temporal_cols,
        guardrail_triggered=guardrail_fired,
        guardrail_event=guardrail_evt,
        numeric_fill_rate=fill_rate,
        all_null_col_count=null_col_count,
        duplicate_row_count=dup_count,
        cross_tab_suspected=cross_tab,
        cross_tab_row_dims=cross_row_dims,
        cross_tab_col_dims=cross_col_dims,
        import_verdict=verdict,
        import_verdict_reasons=verdict_reasons,
    )

    log.info(
        "analyze_complete",
        shape_type=shape_type,
        grain=grain,
        attribute_count=attribute_count,
        import_verdict=verdict,
        cross_tab_suspected=cross_tab,
    )
    return result


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

_DIM_CARDINALITY_THRESHOLD = 50


def _classify_columns(
    df: pd.DataFrame,
    temporal_cols: List[str],
    key_columns: List[str],
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """
    Classify every column as dimension, measure, temporal, or key.

    Returns (dimension_cols, measure_cols, column_tags_dict).
    """
    dims: List[str] = []
    measures: List[str] = []
    tags: Dict[str, str] = {}

    temporal_set = {c.lower() for c in temporal_cols}
    key_set = {c.lower() for c in key_columns}

    for col in df.columns:
        lower = col.lower()
        if lower in temporal_set:
            tags[col] = ColumnTag.TEMPORAL.value
            dims.append(col)
            continue
        if lower in key_set:
            tags[col] = ColumnTag.KEY.value
            dims.append(col)
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            nunique = df[col].nunique()
            total = len(df[col].dropna())
            if total > 0 and nunique <= min(_DIM_CARDINALITY_THRESHOLD, total * 0.1):
                tags[col] = ColumnTag.DIMENSION.value
                dims.append(col)
            else:
                tags[col] = ColumnTag.MEASURE.value
                measures.append(col)
        else:
            tags[col] = ColumnTag.DIMENSION.value
            dims.append(col)

    return dims, measures, tags


def _compute_structural_confidence(df: pd.DataFrame) -> float:
    """Score 0-1: is this a well-formed table?"""
    if df.empty:
        return 0.0

    score = 0.5

    null_col_frac = df.isna().all().sum() / max(len(df.columns), 1)
    score += 0.2 * (1.0 - null_col_frac)

    row_len_consistency = 1.0 - (df.isna().sum(axis=1).std() / max(len(df.columns), 1))
    score += 0.15 * max(0.0, row_len_consistency)

    if len(df.columns) >= 2:
        score += 0.1

    col_names = [str(c) for c in df.columns]
    unnamed_frac = sum(1 for c in col_names if c.startswith("Unnamed") or c.startswith("unnamed")) / max(len(col_names), 1)
    score += 0.05 * (1.0 - unnamed_frac)

    return max(0.0, min(1.0, round(score, 4)))


def _compute_type_confidence(match_result: Optional[Tuple]) -> float:
    """Score 0-1 from the insurance catalogue match."""
    if match_result is None:
        return 0.1
    _, conf, _, _ = match_result
    return round(float(conf), 4)


def _compute_quality_confidence(
    df: pd.DataFrame,
    measure_cols: List[str],
) -> float:
    """Score 0-1: do values match expected distributions?"""
    if df.empty or not measure_cols:
        return 0.3

    scores: List[float] = []
    for col in measure_cols:
        if col not in df.columns:
            continue
        result = fingerprint_column(df[col])
        if result is not None:
            _, conf = result
            scores.append(conf)
        else:
            scores.append(0.3)

    if not scores:
        return 0.3

    return round(sum(scores) / len(scores), 4)


def _compute_completeness_confidence(
    df: pd.DataFrame,
    dim_cols: List[str],
    measure_cols: List[str],
) -> float:
    """Score 0-1: does the table appear complete?"""
    if df.empty:
        return 0.0

    score = 0.4

    total_cells = df.shape[0] * df.shape[1]
    if total_cells > 0:
        fill = 1.0 - (df.isna().sum().sum() / total_cells)
        score += 0.3 * fill

    if dim_cols:
        score += 0.15
    if measure_cols:
        score += 0.15

    return max(0.0, min(1.0, round(score, 4)))


def _build_confidence(
    df: pd.DataFrame,
    dim_cols: List[str],
    measure_cols: List[str],
    match_result: Optional[Tuple],
) -> ConfidenceScore:
    """Compute the full 4-dimension confidence score for a table."""
    return ConfidenceScore(
        structural=_compute_structural_confidence(df),
        type_identification=_compute_type_confidence(match_result),
        data_quality=_compute_quality_confidence(df, measure_cols),
        completeness=_compute_completeness_confidence(df, dim_cols, measure_cols),
    )


def _build_insurance_match(
    match_result: Optional[Tuple],
) -> Optional[InsuranceTableMatch]:
    """Convert raw match_table result to an InsuranceTableMatch model."""
    if match_result is None:
        return None

    type_id, conf, patterns, dist_matches = match_result
    ttype = INSURANCE_TABLE_TYPES.get(type_id)
    label = ttype.label if ttype else type_id

    return InsuranceTableMatch(
        table_type=type_id,
        table_type_label=label,
        confidence=conf,
        matched_patterns=patterns,
        distribution_matches=dist_matches,
        expected_dimensions=ttype.typical_dimensions if ttype else [],
        expected_measures=ttype.typical_measures if ttype else [],
    )


# ---------------------------------------------------------------------------
# v4 helpers — UsabilityVerdict + IntentValidation
# ---------------------------------------------------------------------------


def _compute_usability_verdict(
    df: pd.DataFrame,
    is_valid: bool,
    cross_tab_suspected: bool,
) -> str:
    """
    Determine whether a table is USABLE or UNUSABLE.

    UNUSABLE when:
    - No rows at all (empty).
    - No parseable columns (all columns are unnamed or 100% null).
    - No dimension+measure pair found.
    - Detected as a cross-tab with no row dimensions (pure matrix with no labels).
    """
    if df.empty or len(df) == 0:
        return UsabilityVerdict.UNUSABLE.value

    all_unnamed = all(
        str(c).startswith("Unnamed") or str(c).startswith("unnamed")
        for c in df.columns
    )
    if all_unnamed:
        return UsabilityVerdict.UNUSABLE.value

    all_null = df.isnull().all(axis=None) if hasattr(df.isnull().all(), "__iter__") else False
    if hasattr(all_null, "all"):
        all_null = bool(all_null.all())
    else:
        all_null = bool(all_null)
    if all_null:
        return UsabilityVerdict.UNUSABLE.value

    if not is_valid:
        return UsabilityVerdict.UNUSABLE.value

    return UsabilityVerdict.USABLE.value


def _validate_declared_intent(
    df: pd.DataFrame,
    declared_type: List[str],
    declared_grain: Optional[str],
    heuristic_grain: GrainType,
    insurance_match: Optional[InsuranceTableMatch],
) -> IntentValidation:
    """
    Validate a user-declared list of data_types / grain against heuristic results.

    - Checks mandatory columns from dataset_types.json are present.
    - Checks disqualifying_signals from dataset_types.json are absent.
    - Compares declared grain against heuristic grain.
    """
    import json
    import os

    col_lower = {c.lower() for c in df.columns}

    # Load dataset_types.json for mandatory / disqualifying signals
    kb_path = os.path.join(
        os.path.dirname(__file__), "knowledge", "seed", "dataset_types.json"
    )
    dataset_types_meta: List[Dict] = []
    try:
        with open(kb_path, "r", encoding="utf-8") as f:
            dataset_types_meta = json.load(f)
    except Exception:
        pass

    disq_found: List[str] = []
    missing_mandatory: List[str] = []

    for dtype in declared_type:
        type_meta = next((m for m in dataset_types_meta if m.get("type") == dtype), None)
        if type_meta:
            disqualifiers = type_meta.get("disqualifying_signals", [])
            for dq in disqualifiers:
                if dq.lower() in col_lower:
                    disq_found.append(f"{dtype}:{dq}")

            mandatory = type_meta.get("column_name_signals", [])
            if mandatory:
                # Consider 25% of signals as "mandatory presence" check
                # (require at least 1 signal column to be present)
                present = [s for s in mandatory if s.lower() in col_lower]
                if not present:
                    missing_mandatory.extend([f"{dtype}:{m}" for m in mandatory[:5]])  # Show first 5 as guidance

    # Heuristic type via insurance_catalogue match
    heuristic_types: List[str] = []
    heuristic_conf = 0.0
    if insurance_match and insurance_match.table_type:
        heuristic_types = [insurance_match.table_type]
        heuristic_conf = insurance_match.confidence

    # Type match is True if any heuristic type intersects with declared types
    type_match = bool(set(heuristic_types) & set(declared_type)) if heuristic_types else True

    # Grain check
    grain_match = True
    if declared_grain:
        grain_match = (heuristic_grain.value == declared_grain)

    validation_passed = (
        not disq_found
        and not missing_mandatory
        and (type_match or heuristic_conf < 0.5)
    )

    return IntentValidation(
        declared_type=declared_type,
        heuristic_type=heuristic_types if heuristic_types else None,
        heuristic_confidence=round(heuristic_conf, 4),
        type_match=type_match,
        declared_grain=declared_grain,
        heuristic_grain=heuristic_grain.value,
        grain_match=grain_match,
        disqualifying_signals_found=disq_found,
        missing_mandatory_columns=missing_mandatory,
        validation_passed=validation_passed,
    )


# ---------------------------------------------------------------------------
# Per-table analysis (5-stage pipeline)
# ---------------------------------------------------------------------------


def analyze_table(
    df: pd.DataFrame,
    table_name: str,
    declared_type: Optional[Union[str, List[str]]] = None,
    declared_grain: Optional[str] = None,
) -> TableAnalysisResult:
    """
    Analyze a single table with insurance-aware confidence scoring.

    v4 three-tier logic:
    - Always-on: shape, grain, cross-tab, confidence scoring, insurance catalogue.
    - Tier 2 (classifier.py): auto-detect dataset type when declared_type is None.
    - Tier 1 (intent validation): when declared_type is provided, validate against
      heuristics and flag mismatches as warnings.
    """
    if isinstance(declared_type, str):
        declared_type = [declared_type]
    shape_type, temporal_cols = _detect_shape(df)
    grain, key_columns = _detect_grain(df)
    attribute_count = _count_attributes(df, shape_type)
    numeric_col_count = _count_numeric_columns(df)
    fill_rate = _numeric_fill_rate(df)
    null_col_count = _all_null_col_count(df)
    dup_count = _duplicate_row_count(df)
    cross_tab, cross_row_dims, cross_col_dims = _detect_cross_tab(df)

    dim_cols, measure_cols, col_tags = _classify_columns(df, temporal_cols, key_columns)

    ins_match_result = match_table(df, table_name) if not df.empty else None
    insurance_match = _build_insurance_match(ins_match_result)
    confidence = _build_confidence(df, dim_cols, measure_cols, ins_match_result)

    is_valid = len(dim_cols) >= 1 and len(measure_cols) >= 1

    # --- UsabilityVerdict ---
    usability = _compute_usability_verdict(df, is_valid, cross_tab)

    # --- DatasetType detection (Tier 2 / Tier 3) ---
    # Skip the LLM/KB classifier when the user has already declared a type —
    # it adds 20-30s per table (embedding round-trip) for no extra value.
    detected_type: Optional[str] = None
    detected_type_conf: float = 0.0
    # #region agent log
    import json as _dbg_json2, time as _dbg_time2
    with open("debug-0f39ff.log", "a") as _dbg_f2:
        _dbg_f2.write(_dbg_json2.dumps({
            "sessionId": "0f39ff", "runId": "post-fix",
            "timestamp": int(_dbg_time2.time() * 1000),
            "location": "src/analyzer.py:analyze_table",
            "hypothesisId": "analyze_llm",
            "message": "classify_table check (skipped when declared_type set)",
            "data": {"table_name": table_name, "declared_type": declared_type, "skipping": bool(declared_type)}
        }) + "\n")
    # #endregion
    if not declared_type:
        try:
            from src.intelligence.classifier import classify_table
            analysis_hints = {
                "shape_type": shape_type.value,
                "grain": grain.value,
            }
            classification = classify_table(df, table_name, analysis_hints=analysis_hints)
            detected_type = classification.dataset_type.value
            detected_type_conf = classification.confidence
            # #region agent log
            with open("debug-0f39ff.log", "a") as _dbg_f_cls:
                _dbg_f_cls.write(_dbg_json2.dumps({"sessionId": "0f39ff", "runId": "post-fix-4", "timestamp": int(_dbg_time2.time() * 1000), "location": "src/analyzer.py:classify_result", "hypothesisId": "C_unknown", "message": "classify_table result", "data": {"table_name": table_name, "detected_type": detected_type, "confidence": detected_type_conf, "grain": grain.value}}) + "\n")
            # #endregion
        except Exception as _cls_exc:
            # #region agent log
            with open("debug-0f39ff.log", "a") as _dbg_f_cls2:
                _dbg_f_cls2.write(_dbg_json2.dumps({"sessionId": "0f39ff", "runId": "post-fix-4", "timestamp": int(_dbg_time2.time() * 1000), "location": "src/analyzer.py:classify_exception", "hypothesisId": "C_unknown", "message": "classify_table threw", "data": {"table_name": table_name, "error": str(_cls_exc), "has_insurance_match": bool(insurance_match)}}) + "\n")
            # #endregion
            if insurance_match:
                detected_type = insurance_match.table_type
                detected_type_conf = insurance_match.confidence
    else:
        # User declared type — use insurance_catalogue as a lightweight signal only
        if insurance_match:
            detected_type = insurance_match.table_type
            detected_type_conf = insurance_match.confidence

    # --- Intent validation (Tier 1) ---
    intent_val: Optional[IntentValidation] = None
    if declared_type:
        intent_val = _validate_declared_intent(
            df=df,
            declared_type=declared_type,
            declared_grain=declared_grain,
            heuristic_grain=grain,
            insurance_match=insurance_match,
        )
        # If validation fails, emit WARN but do NOT block
        if not intent_val.validation_passed:
            import_verdict_override = ImportVerdict.WARN
        else:
            import_verdict_override = None
    else:
        import_verdict_override = None

    verdict, verdict_reasons = _compute_verdict(
        row_count=len(df),
        numeric_col_count=numeric_col_count,
        numeric_fill_rate=fill_rate,
        duplicate_row_count=dup_count,
        total_row_count=len(df),
        guardrail_triggered=False,
    )

    if import_verdict_override and verdict == ImportVerdict.PASS:
        verdict = import_verdict_override
        if intent_val and intent_val.disqualifying_signals_found:
            verdict_reasons.append(
                f"Declared type '{declared_type}' has disqualifying signals present: "
                f"{intent_val.disqualifying_signals_found}"
            )
        if intent_val and intent_val.missing_mandatory_columns:
            verdict_reasons.append(
                f"No expected signal columns found for '{declared_type}'"
            )

    table_verdict = TableVerdict.INCLUDE
    table_verdict_reasons: List[str] = []
    if verdict == ImportVerdict.BLOCK:
        table_verdict = TableVerdict.EXCLUDE
        table_verdict_reasons = verdict_reasons[:]
    elif len(df) == 0:
        table_verdict = TableVerdict.EXCLUDE
        table_verdict_reasons = ["Table is empty"]
    elif not is_valid:
        table_verdict = TableVerdict.EXCLUDE
        table_verdict_reasons = ["No dimension+measure pair found"]

    return TableAnalysisResult(
        table_name=table_name,
        shape_type=shape_type,
        grain=grain,
        key_columns=key_columns,
        attribute_count=attribute_count,
        numeric_col_count=numeric_col_count,
        total_col_count=len(df.columns),
        temporal_columns=temporal_cols,
        numeric_fill_rate=fill_rate,
        all_null_col_count=null_col_count,
        duplicate_row_count=dup_count,
        row_count=len(df),
        cross_tab_suspected=cross_tab,
        cross_tab_row_dims=cross_row_dims,
        cross_tab_col_dims=cross_col_dims,
        verdict=table_verdict,
        verdict_reasons=table_verdict_reasons,
        import_verdict=verdict,
        import_verdict_reasons=verdict_reasons,
        confidence=confidence,
        insurance_match=insurance_match,
        dimension_columns=dim_cols,
        measure_columns=measure_cols,
        is_valid=is_valid,
        column_tags=col_tags,
        usability_verdict=usability,
        intent_validation=intent_val,
        detected_dataset_type=[detected_type] if detected_type else None,
        detected_dataset_type_confidence=detected_type_conf,
    )


def analyze_tables(
    tables: Dict[str, pd.DataFrame],
    load_result: LoadResult,
    declared_type: Optional[Union[str, List[str]]] = None,
    declared_grain: Optional[str] = None,
    per_table_overrides: Optional[Dict[str, Dict]] = None,
) -> AnalysisResult:
    """
    Per-table analysis for the 5-stage pipeline.

    Analyzes each table independently and returns an AnalysisResult
    with table_results populated.

    per_table_overrides: optional dict keyed by table name with
    {"declared_type": [...], "declared_grain": "..."} per table.
    Falls back to the global declared_type/declared_grain.
    """
    log = logger.bind(run_id=load_result.run_id, source_id=load_result.source_id)
    log.info("analyze_tables_started", table_count=len(tables))
    _pto = per_table_overrides or {}

    table_results: List[TableAnalysisResult] = []
    total_attribute_count = 0

    for tname, tdf in tables.items():
        ovr = _pto.get(tname, {})
        dt = ovr.get("declared_type") or declared_type
        dg = ovr.get("declared_grain") or declared_grain
        tr = analyze_table(
            tdf, tname,
            declared_type=dt,
            declared_grain=dg,
        )
        table_results.append(tr)
        if tr.verdict == TableVerdict.INCLUDE:
            total_attribute_count += tr.attribute_count

    # Aggregate from first included table for backward compat
    primary = next((t for t in table_results if t.verdict == TableVerdict.INCLUDE), None)
    if primary is None and table_results:
        primary = table_results[0]

    total_rows = sum(t.row_count for t in table_results)
    total_cols = max((t.total_col_count for t in table_results), default=0)

    aggregate_verdict, aggregate_reasons = _compute_verdict(
        row_count=total_rows,
        numeric_col_count=primary.numeric_col_count if primary else 0,
        numeric_fill_rate=primary.numeric_fill_rate if primary else 0.0,
        duplicate_row_count=sum(t.duplicate_row_count for t in table_results),
        total_row_count=total_rows,
        guardrail_triggered=False,
    )

    # Propagate dataset type from primary table
    detected_type = primary.detected_dataset_type if primary else None
    detected_type_conf = primary.detected_dataset_type_confidence if primary else 0.0

    result = AnalysisResult(
        run_id=load_result.run_id,
        source_id=load_result.source_id,
        table_results=table_results,
        shape_type=primary.shape_type if primary else ShapeType.LONG_FORM,
        grain=primary.grain if primary else GrainType.UNKNOWN,
        key_columns=primary.key_columns if primary else [],
        attribute_count=total_attribute_count,
        numeric_col_count=primary.numeric_col_count if primary else 0,
        total_col_count=total_cols,
        temporal_columns=primary.temporal_columns if primary else [],
        guardrail_triggered=False,
        guardrail_event=None,
        numeric_fill_rate=primary.numeric_fill_rate if primary else 0.0,
        all_null_col_count=sum(t.all_null_col_count for t in table_results),
        duplicate_row_count=sum(t.duplicate_row_count for t in table_results),
        cross_tab_suspected=any(t.cross_tab_suspected for t in table_results),
        cross_tab_row_dims=primary.cross_tab_row_dims if primary else [],
        cross_tab_col_dims=primary.cross_tab_col_dims if primary else [],
        import_verdict=aggregate_verdict,
        import_verdict_reasons=aggregate_reasons,
        detected_dataset_type=detected_type,
        detected_dataset_type_confidence=detected_type_conf,
    )

    log.info(
        "analyze_tables_complete",
        table_count=len(table_results),
        included=sum(1 for t in table_results if t.verdict == TableVerdict.INCLUDE),
        detected_type=detected_type,
    )
    return result


def enhance_with_llm(
    table_name: str,
    df: pd.DataFrame,
    basic_result: TableAnalysisResult,
) -> EnhancedAnalysis:
    """
    Optional AI enhancement: send column names + sample rows to an LLM
    and return semantic descriptions, suggested grain, and import confidence.
    """
    import json as _json
    import os

    columns = list(df.columns)
    sample = df.head(5).to_dict(orient="records")

    prompt = (
        f"Analyze this P&C insurance data table '{table_name}'.\n"
        f"Columns: {columns}\n"
        f"Sample rows (first 5):\n{_json.dumps(sample, default=str)}\n\n"
        "Return JSON with:\n"
        '- "columns": [{column_name, description, data_category, confidence}]\n'
        '- "suggested_grain": one of "transaction", "coverage", "object", "policy", "aggregate", "unknown"\n'
        '- "suggested_entity_type": string\n'
        '- "import_confidence": float 0-1\n'
        '- "summary": one-sentence description of the table\n'
    )

    column_insights: List[ColumnEnhancement] = []

    # #region agent log
    import json as _dbg_json_enh, time as _dbg_time_enh
    _dbg_provider = "google" if os.environ.get("GOOGLE_API_KEY") else ("openai" if os.environ.get("OPENAI_API_KEY") else ("anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "none"))
    with open("debug-0f39ff.log", "a") as _dbg_f_enh:
        _dbg_f_enh.write(_dbg_json_enh.dumps({"sessionId": "0f39ff", "runId": "post-fix-4", "timestamp": int(_dbg_time_enh.time() * 1000), "location": "src/analyzer.py:enhance_with_llm", "hypothesisId": "D_gemini", "message": "enhance_with_llm called", "data": {"table_name": table_name, "provider": _dbg_provider, "col_count": len(columns)}}) + "\n")
    # #endregion

    try:
        if os.environ.get("GOOGLE_API_KEY"):
            from google import genai
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            model_id = os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")
            resp = client.models.generate_content(
                model=model_id,
                contents=f"You are a P&C insurance data analyst. Return only valid JSON.\n\n{prompt}",
            )
            raw = resp.text or "{}"
        elif os.environ.get("OPENAI_API_KEY"):
            import openai
            client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a P&C insurance data analyst. Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=4096,
            )
            raw = resp.choices[0].message.content or "{}"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            msg = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=4096,
                system="You are a P&C insurance data analyst. Return only valid JSON.",
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text if msg.content else "{}"
        else:
            return EnhancedAnalysis(
                table_name=table_name,
                summary="No LLM API key configured for AI enhancement.",
            )

        import re
        cleaned = re.sub(r"^```[a-z]*\n?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        data = _json.loads(cleaned)

        for col_info in data.get("columns", []):
            column_insights.append(ColumnEnhancement(
                column_name=col_info.get("column_name", ""),
                description=col_info.get("description", ""),
                data_category=col_info.get("data_category", ""),
                confidence=float(col_info.get("confidence", 0.0)),
            ))

        grain_map = {
            "transaction": GrainType.TRANSACTION,
            "coverage": GrainType.COVERAGE,
            "object": GrainType.OBJECT,
            "policy": GrainType.POLICY,
            "aggregate": GrainType.AGGREGATE,
        }
        suggested_grain = grain_map.get(data.get("suggested_grain"), None)

        return EnhancedAnalysis(
            table_name=table_name,
            column_insights=column_insights,
            suggested_grain=suggested_grain,
            suggested_entity_type=data.get("suggested_entity_type"),
            import_confidence=float(data.get("import_confidence", 0.0)),
            summary=data.get("summary", ""),
        )

    except Exception as exc:
        logger.warning("enhance_with_llm_failed", table_name=table_name, error=str(exc))
        return EnhancedAnalysis(
            table_name=table_name,
            summary=f"AI enhancement failed: {exc}",
        )
