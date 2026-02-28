"""
Pydantic v2 contracts for the P&C Insurance Data Pipeline.

All inter-stage data transfer objects live here. Each stage receives and returns
typed contracts — no dict-passing between stages.

Assumptions:
- run_id is a UUID string (str, not uuid.UUID) for JSON-serialization simplicity.
- timestamps are ISO-8601 strings; callers use datetime.utcnow().isoformat().
- LLM confidence scores are floats in [0.0, 1.0].
- guardrail threshold (>100 distinct attributes) is enforced in analyzer.py, not here.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SourceType(str, Enum):
    CSV = "csv"
    EXCEL = "excel"
    SNOWFLAKE = "snowflake"
    DATABRICKS = "databricks"


class ShapeType(str, Enum):
    LONG_FORM = "long_form"
    WIDE_PIVOTED = "wide_pivoted"


class GrainType(str, Enum):
    TRANSACTION = "transaction"
    COVERAGE = "coverage"
    OBJECT = "object"
    POLICY = "policy"
    AGGREGATE = "aggregate"
    UNKNOWN = "unknown"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    ERROR = "error"
    PAUSED = "paused"  # guardrail hold


class GuardrailAction(str, Enum):
    OK = "OK"
    STOP = "STOP"


class TableVerdict(str, Enum):
    INCLUDE = "include"
    EXCLUDE = "exclude"


# ---------------------------------------------------------------------------
# Stage 1 — LOAD
# ---------------------------------------------------------------------------


class LoadConfig(BaseModel):
    """Input configuration for the loader stage."""

    source_type: SourceType
    # File-based sources: local path or cloud URI
    file_path: Optional[str] = None
    # Warehouse sources: connection DSN / account info lives in env vars;
    # only the logical table reference is passed here.
    database: Optional[str] = None
    schema_name: Optional[str] = None
    table_name: Optional[str] = None
    # Optional sheet name for Excel; defaults to first sheet.
    sheet_name: Optional[str] = None
    # Destination raw-landing schema (defaults to "raw_landing")
    target_schema: str = "raw_landing"
    # Destination table name; derived from source name if omitted.
    target_table: Optional[str] = None

    # v4 extensions — intent / classification hints
    # When None the pipeline auto-detects via classifier.py.
    # DatasetType is defined later in this file; we use a forward ref string here
    # so that LoadConfig doesn't depend on DatasetType's position.
    data_type: Optional[str] = None          # DatasetType value, e.g. "premium_listing"
    grain: Optional[str] = None             # GrainType value, e.g. "policy"
    sheet_mode: Literal["single_sheet", "multi_sheet", "auto"] = "auto"
    # Auto-set True by loader when only 1 table/sheet is detected.
    # User can override via request payload.
    allow_skip_modelling: bool = False

    @model_validator(mode="after")
    def _require_path_or_table(self) -> "LoadConfig":
        file_types = {SourceType.CSV, SourceType.EXCEL}
        if self.source_type in file_types and not self.file_path:
            raise ValueError("file_path required for csv/excel sources")
        warehouse_types = {SourceType.SNOWFLAKE, SourceType.DATABRICKS}
        if self.source_type in warehouse_types and not (self.database and self.table_name):
            raise ValueError("database + table_name required for warehouse sources")
        return self


class ColumnTag(str, Enum):
    """Role of a column within a table."""
    DIMENSION = "dimension"
    MEASURE = "measure"
    TEMPORAL = "temporal"
    KEY = "key"
    UNKNOWN = "unknown"


class DataRegion(BaseModel):
    """A rectangular data region detected on a single Excel sheet."""

    region_id: str
    sheet_name: str
    start_row: int = Field(0, ge=0)
    start_col: int = Field(0, ge=0)
    end_row: int = Field(0, ge=0)
    end_col: int = Field(0, ge=0)
    header_row: int = Field(0, ge=0)
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    column_names: List[str] = Field(default_factory=list)
    has_multi_level_header: bool = False
    has_title_block: bool = False
    has_footnotes: bool = False
    has_total_rows: bool = False
    title_rows_trimmed: int = Field(0, ge=0)
    footnote_rows_trimmed: int = Field(0, ge=0)
    # The boundaries that produced this region, if validation was used.
    # Typed as Any to avoid circular imports, but typically List[BoundaryDecision]
    boundary_decisions: List[Any] = Field(default_factory=list)


class TableLoadMeta(BaseModel):
    """Metadata for a single loaded table/sheet."""

    table_name: str
    sheet_name: Optional[str] = None
    region_id: Optional[str] = None
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    column_names: List[str] = Field(default_factory=list)
    dtypes: Dict[str, str] = Field(default_factory=dict)
    region: Optional[DataRegion] = None


class SheetLoadResult(BaseModel):
    """Per-sheet load results including detected data regions."""

    sheet_name: str
    regions: List[DataRegion] = Field(default_factory=list)
    tables: Dict[str, TableLoadMeta] = Field(default_factory=dict)
    is_hidden: bool = False
    raw_row_count: int = Field(0, ge=0)
    raw_col_count: int = Field(0, ge=0)


class LoadResult(BaseModel):
    """Output contract from Stage 1 — LOAD."""

    source_id: str = Field(..., description="UUID identifying this load job")
    run_id: str = Field(..., description="UUID for the full pipeline run")
    source_type: SourceType
    row_count: int = Field(..., ge=0)
    col_count: int = Field(..., ge=0)
    # Where the raw data landed in the warehouse
    schema_name: str
    table_name: str
    column_names: List[str] = Field(default_factory=list)
    # Per-table metadata (multi-sheet Excel or single-table CSV)
    tables: List[TableLoadMeta] = Field(default_factory=list)
    # Per-sheet results with region detection (Excel files)
    sheets: List[SheetLoadResult] = Field(default_factory=list)
    load_timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source-specific metadata: file size, warehouse query id, etc.",
    )


# ---------------------------------------------------------------------------
# Stage 2 — ANALYZE IMPORT
# ---------------------------------------------------------------------------


class GuardrailEvent(BaseModel):
    """Emitted when the attribute count exceeds the safety threshold."""

    event: str = "guardrail_triggered"
    attribute_count: int
    action_required: str = "user_confirm"
    options: List[str] = Field(default_factory=lambda: ["OK", "STOP"])


class ImportVerdict(str, Enum):
    PASS = "pass"
    WARN = "warn"
    BLOCK = "block"


class ConfidenceScore(BaseModel):
    """Multi-dimensional confidence assessment for a detected table."""

    structural: float = Field(0.0, ge=0.0, le=1.0,
        description="Well-formed table? Consistent columns, valid header, no merged-cell chaos")
    type_identification: float = Field(0.0, ge=0.0, le=1.0,
        description="How well does it match a known insurance table type from the catalogue?")
    data_quality: float = Field(0.0, ge=0.0, le=1.0,
        description="Do values match expected distributions for the identified type?")
    completeness: float = Field(0.0, ge=0.0, le=1.0,
        description="Does the table appear complete? No truncated rows, expected dimensions present")
    composite: float = Field(0.0, ge=0.0, le=1.0,
        description="Weighted average: 0.3*structural + 0.3*type_id + 0.2*quality + 0.2*completeness")

    @model_validator(mode="after")
    def _compute_composite(self) -> "ConfidenceScore":
        self.composite = round(
            0.3 * self.structural
            + 0.3 * self.type_identification
            + 0.2 * self.data_quality
            + 0.2 * self.completeness,
            4,
        )
        return self


class InsuranceTableMatch(BaseModel):
    """Result of matching a table against the insurance data catalogue."""

    table_type: str = Field("", description="e.g. 'rating_factor_territory', 'loss_triangle'")
    table_type_label: str = Field("", description="Human-readable label, e.g. 'Territory Factor Table'")
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    matched_patterns: List[str] = Field(default_factory=list,
        description="Which column/structural patterns matched")
    distribution_matches: Dict[str, str] = Field(default_factory=dict,
        description="column_name -> distribution profile name that matched")
    expected_dimensions: List[str] = Field(default_factory=list)
    expected_measures: List[str] = Field(default_factory=list)


class UsabilityVerdict(str, Enum):
    """Whether a table can proceed through the standard pipeline."""
    USABLE = "usable"
    UNUSABLE = "unusable"   # merged cells, multi-header, no dimension+measure pair


class IntentValidation(BaseModel):
    """Result of validating user-declared intent against heuristic analysis."""

    declared_type: List[str] = Field(default_factory=list)  # DatasetType values declared by user
    heuristic_type: Optional[List[str]] = None              # from classifier.py
    heuristic_confidence: float = Field(0.0, ge=0.0, le=1.0)
    type_match: bool = False                                # any intersection between declared and heuristic
    declared_grain: Optional[str] = None
    heuristic_grain: str = "unknown"                        # from _detect_grain
    grain_match: bool = False
    disqualifying_signals_found: List[str] = Field(default_factory=list)
    missing_mandatory_columns: List[str] = Field(default_factory=list)
    validation_passed: bool = False


class TableAnalysisResult(BaseModel):
    """Per-table analysis result from Stage 2."""

    table_name: str
    shape_type: ShapeType = ShapeType.LONG_FORM
    grain: GrainType = GrainType.UNKNOWN
    key_columns: List[str] = Field(default_factory=list)
    attribute_count: int = Field(0, ge=0)
    numeric_col_count: int = Field(0, ge=0)
    total_col_count: int = Field(0, ge=0)
    temporal_columns: List[str] = Field(default_factory=list)
    numeric_fill_rate: float = Field(0.0, ge=0.0, le=1.0)
    all_null_col_count: int = Field(0, ge=0)
    duplicate_row_count: int = Field(0, ge=0)
    row_count: int = Field(0, ge=0)
    cross_tab_suspected: bool = False
    cross_tab_row_dims: List[str] = Field(default_factory=list)
    cross_tab_col_dims: List[str] = Field(default_factory=list)
    verdict: TableVerdict = TableVerdict.INCLUDE
    verdict_reasons: List[str] = Field(default_factory=list)
    import_verdict: ImportVerdict = ImportVerdict.PASS
    import_verdict_reasons: List[str] = Field(default_factory=list)
    ai_description: Optional[str] = None
    # New: confidence scoring
    confidence: Optional[ConfidenceScore] = None
    # New: insurance catalogue match
    insurance_match: Optional[InsuranceTableMatch] = None
    # New: validated dimension and measure columns
    dimension_columns: List[str] = Field(default_factory=list)
    measure_columns: List[str] = Field(default_factory=list)
    # New: a table is valid if it has >= 1 dimension AND >= 1 measure
    is_valid: bool = True
    # New: per-column tags
    column_tags: Dict[str, str] = Field(default_factory=dict,
        description="column_name -> ColumnTag value")
    # v4: usability verdict and intent validation
    usability_verdict: str = UsabilityVerdict.USABLE.value
    intent_validation: Optional[IntentValidation] = None
    # v4: dataset type classification from classifier.py
    detected_dataset_type: Optional[List[str]] = None
    detected_dataset_type_confidence: float = Field(0.0, ge=0.0, le=1.0)


class ColumnEnhancement(BaseModel):
    """LLM-generated insight for a single column."""

    column_name: str
    description: str = ""
    data_category: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class EnhancedAnalysis(BaseModel):
    """LLM overlay from the optional 'Enhance with AI' button in Stage 2."""

    table_name: str
    column_insights: List[ColumnEnhancement] = Field(default_factory=list)
    suggested_grain: Optional[GrainType] = None
    suggested_entity_type: Optional[str] = None
    import_confidence: float = Field(0.0, ge=0.0, le=1.0)
    summary: str = ""


# ---------------------------------------------------------------------------
# LLM Architect — AI-generated data cleaning
# ---------------------------------------------------------------------------


class ArchitectCodeGenResult(BaseModel):
    """Output from the LLM Architect code generation."""

    table_name: str
    classification: str = "data"  # "data" | "metadata"
    reasoning: str = ""
    generated_code: str = ""
    delimiter: Optional[str] = None
    explanation: str = ""
    prompt_text: str = ""
    model_id: str = "gemini-2.5-flash"
    prompt_tokens: int = Field(0, ge=0)
    completion_tokens: int = Field(0, ge=0)
    attempt_number: int = Field(1, ge=1)


class ArchitectValidationCheck(BaseModel):
    """A single validation check result."""

    name: str
    passed: bool
    message: str
    severity: str = "error"  # "error" | "warning"


class ArchitectValidationResult(BaseModel):
    """Validation after executing architect-generated code."""

    passed: bool
    checks: List[ArchitectValidationCheck] = Field(default_factory=list)
    row_count_before: int = Field(0, ge=0)
    row_count_after: int = Field(0, ge=0)
    col_count_before: int = Field(0, ge=0)
    col_count_after: int = Field(0, ge=0)
    columns_after: List[str] = Field(default_factory=list)
    dtypes_after: Dict[str, str] = Field(default_factory=dict)


class ArchitectResult(BaseModel):
    """Full result from the LLM Architect flow."""

    table_name: str
    code_gen: ArchitectCodeGenResult
    validation: Optional[ArchitectValidationResult] = None
    approved: bool = False
    executed: bool = False
    error_message: Optional[str] = None


class AnalysisResult(BaseModel):
    """Output contract from Stage 2 — ANALYZE IMPORT."""

    run_id: str
    source_id: str
    # Per-table analysis results
    table_results: List[TableAnalysisResult] = Field(default_factory=list)
    # Backward-compat aggregate fields (from first/primary table)
    shape_type: ShapeType = ShapeType.LONG_FORM
    grain: GrainType = GrainType.UNKNOWN
    key_columns: List[str] = Field(default_factory=list)
    attribute_count: int = Field(0, ge=0)
    numeric_col_count: int = Field(0, ge=0)
    total_col_count: int = Field(0, ge=0)
    temporal_columns: List[str] = Field(default_factory=list)
    guardrail_triggered: bool = False
    guardrail_event: Optional[GuardrailEvent] = None
    guardrail_resolution: Optional[GuardrailAction] = None
    numeric_fill_rate: float = Field(0.0, ge=0.0, le=1.0,
        description="Fraction of numeric cells that are non-null (0–1)")
    all_null_col_count: int = Field(0, ge=0,
        description="Number of columns that are 100% null")
    duplicate_row_count: int = Field(0, ge=0,
        description="Number of exact duplicate rows detected")
    cross_tab_suspected: bool = False
    cross_tab_row_dims: List[str] = Field(default_factory=list,
        description="Candidate row-dimension columns in a cross-tab")
    cross_tab_col_dims: List[str] = Field(default_factory=list,
        description="Candidate column-dimension columns in a cross-tab")
    import_verdict: ImportVerdict = ImportVerdict.PASS
    import_verdict_reasons: List[str] = Field(default_factory=list)
    # v4: dataset type detected / validated across the run
    detected_dataset_type: Optional[List[str]] = None
    detected_dataset_type_confidence: float = Field(0.0, ge=0.0, le=1.0)


class GuardrailResponse(BaseModel):
    """UI → pipeline response to a guardrail event."""

    run_id: str
    action: GuardrailAction


# ---------------------------------------------------------------------------
# Stage 3 — DATA CLEANSE
# ---------------------------------------------------------------------------


class AttributeMapping(BaseModel):
    """Single LLM-produced mapping for one raw attribute name."""

    raw: str
    standard: str  # canonical term or "UNMAPPED"
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("confidence")
    @classmethod
    def _round_confidence(cls, v: float) -> float:
        return round(v, 4)


class CleansePhaseAResult(BaseModel):
    """Output of Phase A (deterministic reshape)."""

    run_id: str
    source_id: str
    # Intermediate staging table location
    staging_schema: str = "staging"
    staging_table: str
    row_count_in: int = Field(..., ge=0)
    row_count_out: int = Field(..., ge=0)
    # Cols dropped because 100% null
    null_cols_dropped: List[str] = Field(default_factory=list)
    # Rows dropped as exact duplicates
    duplicate_rows_dropped: int = Field(0, ge=0)
    was_pivoted: bool = False  # True if a melt was applied


class CleanseResult(BaseModel):
    """Output contract from Stage 3 — DATA CLEANSE (both phases)."""

    run_id: str
    source_id: str
    phase_a: CleansePhaseAResult
    attribute_mappings: List[AttributeMapping] = Field(default_factory=list)
    unmapped_attributes: List[str] = Field(default_factory=list)
    # Final output location
    cleansed_schema: str = "cleansed"
    cleansed_table: str
    row_count_final: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _derive_unmapped(self) -> "CleanseResult":
        """Keep unmapped_attributes in sync with attribute_mappings."""
        if self.attribute_mappings and not self.unmapped_attributes:
            self.unmapped_attributes = [
                m.raw for m in self.attribute_mappings if m.standard == "UNMAPPED"
            ]
        return self


class CleanseTableResult(BaseModel):
    """Cleanse stats for a single table (new 5-stage pipeline)."""

    table_name: str
    row_count_in: int = Field(0, ge=0)
    row_count_out: int = Field(0, ge=0)
    null_cols_dropped: List[str] = Field(default_factory=list)
    duplicate_rows_dropped: int = Field(0, ge=0)
    type_coercions: Dict[str, str] = Field(default_factory=dict)


class CleanseFix(BaseModel):
    """A single proposed fix from the non-destructive cleanse scan."""

    fix_id: str
    fix_type: str = Field(..., description=(
        "One of: drop_null_col, drop_duplicate_rows, normalize_whitespace, "
        "type_coercion, remove_title_rows, remove_footnotes, "
        "remove_total_rows, flag_outlier, standardize_nulls"))
    description: str = ""
    affected_rows: int = Field(0, ge=0)
    affected_columns: List[str] = Field(default_factory=list)
    severity: str = Field("info", description="info | warning | critical")
    auto_approved: bool = False
    details: Dict[str, Any] = Field(default_factory=dict,
        description="Fix-type-specific details (e.g., target dtype for coercion)")


class CleanseProposal(BaseModel):
    """Non-destructive cleanse scan result for one table."""

    table_name: str
    proposed_fixes: List[CleanseFix] = Field(default_factory=list)
    total_issues: int = Field(0, ge=0)
    critical_count: int = Field(0, ge=0)
    warning_count: int = Field(0, ge=0)
    info_count: int = Field(0, ge=0)


# ---------------------------------------------------------------------------
# Stage 4 — MERGE / RESHAPE & VALIDATE
# ---------------------------------------------------------------------------


class TableStructure(BaseModel):
    """Detected structure of a single table for merge planning."""

    table_name: str
    key_columns: List[str] = Field(default_factory=list)
    attribute_columns: List[str] = Field(default_factory=list)
    value_columns: List[str] = Field(default_factory=list)
    temporal_columns: List[str] = Field(default_factory=list)
    shape_type: ShapeType = ShapeType.LONG_FORM
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)


class TableReshapePlan(BaseModel):
    """How one table will be reshaped before merge."""

    table_name: str
    needs_melt: bool = False
    id_vars: List[str] = Field(default_factory=list)
    value_vars: List[str] = Field(default_factory=list)
    target_columns: List[str] = Field(default_factory=list)
    row_count: int = Field(0, ge=0)


class ConsistencyIssue(BaseModel):
    """An inter-table consistency issue found during reshape validation."""

    issue_id: str
    description: str
    tables_involved: List[str] = Field(default_factory=list)
    measure_name: str = ""
    severity: str = Field("warning", description="info | warning | critical")


class MergeProposal(BaseModel):
    """Proposed reshape / validate strategy (no cross-table merge)."""

    run_id: str
    source_id: str
    table_plans: List[TableReshapePlan] = Field(default_factory=list)
    target_schema: List[str] = Field(default_factory=list)
    consistency_issues: List[ConsistencyIssue] = Field(default_factory=list)
    rationale: str = ""


class MergeResult(BaseModel):
    """Output contract from Stage 4 — RESHAPE & VALIDATE (tables stay separate)."""

    run_id: str
    source_id: str
    tables_reshaped: int = Field(0, ge=0)
    rows_per_table: Dict[str, int] = Field(default_factory=dict)
    column_tags_per_table: Dict[str, Dict[str, str]] = Field(default_factory=dict,
        description="table_name -> {col_name: ColumnTag value}")
    consistency_issues: List[ConsistencyIssue] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3 (v4) — MODELLING (cross-table joins)
# ---------------------------------------------------------------------------


class JoinSuggestion(BaseModel):
    """A suggested cross-table join detected by the modeller."""

    left_table: str
    right_table: str
    left_key: str
    right_key: str
    join_type: str = "left"         # left | inner | outer
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: str = "exact_match"     # "exact_match" | "role_match" | "attributional" | "llm"
    risk_flag: Optional[str] = None # None | "high_cardinality" | "cartesian_risk"


class ModellingProposal(BaseModel):
    """Auto-suggested joins for user confirmation."""

    run_id: str
    source_id: str
    join_suggestions: List[JoinSuggestion] = Field(default_factory=list)
    rationale: str = ""


class ModellingResult(BaseModel):
    """Output contract from Stage 3 — MODELLING."""

    run_id: str
    source_id: str
    joins_applied: List[JoinSuggestion] = Field(default_factory=list)
    merged_table_name: str = ""
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    row_count_before_join: int = Field(0, ge=0)
    skipped: bool = False           # True when allow_skip_modelling was set


# ---------------------------------------------------------------------------
# Stage 5 (v4) — IMPROVE (tiered column mapping + enrichment)
# ---------------------------------------------------------------------------


class ImproveColumnResult(BaseModel):
    """Improve-stage mapping result for a single column."""

    raw_name: str
    standard_role: str = "UNMAPPED"
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    mapping_pass: str = "heuristic"  # "heuristic" | "kb" | "llm" | "unresolved"
    llm_fallback_used: bool = False
    human_approved: bool = False


class ImproveResult(BaseModel):
    """Output contract from Stage 5 — IMPROVE."""

    run_id: str
    source_id: str
    table_name: str = ""
    column_results: List[ImproveColumnResult] = Field(default_factory=list)
    mapping_complete: bool = True       # False when LLM was unavailable
    partial_mapping: bool = False       # True when some LOW-tier columns remain
    llm_fallback_used: bool = False
    kpi_coverage_report: Optional[Any] = None   # KPICoverageReport
    anomalies_detected: int = Field(0, ge=0)
    derived_metrics: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 5 — OUTPUT
# ---------------------------------------------------------------------------


class TableOutputResult(BaseModel):
    """Output metadata for a single table delivered by the pipeline."""

    table_name: str
    insurance_type: Optional[str] = None
    insurance_type_label: Optional[str] = None
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    dimension_columns: List[str] = Field(default_factory=list)
    measure_columns: List[str] = Field(default_factory=list)
    confidence: Optional[ConfidenceScore] = None
    destination: str = "local_sqlite"
    column_tags: Dict[str, str] = Field(default_factory=dict)


class PipelineManifest(BaseModel):
    """Summary document cataloguing all tables produced by a pipeline run."""

    run_id: str
    tables: List[TableOutputResult] = Field(default_factory=list)
    total_tables: int = Field(0, ge=0)
    total_rows: int = Field(0, ge=0)
    created_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
    source_file: Optional[str] = None
    source_type: Optional[str] = None

    @model_validator(mode="after")
    def _derive_totals(self) -> "PipelineManifest":
        self.total_tables = len(self.tables)
        self.total_rows = sum(t.row_count for t in self.tables)
        return self


class OutputResult(BaseModel):
    """Output contract from Stage 5 — OUTPUT."""

    run_id: str
    source_id: str
    materialized_views: List[str] = Field(default_factory=list)
    metadata_written: bool = False
    row_count: int = Field(0, ge=0)
    started_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    # New: per-table results and manifest
    table_results: List[TableOutputResult] = Field(default_factory=list)
    manifest: Optional[PipelineManifest] = None
    # New: output summary + promotion status
    summary: List["OutputTableSummary"] = Field(default_factory=list)


class OutputTableSummary(BaseModel):
    """Concise output summary per table, including promotion status."""

    table_name: str
    table_type: str = ""
    table_type_label: str = ""
    row_count: int = Field(0, ge=0)
    col_count: int = Field(0, ge=0)
    is_current: bool = False
    promoted_at: Optional[str] = None
    promoted_in_run: bool = False


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------


class StageEvent(BaseModel):
    """Status event emitted by the orchestrator after each stage transition."""

    run_id: str
    stage: str  # "load" | "analyze" | "cleanse" | "merge" | "output"
    status: StageStatus
    row_count: Optional[int] = None
    elapsed_seconds: Optional[float] = None
    error_message: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )


class PipelineRunMetadata(BaseModel):
    """Mirrors the pipeline_run_metadata warehouse table schema."""

    run_id: str
    source_id: str
    stage: str
    status: StageStatus
    row_count: Optional[int] = None
    started_at: str
    completed_at: Optional[str] = None
    error_message: Optional[str] = None


class PipelineResult(BaseModel):
    """Top-level result returned by pipeline.run()."""

    run_id: str
    load: Optional[LoadResult] = None
    analysis: Optional[AnalysisResult] = None
    modelling: Optional[ModellingResult] = None
    cleanse: Optional[CleanseResult] = None
    improve: Optional[ImproveResult] = None
    merge: Optional[MergeResult] = None
    output: Optional[OutputResult] = None
    status: StageStatus = StageStatus.PENDING
    total_rows: int = 0
    attributes_mapped: int = 0
    unmapped_count: int = 0
    started_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
    completed_at: Optional[str] = None
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Post-Pipeline Intelligence — Stage 6 (Dataset Classification)
# ---------------------------------------------------------------------------


class DatasetType(str, Enum):
    RATEBOOK = "ratebook"
    PREMIUM_LISTING = "premium_listing"
    LOSS_RUN = "loss_run"
    QUOTE_LISTING = "quote_listing"
    LOSS_TRIANGLE = "loss_triangle"
    REINSURANCE_SUMMARY = "reinsurance_summary"
    BORDEREAUX = "bordereaux"
    EXPOSURE_LISTING = "exposure_listing"
    UNKNOWN = "unknown"


class DatasetTypeCandidate(BaseModel):
    """A single candidate dataset type with its confidence score."""

    dataset_type: DatasetType
    dataset_type_label: str
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    matched_signals: List[str] = Field(default_factory=list)


class DatasetClassification(BaseModel):
    """Classification result for a single imported table."""

    table_name: str
    dataset_type: DatasetType = DatasetType.UNKNOWN
    dataset_type_label: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    matched_signals: List[str] = Field(default_factory=list)
    alternative_types: List[DatasetTypeCandidate] = Field(default_factory=list)
    review_required: bool = True  # True when confidence < 0.75
    user_override: Optional[str] = None  # set by human review
    classified_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )


# ---------------------------------------------------------------------------
# Post-Pipeline Intelligence — Stage 7 (Column Mapping)
# ---------------------------------------------------------------------------


class MappingSource(str, Enum):
    KB_EXACT = "kb_exact"        # exact alias match in knowledge base
    KB_SEMANTIC = "kb_semantic"  # vector similarity match in knowledge base
    HEURISTIC = "heuristic"      # role_assigner.py name/pattern heuristics
    UNMATCHED = "unmatched"      # no confident match found


class ConfidenceTier(str, Enum):
    HIGH = "high"       # >= 0.85 — auto-approved
    MEDIUM = "medium"   # 0.50 – 0.84 — needs human review
    LOW = "low"         # < 0.50 — flagged unmapped


class ColumnMappingResult(BaseModel):
    """Mapping result for a single raw column."""

    raw_name: str
    standard_role: str = "UNMAPPED"
    role_category: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    confidence_tier: ConfidenceTier = ConfidenceTier.LOW
    mapping_source: MappingSource = MappingSource.UNMATCHED
    suggested_alternatives: List[Dict[str, Any]] = Field(default_factory=list)
    human_approved: bool = False
    human_override: Optional[str] = None  # set when reviewer picks a different role

    @field_validator("confidence")
    @classmethod
    def _round_confidence(cls, v: float) -> float:
        return round(v, 4)

    @model_validator(mode="after")
    def _set_tier(self) -> "ColumnMappingResult":
        if self.confidence >= 0.85:
            self.confidence_tier = ConfidenceTier.HIGH
        elif self.confidence >= 0.50:
            self.confidence_tier = ConfidenceTier.MEDIUM
        else:
            self.confidence_tier = ConfidenceTier.LOW
        return self


class TableMappingResult(BaseModel):
    """Column mapping results for a complete table."""

    table_name: str
    dataset_type: DatasetType = DatasetType.UNKNOWN
    column_mappings: List[ColumnMappingResult] = Field(default_factory=list)
    total_columns: int = Field(0, ge=0)
    auto_approved_count: int = Field(0, ge=0)
    needs_review_count: int = Field(0, ge=0)
    unmapped_count: int = Field(0, ge=0)
    review_complete: bool = False
    mapped_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )

    @model_validator(mode="after")
    def _derive_counts(self) -> "TableMappingResult":
        self.total_columns = len(self.column_mappings)
        self.auto_approved_count = sum(
            1 for m in self.column_mappings
            if m.confidence_tier == ConfidenceTier.HIGH
        )
        self.needs_review_count = sum(
            1 for m in self.column_mappings
            if m.confidence_tier == ConfidenceTier.MEDIUM
        )
        self.unmapped_count = sum(
            1 for m in self.column_mappings
            if m.confidence_tier == ConfidenceTier.LOW
        )
        return self


# ---------------------------------------------------------------------------
# Post-Pipeline Intelligence — Stage 7 (KPI Coverage)
# ---------------------------------------------------------------------------


class KPICoverageStatus(str, Enum):
    CALCULABLE = "calculable"      # all required roles present
    PARTIAL = "partial"            # some required roles present
    UNAVAILABLE = "unavailable"    # no required roles present


class KPICoverageItem(BaseModel):
    """Coverage assessment for a single KPI."""

    kpi_code: str
    kpi_name: str
    description: str = ""
    formula: str = ""
    category: str = ""
    format: str = "number"
    status: KPICoverageStatus = KPICoverageStatus.UNAVAILABLE
    required_roles: List[str] = Field(default_factory=list)
    optional_roles: List[str] = Field(default_factory=list)
    matched_roles: List[str] = Field(default_factory=list)
    missing_roles: List[str] = Field(default_factory=list)
    required_dataset_types: List[str] = Field(default_factory=list)
    recommendation: Optional[str] = None
    dashboard_enabled: bool = False  # set when user applies coverage


class KPICoverageReport(BaseModel):
    """Full KPI coverage report for a pipeline run."""

    run_id: str
    table_name: str
    available_roles: List[str] = Field(default_factory=list)
    kpi_items: List[KPICoverageItem] = Field(default_factory=list)
    calculable_count: int = Field(0, ge=0)
    partial_count: int = Field(0, ge=0)
    unavailable_count: int = Field(0, ge=0)
    generated_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )

    @model_validator(mode="after")
    def _derive_counts(self) -> "KPICoverageReport":
        self.calculable_count = sum(
            1 for k in self.kpi_items if k.status == KPICoverageStatus.CALCULABLE
        )
        self.partial_count = sum(
            1 for k in self.kpi_items if k.status == KPICoverageStatus.PARTIAL
        )
        self.unavailable_count = sum(
            1 for k in self.kpi_items if k.status == KPICoverageStatus.UNAVAILABLE
        )
        return self


# ---------------------------------------------------------------------------
# Post-Pipeline Intelligence — combined run result
# ---------------------------------------------------------------------------


class IntelligenceResult(BaseModel):
    """Combined result from the post-pipeline intelligence stages (6 + 7)."""

    run_id: str
    classifications: List[DatasetClassification] = Field(default_factory=list)
    mappings: List[TableMappingResult] = Field(default_factory=list)
    coverage_reports: List[KPICoverageReport] = Field(default_factory=list)
    review_complete: bool = False
    applied_to_dashboard: bool = False
    created_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
