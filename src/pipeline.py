"""
Pipeline Orchestrator

Runs the 4 stages sequentially:
  Stage 1 — LOAD      (loader.py)
  Stage 2 — ANALYZE   (analyzer.py)
  Stage 3 — CLEANSE   (cleanser.py)
  Stage 4 — OUTPUT    (output.py)

Guardrail handling:
  If Stage 2 emits a guardrail event, the orchestrator writes a PAUSED status
  event and blocks via resolve_guardrail(). The caller (API layer or CLI) must
  call pipeline.resolve_guardrail(run_id, action) before the run continues.

  In synchronous usage, run() accepts an optional guardrail_callback callable:
    def my_callback(event: GuardrailEvent) -> GuardrailAction:
        ...
  If no callback is provided and a guardrail fires, the run raises GuardrailPause
  which callers must catch and later resume.

Status events:
  After each stage transition the orchestrator emits a StageEvent. Pass an
  on_event callback to receive them in real-time (e.g. for Server-Sent Events).

  The /pipeline/status/{run_id} endpoint reads from _RUN_REGISTRY (in-process dict).
  For multi-process deployments, replace _RUN_REGISTRY with Redis or a DB table.

Usage:
    from src.pipeline import Pipeline
    from src.models.schemas import LoadConfig, SourceType, GuardrailAction

    pipeline = Pipeline()
    result = pipeline.run(
        config=LoadConfig(source_type=SourceType.CSV, file_path="data.csv"),
        guardrail_callback=lambda evt: GuardrailAction.OK,  # auto-approve
    )
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Callable, Dict, Optional, Tuple

import pandas as pd
import structlog

from src.analyzer import analyze
from src.cleanser import cleanse
from src.loader import load
from src.models.schemas import (
    AnalysisResult,
    CleanseResult,
    GuardrailAction,
    GuardrailEvent,
    LoadConfig,
    LoadResult,
    OutputResult,
    PipelineResult,
    StageEvent,
    StageStatus,
)
from src.output import materialize, write_stage_metadata

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Run registry — SQLite-backed with in-memory read-through cache (v4)
# Falls back to in-memory-only dict if DB is unavailable.
# ---------------------------------------------------------------------------

_RUN_REGISTRY: Dict[str, PipelineResult] = {}  # legacy in-process fallback


def _registry_save(run_id: str, run: PipelineResult) -> None:
    _RUN_REGISTRY[run_id] = run
    try:
        from src.run_registry import save_run
        save_run(run_id, run.model_dump())
    except Exception:
        pass


def _registry_get(run_id: str) -> Optional[PipelineResult]:
    if run_id in _RUN_REGISTRY:
        return _RUN_REGISTRY[run_id]
    try:
        from src.run_registry import load_run
        data = load_run(run_id)
        if data:
            result = PipelineResult(**data)
            _RUN_REGISTRY[run_id] = result
            return result
    except Exception:
        pass
    return None


class GuardrailPause(Exception):
    """
    Raised when a guardrail fires and no callback is provided.

    Callers should catch this, surface the event to the user, then call
    pipeline.resolve_guardrail(run_id, action) to resume.
    """

    def __init__(self, run_id: str, event: GuardrailEvent) -> None:
        self.run_id = run_id
        self.event = event
        super().__init__(
            f"Guardrail triggered for run {run_id}: "
            f"{event.attribute_count} attributes detected"
        )


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------


class Pipeline:
    """
    Orchestrates the 4-stage P&C insurance data pipeline.

    All state for a run is stored in _run (PipelineResult) and mirrored to
    _RUN_REGISTRY for status polling by the API layer.
    """

    def __init__(self) -> None:
        self._run: Optional[PipelineResult] = None
        self._df: Optional[pd.DataFrame] = None  # DataFrame in flight
        self._load_result: Optional[LoadResult] = None
        self._tables_dict: Optional[Dict[str, pd.DataFrame]] = None

    # ------------------------------------------------------------------
    # Public run() entry point
    # ------------------------------------------------------------------

    def run(
        self,
        config: LoadConfig,
        run_id: Optional[str] = None,
        guardrail_callback: Optional[Callable[[GuardrailEvent], GuardrailAction]] = None,
        on_event: Optional[Callable[[StageEvent], None]] = None,
    ) -> PipelineResult:
        """
        Execute all 4 stages. Returns a PipelineResult.

        Parameters
        ----------
        config:
            LoadConfig describing the data source.
        run_id:
            Optional UUID for the run; generated if omitted.
        guardrail_callback:
            Called when Stage 2 triggers a guardrail. Must return GuardrailAction.
            If None and a guardrail fires, GuardrailPause is raised.
        on_event:
            Optional callback invoked after each stage transition with a StageEvent.
        """
        run_id = run_id or str(uuid.uuid4())
        log = logger.bind(run_id=run_id)

        self._run = PipelineResult(
            run_id=run_id,
            status=StageStatus.RUNNING,
            started_at=datetime.utcnow().isoformat(),
        )
        _registry_save(run_id, self._run)
        log.info("pipeline_started")

        try:
            # ── Stage 1: LOAD ────────────────────────────────────────────
            self._run, self._df = self._stage_load(
                config, run_id, on_event, log
            )

            # ── Stage 2: ANALYZE ─────────────────────────────────────────
            self._run, analysis = self._stage_analyze(
                self._df, self._run.load, run_id, on_event, log
            )

            # ── Guardrail check ──────────────────────────────────────────
            if analysis.guardrail_triggered:
                self._run.status = StageStatus.PAUSED
                _registry_save(run_id, self._run)
                event = analysis.guardrail_event
                self._emit(
                    on_event,
                    StageEvent(
                        run_id=run_id,
                        stage="analyze",
                        status=StageStatus.PAUSED,
                        row_count=len(self._df),
                    ),
                )
                if guardrail_callback is None:
                    raise GuardrailPause(run_id, event)

                action = guardrail_callback(event)
                analysis.guardrail_resolution = action
                log.info("guardrail_resolved", action=action)

                if action == GuardrailAction.STOP:
                    self._run.status = StageStatus.COMPLETE
                    self._run.completed_at = datetime.utcnow().isoformat()
                    _registry_save(run_id, self._run)
                    log.info("pipeline_stopped_by_guardrail")
                    return self._run

            # ── Stage 3: CLEANSE ─────────────────────────────────────────
            self._df, self._run.cleanse = self._stage_cleanse(
                self._df, analysis, run_id, on_event, log
            )

            # ── Stage 4: OUTPUT ──────────────────────────────────────────
            self._run.output = self._stage_output(
                self._run.cleanse, self._df, run_id, on_event, log
            )

            # ── Finalise ─────────────────────────────────────────────────
            self._run.status = StageStatus.COMPLETE
            self._run.completed_at = datetime.utcnow().isoformat()
            self._run.total_rows = self._run.load.row_count if self._run.load else 0
            if self._run.cleanse:
                self._run.attributes_mapped = sum(
                    1 for m in self._run.cleanse.attribute_mappings
                    if m.standard != "UNMAPPED"
                )
                self._run.unmapped_count = len(self._run.cleanse.unmapped_attributes)

            _registry_save(run_id, self._run)
            log.info(
                "pipeline_complete",
                total_rows=self._run.total_rows,
                attributes_mapped=self._run.attributes_mapped,
                unmapped_count=self._run.unmapped_count,
            )

        except GuardrailPause:
            raise
        except Exception as exc:
            self._run.status = StageStatus.ERROR
            self._run.error_message = str(exc)
            self._run.completed_at = datetime.utcnow().isoformat()
            _registry_save(run_id, self._run)
            log.error("pipeline_error", error=str(exc))
            raise

        return self._run

    # ------------------------------------------------------------------
    # Stage helpers — each returns an updated PipelineResult
    # ------------------------------------------------------------------

    def _stage_load(
        self,
        config: LoadConfig,
        run_id: str,
        on_event,
        log,
    ):
        start = time.monotonic()
        self._emit(
            on_event,
            StageEvent(run_id=run_id, stage="load", status=StageStatus.RUNNING),
        )
        # load() now returns (tables_dict, LoadResult)
        tables_dict, load_result = load(config, run_id=run_id)

        # Cache the tables dict for downstream stages.
        # Use the first table's DataFrame for single-table path (backward compat).
        self._tables_dict = tables_dict
        if tables_dict:
            df = next(iter(tables_dict.values()))
        else:
            df = self._reload_dataframe(config)

        elapsed = time.monotonic() - start
        self._run.load = load_result
        write_stage_metadata(
            run_id=run_id,
            source_id=load_result.source_id,
            stage="load",
            status=StageStatus.COMPLETE,
            row_count=load_result.row_count,
        )
        self._emit(
            on_event,
            StageEvent(
                run_id=run_id,
                stage="load",
                status=StageStatus.COMPLETE,
                row_count=load_result.row_count,
                elapsed_seconds=round(elapsed, 2),
            ),
        )
        log.info("stage_load_done", rows=load_result.row_count, elapsed=elapsed)
        return self._run, df

    def _stage_analyze(
        self,
        df: pd.DataFrame,
        load_result,
        run_id: str,
        on_event,
        log,
    ):
        start = time.monotonic()
        self._emit(
            on_event,
            StageEvent(run_id=run_id, stage="analyze", status=StageStatus.RUNNING),
        )
        analysis = analyze(df, load_result)
        elapsed = time.monotonic() - start
        self._run.analysis = analysis
        write_stage_metadata(
            run_id=run_id,
            source_id=load_result.source_id,
            stage="analyze",
            status=StageStatus.COMPLETE,
            row_count=len(df),
        )
        self._emit(
            on_event,
            StageEvent(
                run_id=run_id,
                stage="analyze",
                status=StageStatus.COMPLETE,
                row_count=len(df),
                elapsed_seconds=round(elapsed, 2),
            ),
        )
        log.info("stage_analyze_done", elapsed=elapsed)
        return self._run, analysis

    def _stage_cleanse(
        self,
        df: pd.DataFrame,
        analysis: AnalysisResult,
        run_id: str,
        on_event,
        log,
    ) -> Tuple[pd.DataFrame, CleanseResult]:
        start = time.monotonic()
        self._emit(
            on_event,
            StageEvent(run_id=run_id, stage="cleanse", status=StageStatus.RUNNING),
        )
        df_cleansed, cleanse_result = cleanse(df, analysis)
        elapsed = time.monotonic() - start
        write_stage_metadata(
            run_id=run_id,
            source_id=analysis.source_id,
            stage="cleanse",
            status=StageStatus.COMPLETE,
            row_count=cleanse_result.row_count_final,
        )
        self._emit(
            on_event,
            StageEvent(
                run_id=run_id,
                stage="cleanse",
                status=StageStatus.COMPLETE,
                row_count=cleanse_result.row_count_final,
                elapsed_seconds=round(elapsed, 2),
            ),
        )
        log.info("stage_cleanse_done", rows=cleanse_result.row_count_final, elapsed=elapsed)
        return df_cleansed, cleanse_result

    def _stage_output(
        self,
        cleanse_result: CleanseResult,
        df: pd.DataFrame,
        run_id: str,
        on_event,
        log,
    ) -> OutputResult:
        start = time.monotonic()
        self._emit(
            on_event,
            StageEvent(run_id=run_id, stage="output", status=StageStatus.RUNNING),
        )
        output_result = materialize(cleanse_result, df=df)
        elapsed = time.monotonic() - start
        self._emit(
            on_event,
            StageEvent(
                run_id=run_id,
                stage="output",
                status=StageStatus.COMPLETE,
                row_count=output_result.row_count,
                elapsed_seconds=round(elapsed, 2),
            ),
        )
        log.info("stage_output_done", elapsed=elapsed)
        return output_result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _emit(
        callback: Optional[Callable[[StageEvent], None]],
        event: StageEvent,
    ) -> None:
        if callback:
            try:
                callback(event)
            except Exception as exc:
                logger.warning("event_callback_error", error=str(exc))

    @staticmethod
    def _reload_dataframe(config: LoadConfig) -> pd.DataFrame:
        """
        Re-read the source into a DataFrame for in-memory processing.

        For warehouse sources in production, this would read back from the
        raw_landing table. Here we re-read the original file to avoid holding
        two copies in memory across the load + analyse phases.
        """
        from src.loader import _get_reader

        reader = _get_reader(config.source_type)
        df, _ = reader.read(config)
        return df


# ---------------------------------------------------------------------------
# Guardrail resolution (for async / API-driven workflows)
# ---------------------------------------------------------------------------


def resolve_guardrail(run_id: str, action: GuardrailAction) -> None:
    """
    Called by the API layer after the user responds to a guardrail modal.

    Sets guardrail_resolution on the stored AnalysisResult so that a
    resumed pipeline can read the decision.
    """
    run = _registry_get(run_id)
    if not run:
        raise KeyError(f"No pipeline run found for run_id: {run_id}")
    if run.analysis:
        run.analysis.guardrail_resolution = action
        run.status = StageStatus.RUNNING
    _registry_save(run_id, run)
    logger.info("guardrail_resolved_via_api", run_id=run_id, action=action)


def get_run_status(run_id: str) -> Optional[PipelineResult]:
    """Return the current PipelineResult for a run, or None if not found."""
    return _registry_get(run_id)
