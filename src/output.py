"""
Stage 4 — OUTPUT (Warehouse Compute)

Responsibilities:
  1. Execute the SQL assets (materialized views / dbt incremental models) that
     shape the cleansed long-form data for UI consumption.
  2. Write a row to the pipeline_run_metadata table for each completed stage.
  3. Return an OutputResult summarising what was materialised.

SQL assets are loaded from src/sql/*.sql files — no inline SQL strings over 3 lines.

Assumptions:
- In production the SQL files are executed against Snowflake via the connector.
  When SNOWFLAKE_ACCOUNT is absent (local/test) execution is skipped and the
  OutputResult reflects that gracefully.
- dbt is the preferred runner for production; this module provides a lightweight
  direct-SQL fallback so the pipeline can run without a dbt project wired up.
  Set USE_DBT=1 in the environment to invoke `dbt run` instead.
- pipeline_run_metadata is written via a simple INSERT; the table is created by
  raw_landing.sql on first run.
- The "materialized views" listed in OutputResult are logical names, not full DDL.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import structlog

from src.models.schemas import (
    CleanseResult,
    ConfidenceScore,
    MergeResult,
    OutputResult,
    PipelineManifest,
    PipelineRunMetadata,
    StageStatus,
    TableAnalysisResult,
    TableOutputResult,
)

logger = structlog.get_logger(__name__)

# Directory containing .sql asset files
_SQL_DIR = Path(__file__).parent / "sql"

# Ordered list of SQL files to execute for materialisation
_MATERIALISATION_SQL_FILES = [
    "raw_landing.sql",
    "staging.sql",
    "cleansed.sql",
    "ui_materialized.sql",
]

# Logical names reported in OutputResult
_MATERIALIZED_VIEW_NAMES = [
    "v_policy_summary",
    "v_claim_summary",
    "v_attribute_coverage",
    "v_pipeline_run_summary",
]


# ---------------------------------------------------------------------------
# Snowflake execution helpers
# ---------------------------------------------------------------------------


def _get_snowflake_conn():  # type: ignore[return]
    """Return a Snowflake connection using environment variables."""
    import snowflake.connector  # type: ignore

    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", ""),
        database=os.environ.get("SNOWFLAKE_DATABASE", ""),
        schema=os.environ.get("SNOWFLAKE_SCHEMA", "PUBLIC"),
    )


def _execute_sql_file(path: Path, run_id: str, source_id: str) -> None:
    """
    Execute a SQL file against Snowflake, substituting template vars.

    Template vars supported:
      {run_id}       → pipeline run UUID
      {source_id}    → source UUID
      {cleansed_schema} → always "cleansed"
    """
    sql_template = path.read_text(encoding="utf-8")
    sql = sql_template.format(
        run_id=run_id,
        source_id=source_id,
        cleansed_schema="cleansed",
    )
    conn = _get_snowflake_conn()
    try:
        for statement in sql.split(";"):
            stmt = statement.strip()
            if stmt:
                conn.cursor().execute(stmt)
    finally:
        conn.close()


def _run_dbt() -> None:
    """Invoke dbt run in the project root (requires dbt to be on PATH)."""
    result = subprocess.run(
        ["dbt", "run", "--target", os.environ.get("DBT_TARGET", "prod")],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    if result.returncode != 0:
        raise RuntimeError(f"dbt run failed:\n{result.stdout}\n{result.stderr}")
    logger.info("dbt_run_complete", stdout=result.stdout[-500:])


# ---------------------------------------------------------------------------
# pipeline_run_metadata writer
# ---------------------------------------------------------------------------


def _write_metadata_row(meta: PipelineRunMetadata) -> None:
    """
    Insert a pipeline_run_metadata row.

    Skipped gracefully when no Snowflake connection is available.
    """
    if not os.environ.get("SNOWFLAKE_ACCOUNT"):
        logger.info(
            "metadata_write_skipped",
            run_id=meta.run_id,
            stage=meta.stage,
            status=meta.status,
        )
        return

    sql = """
        INSERT INTO pipeline_run_metadata
            (run_id, source_id, stage, status, row_count, started_at, completed_at, error_message)
        VALUES
            (%(run_id)s, %(source_id)s, %(stage)s, %(status)s,
             %(row_count)s, %(started_at)s, %(completed_at)s, %(error_message)s)
    """
    conn = _get_snowflake_conn()
    try:
        conn.cursor().execute(
            sql,
            {
                "run_id": meta.run_id,
                "source_id": meta.source_id,
                "stage": meta.stage,
                "status": meta.status.value,
                "row_count": meta.row_count,
                "started_at": meta.started_at,
                "completed_at": meta.completed_at,
                "error_message": meta.error_message,
            },
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _write_to_local_db(
    cleanse_result: CleanseResult,
    df=None,
    analysis_detail: Optional[dict] = None,
) -> int:
    """
    Persist the cleansed DataFrame to the local SQLite pipeline_results table.

    Returns the inserted pipeline_results.id.
    """
    from database import get_engine, PipelineResult
    from sqlalchemy.orm import sessionmaker

    cleansed_json = None
    if df is not None:
        try:
            rows_to_store = df.head(10_000)
            cleansed_json = rows_to_store.to_json(orient="records", date_format="iso")
        except Exception:
            cleansed_json = None

    ad = analysis_detail or {}
    mapped_count = 0
    mappings = (cleanse_result.attribute_mappings or [])
    if mappings:
        mapped_count = sum(1 for m in mappings if m.standard != "UNMAPPED")

    row = PipelineResult(
        run_id=cleanse_result.run_id,
        import_job_id=None,
        run_at=datetime.utcnow(),
        shape_type=ad.get("shape_type"),
        grain=ad.get("grain"),
        row_count=cleanse_result.row_count_final,
        attribute_count=ad.get("attribute_count", 0),
        mapped_count=mapped_count,
        import_verdict=ad.get("import_verdict"),
        cleansed_data_json=cleansed_json,
    )

    Session = sessionmaker(bind=get_engine())
    session = Session()
    try:
        # Upsert by run_id: delete existing then insert
        session.query(PipelineResult).filter(
            PipelineResult.run_id == cleanse_result.run_id
        ).delete()
        session.add(row)
        session.commit()
        return row.id
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def materialize(
    cleanse_result: CleanseResult,
    df=None,
    analysis_detail: Optional[dict] = None,
) -> OutputResult:
    """
    Stage 4 entry point.

    Executes the SQL materialisation assets and writes pipeline_run_metadata.
    When Snowflake is absent, writes the cleansed DataFrame to local SQLite.
    Returns an OutputResult.
    """
    run_id = cleanse_result.run_id
    source_id = cleanse_result.source_id
    started_at = datetime.utcnow().isoformat()

    log = logger.bind(run_id=run_id, source_id=source_id)
    log.info("output_started")

    materialized: List[str] = []
    local_result_id: Optional[int] = None

    if os.environ.get("SNOWFLAKE_ACCOUNT"):
        if os.environ.get("USE_DBT"):
            log.info("output_mode_dbt")
            _run_dbt()
            materialized = _MATERIALIZED_VIEW_NAMES[:]
        else:
            log.info("output_mode_direct_sql")
            for filename in _MATERIALISATION_SQL_FILES:
                sql_path = _SQL_DIR / filename
                if sql_path.exists():
                    log.info("executing_sql_file", file=filename)
                    _execute_sql_file(sql_path, run_id, source_id)
                else:
                    log.warning("sql_file_not_found", file=filename)
            materialized = _MATERIALIZED_VIEW_NAMES[:]
    else:
        log.info("output_mode_local_sqlite", run_id=run_id)
        try:
            local_result_id = _write_to_local_db(
                cleanse_result, df=df, analysis_detail=analysis_detail
            )
            log.info("local_sqlite_write_ok", pipeline_result_id=local_result_id)
            materialized = [f"pipeline_results#{local_result_id} (local SQLite)"]
        except Exception as exc:
            log.warning("local_sqlite_write_failed", error=str(exc))
            local_result_id = None
            materialized = ["pipeline_results (local SQLite — write failed)"]

    completed_at = datetime.utcnow().isoformat()

    # Write pipeline_run_metadata
    meta = PipelineRunMetadata(
        run_id=run_id,
        source_id=source_id,
        stage="output",
        status=StageStatus.COMPLETE,
        row_count=cleanse_result.row_count_final,
        started_at=started_at,
        completed_at=completed_at,
    )
    _write_metadata_row(meta)

    result = OutputResult(
        run_id=run_id,
        source_id=source_id,
        materialized_views=materialized,
        metadata_written=True,
        row_count=cleanse_result.row_count_final,
        started_at=started_at,
        completed_at=completed_at,
    )
    log.info(
        "output_complete",
        materialized_views=materialized,
        row_count=cleanse_result.row_count_final,
    )
    return result


def materialize_merged(
    merged_df,
    merge_result: MergeResult,
    analysis_detail: Optional[dict] = None,
) -> OutputResult:
    """
    Stage 5 entry point for the new 5-stage pipeline.

    Accepts the merged long-form DataFrame directly (from the Merge stage)
    instead of a CleanseResult.
    """
    run_id = merge_result.run_id
    source_id = merge_result.source_id
    started_at = datetime.utcnow().isoformat()
    row_count = len(merged_df) if merged_df is not None else merge_result.total_rows_merged

    log = logger.bind(run_id=run_id, source_id=source_id)
    log.info("output_merged_started", row_count=row_count)

    materialized: List[str] = []

    if os.environ.get("SNOWFLAKE_ACCOUNT"):
        if os.environ.get("USE_DBT"):
            log.info("output_mode_dbt")
            _run_dbt()
            materialized = _MATERIALIZED_VIEW_NAMES[:]
        else:
            log.info("output_mode_direct_sql")
            for filename in _MATERIALISATION_SQL_FILES:
                sql_path = _SQL_DIR / filename
                if sql_path.exists():
                    _execute_sql_file(sql_path, run_id, source_id)
                else:
                    log.warning("sql_file_not_found", file=filename)
            materialized = _MATERIALIZED_VIEW_NAMES[:]
    else:
        log.info("output_mode_local_sqlite_merged", run_id=run_id)
        try:
            # Build a synthetic CleanseResult for backward-compat with _write_to_local_db
            from src.models.schemas import CleansePhaseAResult
            synth_cleanse = CleanseResult(
                run_id=run_id,
                source_id=source_id,
                phase_a=CleansePhaseAResult(
                    run_id=run_id,
                    source_id=source_id,
                    staging_table=f"stg_{source_id[:8]}",
                    row_count_in=row_count,
                    row_count_out=row_count,
                ),
                cleansed_table=f"cln_{source_id[:8]}",
                row_count_final=row_count,
            )
            local_result_id = _write_to_local_db(
                synth_cleanse, df=merged_df, analysis_detail=analysis_detail
            )
            log.info("local_sqlite_write_ok", pipeline_result_id=local_result_id)
            materialized = [f"pipeline_results#{local_result_id} (local SQLite)"]
        except Exception as exc:
            log.warning("local_sqlite_write_failed", error=str(exc))
            materialized = ["pipeline_results (local SQLite — write failed)"]

    completed_at = datetime.utcnow().isoformat()

    meta = PipelineRunMetadata(
        run_id=run_id,
        source_id=source_id,
        stage="output",
        status=StageStatus.COMPLETE,
        row_count=row_count,
        started_at=started_at,
        completed_at=completed_at,
    )
    _write_metadata_row(meta)

    result = OutputResult(
        run_id=run_id,
        source_id=source_id,
        materialized_views=materialized,
        metadata_written=True,
        row_count=row_count,
        started_at=started_at,
        completed_at=completed_at,
    )
    log.info("output_merged_complete", materialized_views=materialized, row_count=row_count)
    return result


def write_stage_metadata(
    run_id: str,
    source_id: str,
    stage: str,
    status: StageStatus,
    row_count: Optional[int] = None,
    started_at: Optional[str] = None,
    completed_at: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    """
    Helper for the orchestrator to record a stage transition in pipeline_run_metadata.
    """
    meta = PipelineRunMetadata(
        run_id=run_id,
        source_id=source_id,
        stage=stage,
        status=status,
        row_count=row_count,
        started_at=started_at or datetime.utcnow().isoformat(),
        completed_at=completed_at,
        error_message=error_message,
    )
    _write_metadata_row(meta)


# ---------------------------------------------------------------------------
# Per-table output (new 5-stage pipeline)
# ---------------------------------------------------------------------------


def _write_table_to_local_db(
    run_id: str,
    table_name: str,
    df: pd.DataFrame,
    analysis: Optional[TableAnalysisResult] = None,
    column_tags: Optional[Dict[str, str]] = None,
) -> Optional[int]:
    """Write a single table to local SQLite pipeline_results."""
    from database import get_engine, PipelineResult
    from sqlalchemy.orm import sessionmaker

    cleansed_json = None
    try:
        rows_to_store = df.head(10_000)
        cleansed_json = rows_to_store.to_json(orient="records", date_format="iso")
    except Exception:
        cleansed_json = None

    shape_type = analysis.shape_type.value if analysis else None
    grain = analysis.grain.value if analysis else None
    row_count = len(df)
    attribute_count = analysis.attribute_count if analysis else len(df.columns)
    import_verdict = analysis.import_verdict.value if analysis else "pass"

    row = PipelineResult(
        run_id=f"{run_id}__{table_name}",
        import_job_id=None,
        run_at=datetime.utcnow(),
        shape_type=shape_type,
        grain=grain,
        row_count=row_count,
        attribute_count=attribute_count,
        mapped_count=0,
        import_verdict=import_verdict,
        cleansed_data_json=cleansed_json,
    )

    Session = sessionmaker(bind=get_engine())
    session = Session()
    try:
        session.query(PipelineResult).filter(
            PipelineResult.run_id == f"{run_id}__{table_name}"
        ).delete()
        session.add(row)
        session.commit()
        return row.id
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _write_table_to_warehouse(
    df: pd.DataFrame,
    table_name: str,
    schema: str = "pipeline_output",
) -> None:
    """Write a single DataFrame to the warehouse."""
    if not os.environ.get("SNOWFLAKE_ACCOUNT"):
        logger.info("warehouse_table_write_skipped", table=table_name)
        return

    try:
        import snowflake.connector  # type: ignore
        from snowflake.connector.pandas_tools import write_pandas  # type: ignore

        conn = snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            user=os.environ["SNOWFLAKE_USER"],
            password=os.environ["SNOWFLAKE_PASSWORD"],
            warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", ""),
        )
        conn.cursor().execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        write_pandas(
            conn, df, table_name.upper(),
            schema=schema.upper(), auto_create_table=True,
        )
        conn.close()
    except Exception as exc:
        logger.error("warehouse_table_write_failed", error=str(exc), table=table_name)
        raise


def materialize_tables(
    tables: Dict[str, pd.DataFrame],
    merge_result: MergeResult,
    analysis_results: Optional[Dict[str, TableAnalysisResult]] = None,
    source_file: Optional[str] = None,
) -> OutputResult:
    """
    Stage 5 entry point for per-table output.

    Writes each table separately to local SQLite (always) and optionally
    to a warehouse. Generates a PipelineManifest summarizing all tables.
    """
    run_id = merge_result.run_id
    source_id = merge_result.source_id
    started_at = datetime.utcnow().isoformat()

    log = logger.bind(run_id=run_id, source_id=source_id)
    log.info("materialize_tables_started", table_count=len(tables))

    analysis_results = analysis_results or {}
    materialized: List[str] = []
    table_output_results: List[TableOutputResult] = []
    total_rows = 0

    for tname, tdf in tables.items():
        ar = analysis_results.get(tname)
        col_tags = merge_result.column_tags_per_table.get(tname, {})

        dim_cols = [c for c, t in col_tags.items() if t in ("dimension", "temporal", "key")]
        meas_cols = [c for c, t in col_tags.items() if t == "measure"]

        confidence = ar.confidence if ar else None
        ins_type = ar.insurance_match.table_type if ar and ar.insurance_match else None
        ins_label = ar.insurance_match.table_type_label if ar and ar.insurance_match else None

        table_output_results.append(TableOutputResult(
            table_name=tname,
            insurance_type=ins_type,
            insurance_type_label=ins_label,
            row_count=len(tdf),
            col_count=len(tdf.columns),
            dimension_columns=dim_cols,
            measure_columns=meas_cols,
            confidence=confidence,
            destination="local_sqlite",
            column_tags=col_tags,
        ))

        try:
            _write_table_to_local_db(run_id, tname, tdf, ar, col_tags)
            materialized.append(f"{tname} (local SQLite)")
            log.info("table_written_local", table=tname, rows=len(tdf))
        except Exception as exc:
            log.warning("table_write_local_failed", table=tname, error=str(exc))
            materialized.append(f"{tname} (local SQLite — failed)")

        if os.environ.get("SNOWFLAKE_ACCOUNT"):
            try:
                _write_table_to_warehouse(tdf, tname)
                materialized.append(f"{tname} (warehouse)")
            except Exception as exc:
                log.warning("table_write_warehouse_failed", table=tname, error=str(exc))

        total_rows += len(tdf)

    manifest = PipelineManifest(
        run_id=run_id,
        tables=table_output_results,
        source_file=source_file,
    )

    completed_at = datetime.utcnow().isoformat()

    meta = PipelineRunMetadata(
        run_id=run_id,
        source_id=source_id,
        stage="output",
        status=StageStatus.COMPLETE,
        row_count=total_rows,
        started_at=started_at,
        completed_at=completed_at,
    )
    _write_metadata_row(meta)

    result = OutputResult(
        run_id=run_id,
        source_id=source_id,
        materialized_views=materialized,
        metadata_written=True,
        row_count=total_rows,
        started_at=started_at,
        completed_at=completed_at,
        table_results=table_output_results,
        manifest=manifest,
    )

    log.info("materialize_tables_complete", total_rows=total_rows, table_count=len(tables))
    return result


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def export_tables_csv_zip(
    tables: Dict[str, pd.DataFrame],
) -> bytes:
    """Export all tables as a ZIP archive of CSV files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for tname, tdf in tables.items():
            csv_name = f"{tname}.csv"
            csv_data = tdf.to_csv(index=False)
            zf.writestr(csv_name, csv_data)
    return buf.getvalue()


def export_tables_excel(
    tables: Dict[str, pd.DataFrame],
) -> bytes:
    """Export all tables as a multi-sheet Excel workbook."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for tname, tdf in tables.items():
            sheet_name = tname[:31]  # Excel sheet names max 31 chars
            tdf.to_excel(writer, sheet_name=sheet_name, index=False)
    return buf.getvalue()


def export_manifest_json(manifest: PipelineManifest) -> str:
    """Serialize a PipelineManifest to formatted JSON."""
    return manifest.model_dump_json(indent=2)
