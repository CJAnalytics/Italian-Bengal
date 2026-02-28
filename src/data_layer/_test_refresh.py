"""Step 9 smoke test — refresh detection + execution."""
import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data_layer.models import DataLayerConfig, TableStatus
from src.data_layer.catalog import MetadataCatalog
from src.data_layer.storage import SQLiteBackend
from src.data_layer.refresh_handler import (
    RefreshConfig,
    detect_refresh,
    execute_refresh,
    score_filename,
    score_sheet,
    score_columns,
)

test_dir = Path("data/_test_refresh_dl")
shutil.rmtree(test_dir, ignore_errors=True)
config = DataLayerConfig(storage_dir=test_dir)
catalog = MetadataCatalog(config)
storage = SQLiteBackend(config)

# --- 1. Unit tests for scoring helpers ---

print("=== Scoring helpers ===")
fn1 = score_filename("policies_2024_Q3.xlsx", "policies_2024_Q2.xlsx")
print(f"  filename: policies_2024_Q3 vs Q2 -> {fn1:.2f}")
assert fn1 > 0.5, f"Expected high filename match, got {fn1}"

fn2 = score_filename("broker_list.csv", "policies_2024_Q2.xlsx")
print(f"  filename: broker_list vs policies -> {fn2:.2f}")
assert fn2 < 0.3, f"Expected low filename match, got {fn2}"

sh1 = score_sheet("Sheet1", "Sheet1")
assert sh1 == 1.0
sh2 = score_sheet("Sheet1", "Claims")
assert sh2 == 0.0
print(f"  sheet exact: {sh1}, mismatch: {sh2}")

col1 = score_columns(
    ["policy_id", "premium", "region", "status"],
    ["policy_id", "premium", "region"],
)
print(f"  columns: 3/4 overlap -> {col1:.2f}")
assert col1 > 0.5

col2 = score_columns(
    ["x", "y", "z"],
    ["a", "b", "c"],
)
print(f"  columns: disjoint -> {col2:.2f}")
assert col2 == 0.0

print("  [PASS] All scoring helpers\n")

# --- 2. Register an initial import ---

df_v1 = pd.DataFrame({
    "policy_id": ["P001", "P002", "P003"],
    "premium": [1000, 2000, 3000],
    "region": ["East", "West", "East"],
})
storage.write_table("raw", "policies", df_v1)
tbl = catalog.register_table(
    df_v1, table_name="policies",
    source_file="policies_2024_Q2.xlsx",
    source_sheet="Policies",
)
catalog.update_table_grain(tbl.id, "policy", 0.85)
catalog.update_table_structure(tbl.id, "fact", 0.90)
catalog.update_table_status(tbl.id, TableStatus.CLASSIFIED)
print(f"=== Initial import: {tbl.table_name} ({tbl.id[:8]}…) ===")
print(f"  rows={tbl.row_count}, cols={tbl.col_count}")

# --- 3. detect_refresh with matching file ---

print("\n=== detect_refresh: matching file ===")
match = detect_refresh(
    new_file="policies_2024_Q3.xlsx",
    new_sheet="Policies",
    new_columns=["policy_id", "premium", "region", "effective_date"],
    catalog=catalog,
)
assert match is not None, "Expected a match"
print(f"  match table: {match.prior_table.table_name}")
print(f"  confidence: {match.confidence:.2f}")
print(f"  filename: {match.filename_score:.2f}, sheet: {match.sheet_score:.2f}, columns: {match.column_score:.2f}")
print(f"  column drift: {match.column_drift:.2f}")
assert match.prior_table.id == tbl.id
assert match.confidence >= 0.60
print("  [PASS] Match found\n")

# --- 4. detect_refresh with unrelated file ---

print("=== detect_refresh: unrelated file ===")
no_match = detect_refresh(
    new_file="broker_contacts.csv",
    new_sheet="",
    new_columns=["broker_name", "phone", "email"],
    catalog=catalog,
)
print(f"  result: {no_match}")
assert no_match is None, "Expected no match"
print("  [PASS] No false positive\n")

# --- 5. execute_refresh (reuse settings) ---

print("=== execute_refresh: reuse settings ===")
df_v2 = pd.DataFrame({
    "policy_id": ["P001", "P002", "P003", "P004"],
    "premium": [1100, 2100, 3100, 4000],
    "region": ["East", "West", "East", "North"],
    "effective_date": ["2024-07-01", "2024-07-01", "2024-08-01", "2024-09-01"],
})
updated = execute_refresh(
    df_v2, tbl, catalog, storage,
    reuse_settings=True, redetect=False,
    config=config,
)
print(f"  updated rows: {updated.row_count}, cols: {updated.col_count}")
print(f"  grain: {updated.grain} (preserved={updated.grain == 'policy'})")
print(f"  structure: {updated.structure_type} (preserved={updated.structure_type == 'fact'})")
print(f"  last_refresh: {updated.last_refresh}")
assert updated.row_count == 4
assert updated.col_count == 4
assert updated.grain == "policy"
assert updated.structure_type == "fact"
assert updated.last_refresh is not None

raw_after = storage.read_table("raw", "policies")
assert len(raw_after) == 4, f"Raw should have 4 rows, got {len(raw_after)}"
print(f"  raw layer: {len(raw_after)} rows")
print("  [PASS] Refresh with reuse\n")

# --- Cleanup ---

catalog.close()
storage.close()
shutil.rmtree(test_dir, ignore_errors=True)
print("All Step 9 tests PASSED.")
