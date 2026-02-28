"""Step 10 smoke test — external data ingestion with relaxed heuristics."""
import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.data_layer.models import DataLayerConfig, TableStatus
from src.data_layer.catalog import MetadataCatalog
from src.data_layer.storage import SQLiteBackend
from src.data_layer.external_adapter import (
    ExternalAdapterConfig,
    ExternalIngestionResult,
    ingest_external,
    read_external_file,
)

test_dir = Path("data/_test_external_dl")
shutil.rmtree(test_dir, ignore_errors=True)
config = DataLayerConfig(storage_dir=test_dir)
catalog = MetadataCatalog(config)
storage = SQLiteBackend(config)

# --- 1. Pre-populate an internal policies table ---

df_policies = pd.DataFrame({
    "policy_id": ["P001", "P002", "P003", "P004", "P005"],
    "premium": [1000, 2000, 3000, 4000, 5000],
    "region": ["East", "West", "East", "North", "West"],
    "postal_code": ["K1A 0B1", "V6B 3K9", "M5H 2N2", "T2P 3G5", "V5K 0A1"],
})
storage.write_table("raw", "policies", df_policies)
tbl_pol = catalog.register_table(df_policies, table_name="policies", source_file="policies.xlsx")
catalog.update_table_grain(tbl_pol.id, "policy", 0.90)
catalog.update_table_structure(tbl_pol.id, "fact", 0.90)

# Assign postal_code role so join suggestion can find it
for col in tbl_pol.columns:
    if col.column_name == "postal_code":
        catalog.update_column_role(col.id, "postal_code", 0.90)
    elif col.column_name == "policy_id":
        catalog.update_column_role(col.id, "policy_identifier", 0.90)
        catalog.update_column_key(col.id, True, 0.95)

print(f"=== Internal table: {tbl_pol.table_name} ({len(df_policies)} rows) ===\n")

# --- 2. Ingest external demographics data ---

df_ext = pd.DataFrame({
    "postal_code": ["K1A 0B1", "V6B 3K9", "M5H 2N2", "T2P 3G5", "V5K 0A1", "H2X 1Y4"],
    "population": [50000, 120000, 350000, 90000, 75000, 200000],
    "median_income": [65000, 78000, 92000, 71000, 68000, 74000],
    "province": ["ON", "BC", "ON", "AB", "BC", "QC"],
})

print("=== Ingesting external: demographics ===")
result = ingest_external(
    df_ext,
    table_name="demographics",
    catalog=catalog,
    storage=storage,
    source_file="external_demographics.csv",
)

print(f"  table: {result.table.table_name}")
print(f"  rows: {result.table.row_count}, cols: {result.table.col_count}")
print(f"  keys detected: {result.keys_detected}")
print(f"  roles assigned: {result.roles_assigned}")
print(f"  roles needing review: {result.roles_needing_review}")
print(f"  join suggestions: {len(result.join_suggestions)}")
for js in result.join_suggestions:
    print(f"    {js.left_column} <-> {js.right_column} (match={js.match_rate:.0%})")
print(f"  warnings: {result.warnings}")

assert result.table.row_count == 6
assert result.table.col_count == 4
assert result.table.table_name == "demographics"

# External data should be registered in catalog
fetched = catalog.get_table(result.table.id)
assert fetched is not None
assert fetched.grain is not None
assert fetched.structure_type is not None
print(f"\n  grain: {fetched.grain} (conf={fetched.grain_confidence:.0%})")
print(f"  structure: {fetched.structure_type} (conf={fetched.structure_confidence:.0%})")
print("  [PASS] External ingestion\n")

# --- 3. Verify raw data was written ---

raw = storage.read_table("raw", "demographics")
assert len(raw) == 6
print(f"=== Raw layer: {len(raw)} rows ===")
print("  [PASS] Raw data written\n")

# --- 4. Test read_external_file with CSV ---

csv_path = test_dir / "test_external.csv"
df_ext.to_csv(csv_path, index=False)
df_read = read_external_file(csv_path)
assert len(df_read) == 6
assert list(df_read.columns) == list(df_ext.columns)
print("=== read_external_file (CSV) ===")
print(f"  rows: {len(df_read)}, cols: {len(df_read.columns)}")
print("  [PASS] CSV read\n")

# --- 5. Test unsupported format ---

try:
    read_external_file(Path("file.json"))
    assert False, "Should have raised ValueError"
except ValueError as e:
    print(f"=== Unsupported format: {e} ===")
    print("  [PASS] ValueError raised\n")

# --- 6. Verify ExternalAPIAdapter is abstract ---

from src.data_layer.external_adapter import ExternalAPIAdapter

try:
    ExternalAPIAdapter()
    assert False, "Should not be instantiable"
except TypeError:
    print("=== ExternalAPIAdapter is abstract ===")
    print("  [PASS] Cannot instantiate\n")

# --- Cleanup ---

catalog.close()
storage.close()
shutil.rmtree(test_dir, ignore_errors=True)
print("All Step 10 tests PASSED.")
