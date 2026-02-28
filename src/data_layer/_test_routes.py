"""Step 8 smoke test — verify data layer routes register and render."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from app import create_app
from src.data_layer.models import DataLayerConfig
from src.data_layer.catalog import MetadataCatalog
from src.data_layer.storage import SQLiteBackend

test_dir = Path("data/_test_routes_dl")
config = DataLayerConfig(storage_dir=test_dir)
catalog = MetadataCatalog(config)
storage = SQLiteBackend(config)

df_policies = pd.DataFrame({
    "policy_id": ["P001", "P002", "P003"],
    "premium": [1000, 2000, 3000],
    "region": ["East", "West", "East"],
})
storage.write_table("raw", "policies", df_policies)
tbl = catalog.register_table(df_policies, table_name="policies", source_file="test.xlsx")
catalog.update_table_grain(tbl.id, "policy", 0.85)
catalog.update_table_structure(tbl.id, "fact", 0.90)

catalog.close()
storage.close()

import routes.data_layer as _dl_routes
_dl_routes._catalog = lambda: MetadataCatalog(config)

app = create_app()
app.config["TESTING"] = True

with app.test_client() as client:
    with client.session_transaction() as sess:
        sess["user"] = "test_user"
        sess["role"] = "admin"

    checks = []

    r = client.get("/data-layer/catalog")
    checks.append(("GET /data-layer/catalog", r.status_code))

    r = client.get(f"/data-layer/classify/{tbl.id}")
    checks.append(("GET /data-layer/classify/<id>", r.status_code))

    r = client.get(f"/data-layer/roles/{tbl.id}")
    checks.append(("GET /data-layer/roles/<id>", r.status_code))

    r = client.get("/data-layer/joins")
    checks.append(("GET /data-layer/joins", r.status_code))

    r = client.get("/api/data-layer/catalog")
    checks.append(("GET /api/data-layer/catalog", r.status_code))

    r = client.get("/api/data-layer/catalog")
    api_data = r.get_json()

    api_checks = [
        ("API returns table list", len(api_data) > 0),
        ("API table has columns", len(api_data[0].get("columns", [])) > 0),
        ("API table has grain=policy", api_data[0].get("grain") == "policy"),
    ]

    all_ok = True
    for name, code in checks:
        ok = code == 200
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} -> {code}")
        if not ok:
            all_ok = False

    for name, ok in api_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            all_ok = False

    print(f"\nAll checks OK: {all_ok}")

import shutil
shutil.rmtree("data/_test_routes_dl", ignore_errors=True)
