#!/usr/bin/env python3
"""UI için gerçek API örnekleri: OpenAPI şeması + /health, /predict, /explain cevapları.

Pencereler tezdeki yerel SHAP örnekleridir (`reports/tables/shap_local_examples.csv`; SHAP dolu),
ek olarak SHAP'sız bir test penceresi ve bir 404 örneği. Cevaplar API'nin döndürdüğüyle aynıdır
(`ForecastService` doğrudan çağrılır).

    python scripts/export_ui_examples.py --run-dir "<Drive>/pecan/runs/DL-001"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.api import ForecastService, create_app  # noqa: E402

OUT = ROOT / "docs" / "ui" / "examples"
NO_SHAP_CASE = ("no_shap", 661, "2018-11-02T14:00:00Z")


def write(name: str, payload: dict) -> None:
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("[yazıldı]", path.relative_to(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    service = ForecastService.from_run_dir(args.run_dir)
    write("openapi", create_app(service).openapi())
    write("health", service.health())

    cases = pd.read_csv(ROOT / "reports" / "tables" / "shap_local_examples.csv")
    requests = [
        # anchor_local = çapa (t0 + 15 dk), Austin saati
        (r.case, int(r.dataid),
         (pd.Timestamp(r.anchor_local) - pd.Timedelta(minutes=15)).tz_convert("UTC").isoformat())
        for r in cases.itertuples()
    ] + [NO_SHAP_CASE]
    for case, household, t0 in requests:
        write(f"predict_{case}", {"request": {"household_id": household, "t0": t0},
                                  "response": service.predict(household, t0)})
        explained = service.explain(household, t0)
        write(f"explain_{case}", {"request": {"household_id": household, "t0": t0}, "response": explained})
        print(f"  {case}: SHAP {'var' if explained['shap_kw'] else 'yok'}")

    try:
        service.predict(1, "2018-11-02T14:00:00Z")
    except KeyError as exc:
        write("error_404", {"request": {"household_id": 1, "t0": "2018-11-02T14:00:00Z"},
                            "status": 404, "response": {"detail": exc.args[0]}})


if __name__ == "__main__":
    main()
