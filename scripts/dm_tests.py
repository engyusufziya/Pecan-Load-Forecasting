#!/usr/bin/env python3
"""Diebold–Mariano testleri: CNN-TFT ile baseline'lar, ortak (hane, t0) kümesinde (ADR-013 §5).

Girdi `data/processed/preds_<split>_common.parquet` (`evaluate_baselines.py`). Kayıp her hedef
zaman damgasında haneler üzerinden ortalanır (testte n ≈ 7.392); DM, ufuk h için h − 1 gecikmeli
varyans ve HLN düzeltmesiyle çalışır (`metrics.py::grouped_dm`). Holm aile içinde uygulanır;
α = 0,05, çift yönlü:

    primary          CNN-TFT – LightGBM direct, kare kayıp, h=1–4        birincil hipotez
    abs_loss         CNN-TFT – LightGBM direct, mutlak kayıp, h=1–4      ikincil
    vs_persistence   CNN-TFT – persistence, kare kayıp, h=1–4            ikincil
    daily_h1         primary'nin h=1 testi, kayıp UTC gününe ortalanmış  sağlamlık (tek test)

h=1 sonucu (çıta ölçütünün DM ayağı): primary ile daily_h1 çelişirse tutucu olan, yani
reddetmeyen yazılır. Kategoriler ADR-013 §8 dilindedir; DM ile doğrulanmadan hiçbir model
şampiyon sayılmaz.

Çıktı: reports/tables/dm_tests.csv ((split, family, h) ile upsert)

    python scripts/dm_tests.py --eval-id EVAL-005
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.metrics import grouped_dm, holm_adjust  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "tables" / "dm_tests.csv"
PROCESSED = ROOT / "data" / "processed"
KEY = ["split", "family", "h"]
ALPHA = 0.05
HORIZONS = [1, 2, 3, 4]
MODEL_NAMES = {"cnn_q50": "CNN-TFT", "lgb_direct": "LightGBM_direct", "persistence": "Persistence"}
# aile, model 1 sütunu, model 2 sütunu, kayıp üssü, grup sütunu, ufuklar
FAMILIES = [
    ("primary", "cnn_q50", "lgb_direct", 2, "target_utc", HORIZONS),
    ("abs_loss", "cnn_q50", "lgb_direct", 1, "target_utc", HORIZONS),
    ("vs_persistence", "cnn_q50", "persistence", 2, "target_utc", HORIZONS),
    ("daily_h1", "cnn_q50", "lgb_direct", 2, "day_utc", [1]),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-id", required=True, help="Bu testlerin deney kimliği (ör. EVAL-005).")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def category(reject: bool, mean_loss_diff: float) -> str:
    """ADR-013 §8 dili. Kayıp farkı model 1 − model 2'dir; negatifse model 1 daha iyidir."""
    if not reject:
        return "ayırt edilemez"
    return "anlamlı daha iyi" if mean_loss_diff < 0 else "anlamlı daha kötü"


def run_family(preds, family, col_1, col_2, power, by, horizons) -> pd.DataFrame:
    """Bir ailenin ufuk başına DM testleri; Holm yalnız aile içinde uygulanır."""
    rows = []
    for h in horizons:
        result = grouped_dm(preds[preds["h"] == h], col_1, col_2, by=by, h=h, power=power)
        rows.append({
            "family": family, "model_1": MODEL_NAMES[col_1], "model_2": MODEL_NAMES[col_2],
            "loss": "squared" if power == 2 else "absolute", "aggregation": by, "h": h, **result,
        })
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_adjust(table["p_value"])
    table["reject_05"] = table["p_holm"] < ALPHA
    table["category"] = [category(r, d) for r, d in zip(table["reject_05"], table["mean_loss_diff"])]
    return table


def h1_verdict(table: pd.DataFrame) -> str:
    """Birincil h=1 ve günlük sağlamlık aynı kategorideyse o yazılır; çelişkide tutucu olan."""
    primary = table.loc[(table["family"] == "primary") & (table["h"] == 1), "category"].item()
    daily = table.loc[table["family"] == "daily_h1", "category"].item()
    return primary if primary == daily else "ayırt edilemez"


def upsert(out: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Aynı (split, family, h) satırları yenisiyle değiştirilir."""
    if out.exists():
        old = pd.read_csv(out)
        same = old.set_index(KEY).index.isin(rows.set_index(KEY).index)
        rows = pd.concat([old[~same], rows], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    return rows


def main() -> None:
    args = parse_args()
    preds = pd.read_parquet(PROCESSED / f"preds_{args.split}_common.parquet")
    preds["day_utc"] = preds["target_utc"].dt.floor("D")

    table = pd.concat([run_family(preds, *family) for family in FAMILIES], ignore_index=True)
    table.insert(0, "eval_id", args.eval_id)
    table.insert(0, "split", args.split)
    columns = ["family", "h", "n", "mean_loss_diff", "dm_stat", "p_value", "p_holm", "category"]
    print(table[columns].to_string(index=False))
    print(f"[h=1 sonucu, çıta ölçütünün DM ayağı] {h1_verdict(table)}")
    upsert(args.out, table)
    print("[bitti]", args.out)


if __name__ == "__main__":
    main()
