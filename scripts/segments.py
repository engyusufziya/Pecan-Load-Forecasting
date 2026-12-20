#!/usr/bin/env python3
"""Segment analizi (ADR-013 §6): CNN-TFT, LightGBM direct ve naive'ler, ortak (hane, t0) kümesinde.

Girdi `data/processed/preds_<split>_common.parquet` (EVAL-004); modele dokunulmaz, yeni çıkarım
yoktur. Segmentler: Austin yerel saat dilimi (00–06, 06–12, 12–18, 18–24), ay (yerel yıl-ay; test
başı yerel 15 Ekim akşamı olduğundan "2018-10" kısmi aydır), solarlı/solarsız (`solar_owner` train satırlarından). Ek olarak hane başına RMSE ve
CNN-TFT'nin LightGBM'i geçtiği hane sayısı. Betimseldir; segmentlerde DM yoktur.

Çıktılar:
    reports/tables/segments_<split>.csv        segment × değer × ufuk × model: n, rmse, mae, skill
    reports/tables/household_rmse_<split>.csv  hane × ufuk: model başına RMSE

    python scripts/segments.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.data import TRAIN_END  # noqa: E402
from pecan_forecasting.segments import add_segments, household_table, segment_table  # noqa: E402

TABLES = ROOT / "reports" / "tables"
PROCESSED = ROOT / "data" / "processed"
EDA = ROOT / "data" / "parquet" / "15min_eda.parquet"
MODELS = ["cnn_q50", "lgb_direct", "persistence", "sn_lag96"]
SEGMENTS = ["hour_band", "month", "solar"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["val", "test"])
    return p.parse_args()


def train_solar_owner() -> pd.Series:
    """Hane → solar_owner, yalnız train satırlarından; hane içinde sabit olmalı."""
    eda = pd.read_parquet(EDA, columns=["dataid", "ts_utc", "solar_owner"])
    train = eda[pd.to_datetime(eda["ts_utc"], utc=True) <= pd.Timestamp(TRAIN_END, tz="UTC")]
    per = train.groupby("dataid")["solar_owner"].agg(["min", "max"])
    if (per["min"] != per["max"]).any():
        raise ValueError("solar_owner bir hanede train içinde değişiyor.")
    return per["min"]


def main() -> None:
    args = parse_args()
    preds = pd.read_parquet(PROCESSED / f"preds_{args.split}_common.parquet")
    # SN_lag96'nın eksik olduğu satırlar (EVAL-004: 1 çapa) tüm modellerden düşer: aynı n
    n_all = len(preds)
    preds = preds.dropna(subset=MODELS + ["y"]).reset_index(drop=True)
    owner = train_solar_owner()
    df = add_segments(preds, owner)
    print(f"[veri] {args.split}: {len(df):,} satır ({n_all - len(df)} eksik düştü) | {df['dataid'].nunique()} hane "
          f"| solarlı {int(owner.sum())} / solarsız {int((owner == 0).sum())}")

    seg = pd.concat([segment_table(df, s, MODELS) for s in SEGMENTS], ignore_index=True)
    seg.insert(0, "split", args.split)
    seg.to_csv(TABLES / f"segments_{args.split}.csv", index=False, float_format="%.6f")

    hh = household_table(df, MODELS)
    hh.insert(0, "split", args.split)
    hh["cnn_better_than_lgb"] = hh["cnn_q50"] < hh["lgb_direct"]
    hh.to_csv(TABLES / f"household_rmse_{args.split}.csv", index=False, float_format="%.6f")

    wide = seg[seg["model"].isin(["cnn_q50", "lgb_direct"])].pivot_table(
        index=["segment", "value", "horizon"], columns="model", values="rmse"
    )
    wide["fark_cnn_eksi_lgb"] = wide["cnn_q50"] - wide["lgb_direct"]
    print(wide.loc[(slice(None), slice(None), ["1", "pooled"]), :].round(4).to_string())
    for h in ["1", "pooled"]:
        part = hh[hh["horizon"] == h]
        print(f"[hane, h={h}] CNN-TFT LightGBM'i {int(part['cnn_better_than_lgb'].sum())}/{len(part)} hanede geçiyor")
    print("[bitti]", TABLES / f"segments_{args.split}.csv", "|", TABLES / f"household_rmse_{args.split}.csv")


if __name__ == "__main__":
    main()
