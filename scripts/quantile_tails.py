#!/usr/bin/env python3
"""Kuantil kuyruk kalibrasyonu (R7 denetimi, Tur 4): P(y < q10) ve P(y > q90), ufuk başına + havuz.

Girdi `data/processed/preds_<split>_common.parquet` (EVAL-004); modele dokunulmaz, yeni çıkarım
yoktur. Ortak dosyadaki CNN-TFT kuantilleri sıralıdır (`sort_quantiles`); kesişme varsa hata verir.
Nominal oranlar %10 / %10; %80 kapsama iki kuyruğun dengesini göstermez.

Çıktı:
    reports/tables/quantile_tails.csv  split × ufuk: n, n_below_q10, n_above_q90, oranlar

    python scripts/quantile_tails.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.metrics import quantile_tail_table  # noqa: E402

TABLES = ROOT / "reports" / "tables"
PROCESSED = ROOT / "data" / "processed"
QCOLS = ["cnn_q10", "cnn_q50", "cnn_q90"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tables = []
    for split in args.splits:
        df = pd.read_parquet(PROCESSED / f"preds_{split}_common.parquet", columns=["h", "y", *QCOLS])
        if not df["h"].isin([1, 2, 3, 4]).all():
            raise ValueError(f"{split}: geçersiz ufuk")
        q = df[QCOLS].to_numpy(dtype=np.float64)
        if (q[:, :-1] > q[:, 1:]).any():
            raise ValueError(f"{split}: ortak dosyada sıralanmamış CNN kuantili")
        t = quantile_tail_table(df)
        t.insert(0, "split", split)
        tables.append(t)
        print(t.to_string(index=False))

    out = pd.concat(tables, ignore_index=True)
    out.to_csv(TABLES / "quantile_tails.csv", index=False, float_format="%.6f")
    print("[bitti]", TABLES / "quantile_tails.csv")


if __name__ == "__main__":
    main()
