#!/usr/bin/env python3
"""Ortak test kümesinde R² ve gün bloklu bootstrap %95 güven aralığı (ADR-018, EVAL-011).

Girdi `data/processed/preds_test_common.parquet` (EVAL-004); modele dokunulmaz, yeni çıkarım
yoktur. CNN-TFT nokta tahmini sıralanmış kuantillerin ortancasıdır (q50, ADR-013 notu). Blok,
çapa anının (`t0_utc`) Austin yerel günüdür: aynı gündeki tüm haneler ve pencereler birlikte
çekilir. Aralıklar yüzdelik yöntemiyledir; R² farkı (CNN-TFT − LightGBM) aynı yeniden
örneklemler üzerinden hesaplanır.

Çıktı:
    reports/tables/r2_bootstrap_test.csv   ufuk × model: n, r2, ci_lo, ci_hi (+ fark satırları)

    python scripts/r2_bootstrap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.metrics import r2_block_bootstrap, r2_score_manual, sort_quantiles  # noqa: E402

N_BOOT, SEED = 1000, 42
MODELS = {"persistence": "persistence", "lgb_direct": "lgb_direct", "cnn_tft": "cnn_q50"}


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "preds_test_common.parquet")
    q = sort_quantiles(df[["cnn_q10", "cnn_q50", "cnn_q90"]].to_numpy()[:, None, :])[:, 0, :]
    df["cnn_q50"] = q[:, 1]
    df["day"] = df["t0_utc"].dt.tz_convert("America/Chicago").dt.date.astype(str)

    rows = []
    for h, g in [*((str(h), g) for h, g in df.groupby("h")), ("pooled", df)]:
        y, blocks = g["y"].to_numpy(), g["day"].to_numpy()
        boot = {}
        for name, col in MODELS.items():
            p = g[col].to_numpy()
            boot[name] = r2_block_bootstrap(y, p, blocks, N_BOOT, SEED)
            lo, hi = np.percentile(boot[name], [2.5, 97.5])
            rows.append({"horizon": h, "model": name, "n": len(g), "n_days": len(np.unique(blocks)),
                         "r2": r2_score_manual(y, p), "ci_lo": lo, "ci_hi": hi})
        diff = boot["cnn_tft"] - boot["lgb_direct"]
        point = rows[-1]["r2"] - rows[-2]["r2"]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"horizon": h, "model": "diff_cnn_minus_lgb", "n": len(g), "n_days": len(np.unique(blocks)),
                     "r2": point, "ci_lo": lo, "ci_hi": hi})

    out = pd.DataFrame(rows)
    path = ROOT / "reports" / "tables" / "r2_bootstrap_test.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    print(out.round(4).to_string(index=False))
    print(f"\n-> {path.relative_to(ROOT)}  (n_boot={N_BOOT}, seed={SEED})")


if __name__ == "__main__":
    main()
