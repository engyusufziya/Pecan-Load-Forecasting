#!/usr/bin/env python3
"""Boosting üçlüsünün ikili DM testleri, h=1, test (ADR-013 §5 ikincil; BASE-012 devri).

LightGBM, XGBoost ve CatBoost kayıtlı checkpoint'lerden (`checkpoints/*_B.*`) tahmin eder;
yeniden eğitim yoktur. Veri hazırlığı `reproduce_baseline.py` ile aynıdır (REPRO-002); RMSE'ler
`model_benchmark.csv` ile tolerans içinde eşleşmezse betik durur. Satır kümesi tam test B_tight
kümesidir (BASE-018 ile aynı, n 184.509); üç model aynı satırları görür.

DM: kayıp her hedef zaman damgasında haneler üzerinden ortalanır (`grouped_dm`, kare kayıp),
h=1, HLN. Holm üç ikili test üzerinde (aile), α = 0,05, çift yönlü. Bu süreç torch yüklemez
(macOS libomp çakışması).

Çıktı: reports/tables/dm_tests.csv ((split, family, h) ile upsert; aile adları `boost_*`)

    python scripts/dm_boosting.py --eval-id EVAL-007
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dm_tests import ALPHA, DEFAULT_OUT, category, upsert  # noqa: E402
from reproduce_baseline import BENCHMARK_CSV, CHECKPOINTS, TOL, prepare_catboost, prepare_features  # noqa: E402

from pecan_forecasting.data import FEATURE_SETS, chronological_split, load_eda_dataset  # noqa: E402
from pecan_forecasting.metrics import grouped_dm, holm_adjust, rmse  # noqa: E402

PAIRS = [("lgb", "xgb"), ("lgb", "catboost"), ("xgb", "catboost")]
NAMES = {"lgb": "LightGBM_B", "xgb": "XGBoost_B", "catboost": "CatBoost_B"}
KEY_LAGS = ["lag_672", "roll_mean_672"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-id", required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def boosting_predictions() -> pd.DataFrame:
    """Tam test kümesinde üç modelin h=1 tahmini; anahtar (dataid, ts_utc) = hedef zamanı."""
    import xgboost as xgb
    from catboost import CatBoostRegressor

    expected = pd.read_csv(BENCHMARK_CSV).set_index("model")
    df = load_eda_dataset(drop_flag2=True)
    train_df, _, test_df = chronological_split(df)
    feat = FEATURE_SETS["B_tight"]

    _, _, feat_cols, imputer = prepare_features(train_df, feat)
    X_test, y_test, _, _ = prepare_features(test_df, feat, fit_imputer=imputer)
    keys = test_df.dropna(subset=KEY_LAGS)[["dataid", "ts_utc"]].reset_index(drop=True)
    if len(keys) != len(y_test):
        raise ValueError("Anahtar ve tahmin satırları hizalı değil.")

    booster = xgb.Booster()
    booster.load_model(str(CHECKPOINTS / "xgb_B.ubj"))
    best_iter = int(expected.loc["XGBoost_B", "best_params"].split("=")[1])
    pred_xgb = booster.predict(xgb.DMatrix(X_test, feature_names=feat_cols), iteration_range=(0, best_iter + 1))

    lgb_model = joblib.load(CHECKPOINTS / "lgb_B.pkl")
    pred_lgb = lgb_model.predict(X_test, num_iteration=lgb_model.best_iteration)

    imp_cb = prepare_catboost(train_df, feat)[3]
    X_cb, y_cb, _, _ = prepare_catboost(test_df, feat, fit_imputer=imp_cb)
    if not np.array_equal(y_cb, y_test):
        raise ValueError("CatBoost satırları öbür modellerle aynı değil.")
    cb = CatBoostRegressor()
    cb.load_model(str(CHECKPOINTS / "catboost_B.cbm"))
    pred_cb = cb.predict(X_cb)

    preds = keys.assign(y=y_test.astype(np.float64), lgb=pred_lgb, xgb=pred_xgb, catboost=pred_cb)
    for col, name in NAMES.items():
        got, want = rmse(preds["y"], preds[col]), float(expected.loc[name, "rmse"])
        print(f"[repro] {name}: RMSE {got:.6f} (benchmark {want:.6f})")
        if abs(got - want) > TOL["rmse"]:
            raise ValueError(f"{name} RMSE benchmark'tan sapıyor: {got:.6f} vs {want:.6f}")
    return preds


def main() -> None:
    args = parse_args()
    preds = boosting_predictions()
    print(f"[veri] test: {len(preds):,} satır | {preds['dataid'].nunique()} hane")

    preds["day_utc"] = pd.to_datetime(preds["ts_utc"], utc=True).dt.floor("D")
    tables = []
    # Zaman damgası ortalaması + günlük sağlamlık (§5): ≤ 0,003'lük farklar için asıl gerekçe bu
    for by, suffix, agg in [("ts_utc", "", "target_utc"), ("day_utc", "_daily", "day_utc")]:
        rows = []
        for m1, m2 in PAIRS:
            result = grouped_dm(preds, m1, m2, by=by, h=1, power=2)
            rows.append({
                "family": f"boost_{m1}_{m2}{suffix}", "model_1": NAMES[m1], "model_2": NAMES[m2],
                "loss": "squared", "aggregation": agg, "h": 1, **result,
            })
        t = pd.DataFrame(rows)
        t["p_holm"] = holm_adjust(t["p_value"])   # aile = üç ikili test, toplama düzeyi başına
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table["reject_05"] = table["p_holm"] < ALPHA
    table["category"] = [category(r, d) for r, d in zip(table["reject_05"], table["mean_loss_diff"])]
    table.insert(0, "eval_id", args.eval_id)
    table.insert(0, "split", "test")
    cols = ["family", "n", "mean_loss_diff", "dm_stat", "p_value", "p_holm", "category"]
    print(table[cols].to_string(index=False))
    for m1, m2 in PAIRS:   # çelişkide tutucu olan (reddetmeyen) yazılır
        cats = table.loc[table["family"].str.startswith(f"boost_{m1}_{m2}"), "category"].unique()
        print(f"[sonuç] {NAMES[m1]} – {NAMES[m2]}: {cats[0] if len(cats) == 1 else 'ayırt edilemez'}")
    upsert(args.out, table)
    print("[bitti]", args.out)


if __name__ == "__main__":
    main()
