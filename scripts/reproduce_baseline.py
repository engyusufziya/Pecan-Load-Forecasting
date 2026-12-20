"""Baseline yeniden üretilebilirlik doğrulaması (Faz 1 — Konsolidasyon; güncel koşu REPRO-002).

Kayıtlı checkpoint'lerden (xgb_B.ubj, lgb_B.pkl, catboost_B.cbm) test metriklerini
yeniden hesaplar ve `reports/tables/model_benchmark.csv` ile karşılaştırır.
Naive baseline'lar (Persistence, SeasonalNaive) deterministik olarak yeniden üretilir.

Veri hazırlığı `notebooks/04_baseline_model.ipynb` hücre 6/18 ile birebir aynıdır
(season one-hot / CatBoost native, SimpleImputer median train-fit, lag_672 dropna).

Ridge / ElasticNet / RandomForest checkpoint'lenmediği için kapsam dışıdır
(yeniden üretimleri yeniden eğitim gerektirir — deney loguna not düşülmüştür).

Kullanım:
    .venv/bin/python scripts/reproduce_baseline.py
Çıkış kodu: tüm karşılaştırmalar tolerans içindeyse 0, aksi halde 1.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sklearn.impute import SimpleImputer  # noqa: E402

from pecan_forecasting.data import FEATURE_SETS, TARGET, chronological_split, load_eda_dataset  # noqa: E402
from pecan_forecasting.metrics import regression_report  # noqa: E402

CHECKPOINTS = PROJECT_ROOT / "checkpoints"
BENCHMARK_CSV = PROJECT_ROOT / "reports" / "tables" / "model_benchmark.csv"
MAPE_EPS = 0.1

# Tolerans: metrikler CSV'de 6 haneye yuvarlı; float32 hattı + platform farkı payı
TOL = {"rmse": 1e-3, "mae": 1e-3, "r2": 1e-3, "smape": 0.05}


# ─────────────────────────────────────────────
# Notebook 04 ile birebir aynı feature hazırlığı
# ─────────────────────────────────────────────

def prepare_features(data: pd.DataFrame, feat_cols: list[str], fit_imputer=None):
    """Hücre 6 kopyası: season one-hot, lag_672/roll_mean_672 dropna, median impute."""
    data = data.copy()

    if "season" in feat_cols and "season" in data.columns:
        dummies = pd.get_dummies(data["season"], prefix="season", dtype="float32")
        data = pd.concat([data, dummies], axis=1)
        feat_adjusted = [c for c in feat_cols if c != "season"] + list(dummies.columns)
    else:
        feat_adjusted = feat_cols

    feat_adjusted = [c for c in feat_adjusted if c in data.columns]

    key_lags = [c for c in ["lag_672", "roll_mean_672"] if c in data.columns]
    if key_lags:
        data = data.dropna(subset=key_lags)

    X = data[feat_adjusted].astype("float32")
    y = data[TARGET].astype("float32")

    if fit_imputer is None:
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X)
    else:
        imputer = fit_imputer
        X_imp = imputer.transform(X)

    return X_imp, y.values, feat_adjusted, imputer


def prepare_catboost(data: pd.DataFrame, feat_cols_base: list, fit_imputer=None):
    """Hücre 18 kopyası: season native string, diğerleri median impute float32."""
    data = data.copy()
    key_lags = [c for c in ["lag_672", "roll_mean_672"] if c in data.columns]
    if key_lags:
        data = data.dropna(subset=key_lags)

    if "season" in data.columns:
        data["season"] = data["season"].astype(str)

    feat_in_data = [c for c in feat_cols_base if c in data.columns]
    num_feat = [c for c in feat_in_data if c != "season"]
    has_season = "season" in feat_in_data

    if fit_imputer is None:
        imputer_cb = SimpleImputer(strategy="median")
        X_num = imputer_cb.fit_transform(data[num_feat].astype("float32"))
    else:
        imputer_cb = fit_imputer
        X_num = imputer_cb.transform(data[num_feat].astype("float32"))

    X_out = pd.DataFrame(X_num, columns=num_feat, index=data.index)
    if has_season:
        X_out["season"] = data["season"].values

    feat_out = num_feat + (["season"] if has_season else [])
    y_out = data[TARGET].astype("float32").values
    return X_out, y_out, feat_out, imputer_cb


# ─────────────────────────────────────────────
# Doğrulama koşusu
# ─────────────────────────────────────────────

def compare(label: str, reproduced: dict, expected: pd.Series) -> tuple[bool, list[str]]:
    problems = []
    # NaN farkı `diff > tol`'u False yapıp sessizce geçiyordu; satır sayısı da sınanmıyordu (R6b/R4 denetimi, Tur 4)
    if int(reproduced["n_test"]) != int(expected["n_test"]):
        problems.append(f"n_test: repro={int(reproduced['n_test'])} csv={int(expected['n_test'])}")
    for metric, tol in TOL.items():
        got, want = float(reproduced[metric]), float(expected[metric])
        if not (np.isfinite(got) and np.isfinite(want)):
            problems.append(f"{metric}: sonlu değil (repro={got} csv={want})")
            continue
        diff = abs(got - want)
        if diff > tol:
            problems.append(f"{metric}: repro={got:.6f} csv={want:.6f} Δ={diff:.6f}")
    return (not problems), problems


def main() -> int:
    t_start = time.time()
    expected_df = pd.read_csv(BENCHMARK_CSV).set_index("model")

    print("=" * 70)
    print("BASELINE YENİDEN ÜRETİLEBİLİRLİK DOĞRULAMASI (REPRO-002)")
    print("=" * 70)

    df = load_eda_dataset(drop_flag2=True)
    train_df, val_df, test_df = chronological_split(df)

    FEAT_B = FEATURE_SETS["B_tight"]
    X_train_B, y_train, feat_cols_B, imputer_B = prepare_features(train_df, FEAT_B)
    X_test_B, y_test, _, _ = prepare_features(test_df, FEAT_B, fit_imputer=imputer_B)
    print(f"[hazırlık] X_train_B={X_train_B.shape}  X_test_B={X_test_B.shape}")

    results: list[tuple[str, bool, list[str]]] = []

    # --- Persistence (lag_1) ---
    t = test_df.dropna(subset=["lag_1", "net_load"])
    rpt = regression_report(t["net_load"].values, t["lag_1"].values,
                            label="Persistence_lag1_B", mape_eps=MAPE_EPS)
    results.append(("Persistence_lag1_B", *compare("Persistence_lag1_B", rpt,
                                                   expected_df.loc["Persistence_lag1_B"])))

    # --- Seasonal Naive (lag_672) ---
    t = test_df.dropna(subset=["lag_672", "net_load"])
    rpt = regression_report(t["net_load"].values, t["lag_672"].values,
                            label="SeasonalNaive_lag672_B", mape_eps=MAPE_EPS)
    results.append(("SeasonalNaive_lag672_B", *compare("SeasonalNaive_lag672_B", rpt,
                                                       expected_df.loc["SeasonalNaive_lag672_B"])))

    # --- XGBoost (checkpoints/xgb_B.ubj) ---
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(str(CHECKPOINTS / "xgb_B.ubj"))
    dtest = xgb.DMatrix(X_test_B, feature_names=feat_cols_B)
    best_iter = int(expected_df.loc["XGBoost_B", "best_params"].split("=")[1])  # "best_iter=N"
    y_hat = booster.predict(dtest, iteration_range=(0, best_iter + 1))
    rpt = regression_report(y_test, y_hat, label="XGBoost_B", mape_eps=MAPE_EPS)
    results.append(("XGBoost_B", *compare("XGBoost_B", rpt, expected_df.loc["XGBoost_B"])))

    # --- LightGBM (checkpoints/lgb_B.pkl) ---
    import joblib
    lgb_model = joblib.load(CHECKPOINTS / "lgb_B.pkl")
    y_hat = lgb_model.predict(X_test_B, num_iteration=lgb_model.best_iteration)
    rpt = regression_report(y_test, y_hat, label="LightGBM_B", mape_eps=MAPE_EPS)
    results.append(("LightGBM_B", *compare("LightGBM_B", rpt, expected_df.loc["LightGBM_B"])))

    # --- CatBoost (checkpoints/catboost_B.cbm) ---
    from catboost import CatBoostRegressor
    imp_cb_train = prepare_catboost(train_df, FEAT_B)[3]
    X_te_cb, y_te_cb, _, _ = prepare_catboost(test_df, FEAT_B, fit_imputer=imp_cb_train)
    cb_model = CatBoostRegressor()
    cb_model.load_model(str(CHECKPOINTS / "catboost_B.cbm"))
    y_hat = cb_model.predict(X_te_cb)
    rpt = regression_report(y_te_cb, y_hat, label="CatBoost_B", mape_eps=MAPE_EPS)
    results.append(("CatBoost_B", *compare("CatBoost_B", rpt, expected_df.loc["CatBoost_B"])))

    # --- Rapor ---
    print("\n" + "=" * 70)
    all_ok = True
    for label, ok, problems in results:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"{status}  {label}")
        for p in problems:
            print(f"        {p}")
        all_ok &= ok
    print("=" * 70)
    print(f"Süre: {time.time() - t_start:.1f}s | Sonuç: {'TÜMÜ TOLERANS İÇİNDE' if all_ok else 'SAPMA VAR'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
