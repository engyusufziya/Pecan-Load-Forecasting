#!/usr/bin/env python3
"""Çok ufuklu baseline'lar + CNN-TFT, ortak (hane, t0) kümesinde (ADR-013 §1–4).

Modeller: persistence, SN_lag96, LightGBM direct (h = 1…4, ufuk başına bir model,
BASE-018 parametreleri), CNN-TFT (`evaluate_hybrid.py`'nin `preds_<split>.parquet`'i).
Ortak küme = CNN-TFT çapaları ∩ LightGBM satırları ∩ geçerli naive tahminler.

LightGBM direct yalnız `--split val` koşusunda eğitilir ve `checkpoints/lgb_direct_h{h}.pkl`'ye
yazılır; test koşusu bu dosyaları yükler. h=1 modeli `lgb_B.pkl` (BASE-018) ile karşılaştırılır:
best_iter ya da tahminler farklıysa betik durur (hat BASE-018'den sapmış demektir). Testte
karşılaştırma tam test kümesinde yapılır; n ve RMSE de `model_benchmark.csv`'deki BASE-018 satırına
(0,5051) eşit olmalıdır. Kontrol hiçbir dosya yazılmadan önce koşar.

Çıktılar:
    reports/tables/horizon_benchmark.csv             dl_metrics.csv sütunları + `model`; upsert
    data/processed/preds_<split>_common.parquet      DM (§5) ve segment (§6) girdisi
    data/processed/baselines_<split>.json            ortam, süre, best_iter, kontroller

Test kümesi bir kez kullanılır (ADR-013 §8): `--split test` için `--confirm-test` gerekir;
tabloda test satırı varsa betik reddeder.

Val:
    python scripts/evaluate_baselines.py --cnn-run-dir "<Drive>/pecan/runs/DL-001" --eval-id EVAL-002
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.data import (  # noqa: E402
    FEATURE_SETS,
    TRAIN_END,
    VAL_END,
    chronological_split,
    load_eda_dataset,
)
from pecan_forecasting.metrics import horizon_report, point_horizon_report, rmse, sort_quantiles  # noqa: E402
from pecan_forecasting.multihorizon import (  # noqa: E402
    ES_ROUNDS,
    LGB_PARAMS,
    NUM_BOOST_ROUND,
    anchor_arrays,
    common_mask,
    direct_targets,
    lookup,
    naive_forecasts,
    prepare_rows,
    row_positions,
    target_lookup,
)
from pecan_forecasting.sequences import STEP  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "tables" / "horizon_benchmark.csv"
BENCHMARK_CSV = ROOT / "reports" / "tables" / "model_benchmark.csv"   # BASE-018 test n ve RMSE
PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
HORIZON = 4
QUANTILES = [0.1, 0.5, 0.9]
KEY = ["model", "run_id", "split", "anchor_set"]
COLUMNS = [
    "model", "run_id", "split", "epoch", "anchor_set", "horizon", "n", "rmse", "mae", "wape",
    "rmse_persistence", "skill", "pinball_q10", "pinball_q50", "pinball_q90", "coverage_80",
    "width_80", "crossing_rate_raw", "smape", "mape_eps",
]
H1_TOL = 1e-6
RMSE_TOL = H1_TOL + 5e-7   # tahmin farkı RMSE'yi en çok H1_TOL kaydırır; CSV 6 haneye yuvarlı


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cnn-run-dir", type=Path, required=True, help="preds_<split>.parquet + eval_<split>.json.")
    p.add_argument("--eval-id", required=True, help="Bu değerlendirmenin deney kimliği (ör. EVAL-002).")
    p.add_argument("--lgb-id", default="BASE-024", help="LightGBM direct eğitiminin deney kimliği.")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--confirm-test", action="store_true", help="Test kümesi yalnız bilinçli olarak, bir kez.")
    p.add_argument("--data", type=Path, default=None, help="15min_eda.parquet yolu (varsayılan: data/parquet/).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def check_test_allowed(split: str, confirm_test: bool, out: Path) -> None:
    """Test kümesi ikinci kez ya da onaysız değerlendirilemez (ADR-013 §8)."""
    if split != "test":
        return
    if not confirm_test:
        raise RuntimeError("Test kümesi --confirm-test olmadan değerlendirilmez (ADR-013 §8).")
    if out.exists() and (pd.read_csv(out)["split"] == "test").any():
        raise RuntimeError(f"Test zaten değerlendirilmiş ({out}); ikinci kez yapılmaz.")


def train_direct(X_tr, k_tr, X_va, k_va, y_lookup, feature_names, h: int) -> tuple[lgb.Booster, dict]:
    """Ufuk h için LightGBM direct; erken durdurma val çiftlerinde (BASE-018 ile aynı)."""
    y_tr, ok_tr = direct_targets(k_tr, y_lookup, h, TRAIN_END)
    y_va, ok_va = direct_targets(k_va, y_lookup, h, VAL_END)
    d_tr = lgb.Dataset(X_tr[ok_tr], label=y_tr[ok_tr], feature_name=feature_names)
    d_va = lgb.Dataset(X_va[ok_va], label=y_va[ok_va], feature_name=feature_names, reference=d_tr)
    t = time.perf_counter()
    model = lgb.train(
        LGB_PARAMS, d_tr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[d_va],
        callbacks=[lgb.early_stopping(stopping_rounds=ES_ROUNDS, verbose=False)],
    )
    info = {"h": h, "n_train": int(ok_tr.sum()), "n_val": int(ok_va.sum()),
            "best_iter": model.best_iteration, "fit_seconds": round(time.perf_counter() - t, 1)}
    print(f"[lgb h={h}] train {info['n_train']:,} | val {info['n_val']:,} | "
          f"best_iter {info['best_iter']} | {info['fit_seconds']} sn")
    return model, info


def check_h1(model: lgb.Booster, X: np.ndarray, y: np.ndarray | None = None) -> dict:
    """h=1 direct = BASE-018 olmalı: aynı best_iter, aynı tahmin.

    Testte `y` de verilir ve X tam test kümesidir: n ve RMSE `model_benchmark.csv`'deki BASE-018
    satırına eşit olmalı (ADR-013 notu, 22 Kas akşam). Tahmin karşılaştırması iki modeli aynı X'te
    sınar; öznitelik ya da satır hattındaki bir sapmayı yalnız n ve RMSE yakalar.
    """
    ref = joblib.load(CHECKPOINTS / "lgb_B.pkl")
    pred = model.predict(X, num_iteration=model.best_iteration)
    diff = float(np.abs(pred - ref.predict(X, num_iteration=ref.best_iteration)).max())
    result = {"best_iter": model.best_iteration, "best_iter_base018": ref.best_iteration,
              "max_abs_pred_diff": diff}
    ok = model.best_iteration == ref.best_iteration and diff <= H1_TOL
    if y is not None:
        base = pd.read_csv(BENCHMARK_CSV).set_index("model").loc["LightGBM_B"]
        valid = np.isfinite(y)                          # regression_report gibi: NaN hedef sayılmaz
        result.update({"n": int(valid.sum()), "n_base018": int(base["n_test"]),
                       "rmse": rmse(y[valid], pred[valid]), "rmse_base018": float(base["rmse"])})
        same_rows = result["n"] == result["n_base018"]
        same_rmse = abs(result["rmse"] - result["rmse_base018"]) <= RMSE_TOL
        ok = ok and same_rows and same_rmse
    if not ok:
        raise RuntimeError(f"h=1 direct BASE-018'i yeniden üretmedi: {result}")
    msg = f"[h=1 kontrol] BASE-018 ile aynı: best_iter {ref.best_iteration}, maks fark {diff:.2e}"
    if y is not None:
        msg += f", n {result['n']:,}, RMSE {result['rmse']:.6f} (BASE-018 {result['rmse_base018']})"
    print(msg)
    return result


def upsert(out: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Aynı (model, run_id, split, anchor_set) satırları yenisiyle değiştirilir."""
    if out.exists():
        old = pd.read_csv(out, dtype={"run_id": str, "horizon": str})
        same = old.set_index(KEY).index.isin(rows.set_index(KEY).index)
        rows = pd.concat([old[~same], rows], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    return rows


def labeled(report: pd.DataFrame, model: str, run_id: str, split: str, epoch=None) -> pd.DataFrame:
    meta = {"model": model, "run_id": run_id, "split": split, "epoch": epoch, "anchor_set": "common"}
    return report.assign(**meta).reindex(columns=COLUMNS)


def main() -> None:
    args = parse_args()
    check_test_allowed(args.split, args.confirm_test, args.out)
    t_start = time.perf_counter()

    df = load_eda_dataset(args.data)
    train_df, val_df, test_df = chronological_split(df)
    feats = FEATURE_SETS["B_tight"]
    X_tr, k_tr, feature_names, imputer = prepare_rows(train_df, feats)
    X_va, k_va, _, _ = prepare_rows(val_df, feats, imputer)
    X_ev, k_ev = (X_va, k_va) if args.split == "val" else prepare_rows(test_df, feats, imputer)[:2]
    y_lookup = target_lookup(df)
    print(f"[satır] train {len(X_tr):,} | val {len(X_va):,} | {args.split} {len(X_ev):,}")

    # LightGBM direct: val'de eğit + kaydet, testte yükle; h=1 iki durumda da BASE-018 ile sınanır
    models, fit_info, h1_check = {}, [], None
    for h in range(1, HORIZON + 1):
        path = CHECKPOINTS / f"lgb_direct_h{h}.pkl"
        if args.split == "val":
            models[h], info = train_direct(X_tr, k_tr, X_va, k_va, y_lookup, feature_names, h)
            fit_info.append(info)
            if h == 1:
                h1_check = check_h1(models[h], X_va)
            joblib.dump(models[h], path)
        else:
            models[h] = joblib.load(path)
    if args.split == "test":                            # tam test kümesi; h=1 hedefi satırın kendisi
        h1_check = check_h1(models[1], X_ev, lookup(y_lookup, k_ev["dataid"], k_ev["ts_utc"]))

    # CNN-TFT çapaları ve ortak küme
    cnn = pd.read_parquet(args.cnn_run_dir / f"preds_{args.split}.parquet")
    cnn_meta = json.loads((args.cnn_run_dir / f"eval_{args.split}.json").read_text())
    anchors, y_cnn, persist_cnn, q_raw = anchor_arrays(cnn, HORIZON)
    y, persist, sn = naive_forecasts(anchors, y_lookup, HORIZON)

    pos = row_positions(k_ev, anchors["dataid"], pd.DatetimeIndex(anchors["t0_utc"]) + STEP)
    lgb_pred = np.full((len(anchors), HORIZON), np.nan)
    has_row = pos >= 0
    for h, model in models.items():
        lgb_pred[has_row, h - 1] = model.predict(X_ev[pos[has_row]], num_iteration=model.best_iteration)

    keep = common_mask(y, persist, sn, lgb_pred, q_raw)
    checks = {
        "n_cnn_anchors": len(anchors),
        "n_common": int(keep.sum()),
        "dropped_sn_missing": int((~np.isfinite(sn).all(axis=1)).sum()),
        "dropped_no_lgb_row": int((~has_row).sum()),
        "max_abs_y_diff_vs_cnn": float(np.nanmax(np.abs(y - y_cnn))),
        "max_abs_persist_diff_vs_cnn": float(np.nanmax(np.abs(persist - persist_cnn))),
    }
    if checks["max_abs_y_diff_vs_cnn"] > 1e-3 or checks["max_abs_persist_diff_vs_cnn"] > 1e-3:
        raise RuntimeError(f"Gerçek değer / persistence CNN-TFT tahmin dosyasıyla uyuşmuyor: {checks}")
    print(f"[ortak küme] {checks['n_common']:,} / {checks['n_cnn_anchors']:,} çapa "
          f"(SN eksik {checks['dropped_sn_missing']:,}, LightGBM satırı yok {checks['dropped_no_lgb_row']:,})")

    y, persist, sn, lgb_pred, q_raw = (a[keep] for a in (y, persist, sn, lgb_pred, q_raw))
    split = args.split
    report = pd.concat([
        labeled(point_horizon_report(y, np.repeat(persist[:, None], HORIZON, axis=1), persist),
                "Persistence", args.eval_id, split),
        labeled(point_horizon_report(y, sn, persist), "SeasonalNaive_lag96", args.eval_id, split),
        labeled(point_horizon_report(y, lgb_pred, persist), "LightGBM_direct", args.lgb_id, split),
        labeled(horizon_report(y, q_raw, persist, QUANTILES), "CNN-TFT",
                args.cnn_run_dir.name, split, cnn_meta["best_epoch"]),
    ], ignore_index=True)
    print(report.pivot(index="model", columns="horizon", values="rmse").round(4).to_string())
    upsert(args.out, report)

    a = anchors[keep].reset_index(drop=True)
    long = pd.DataFrame({
        "dataid": np.repeat(a["dataid"].to_numpy(), HORIZON),
        "t0_utc": np.repeat(a["t0_utc"].to_numpy(), HORIZON),
        "h": np.tile(np.arange(1, HORIZON + 1), len(a)),
    })
    long["target_utc"] = long["t0_utc"] + long["h"] * STEP
    q_sorted = sort_quantiles(q_raw)
    long = long.assign(
        y=y.ravel(), persistence=np.repeat(persist, HORIZON), sn_lag96=sn.ravel(),
        lgb_direct=lgb_pred.ravel(),
        **{f"cnn_q{round(q * 100)}": q_sorted[..., i].ravel() for i, q in enumerate(QUANTILES)},
    )
    PROCESSED.mkdir(parents=True, exist_ok=True)
    long.to_parquet(PROCESSED / f"preds_{split}_common.parquet", index=False)

    summary = {
        "eval_id": args.eval_id, "lgb_id": args.lgb_id, "split": split,
        "cnn_run": args.cnn_run_dir.name, "cnn_best_epoch": cnn_meta["best_epoch"],
        "lgb_fit": fit_info, "h1_check": h1_check, "checks": checks,
        "seconds": round(time.perf_counter() - t_start, 1),
        "lightgbm": lgb.__version__, "python": platform.python_version(),
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (PROCESSED / f"baselines_{split}.json").write_text(json.dumps(summary, indent=2))
    print(f"[bitti] {summary['seconds']} sn | {args.out} | {PROCESSED / f'preds_{split}_common.parquet'}")


if __name__ == "__main__":
    main()
