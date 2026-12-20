#!/usr/bin/env python3
"""CNN-TFT değerlendirmesi: best.pt → ADR-013 §4 metrikleri (yalnız inference).

Eğitimdeki veri yolu (`prepare_panel` → `window_anchors` → `split_anchors`) yeniden kurulur;
ölçek `preprocess.joblib` ile karşılaştırılarak aynı veri/scaler doğrulanır.
Raporlanan metrikler sıralı kuantillerle, kesişme oranı ham tahminle hesaplanır.

Çıktılar:
    reports/tables/dl_metrics.csv     ufuk başına + havuzlanmış satırlar; (run_id, split, epoch) ile upsert
    <run-dir>/preds_<split>.parquet   pencere × ufuk tahminleri (DM §5 ve segmentler §6 bunu okur)
    <run-dir>/eval_<split>.json       ortam, süre, tutarlılık kontrolü

Test kümesi final model başına bir kez kullanılır (ADR-013 §8): `--split test` için
`--confirm-test` gerekir ve aynı run_id'nin test satırı varsa betik reddeder.

Süre ölçümü (CSV'ye yazmaz):
    python scripts/evaluate_hybrid.py --run-dir "<Drive>/pecan/runs/DL-001" --max-batches 20
Tam val:
    python scripts/evaluate_hybrid.py --run-dir "<Drive>/pecan/runs/DL-001"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.metrics import horizon_report, rmse  # noqa: E402
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.sequences import (  # noqa: E402
    WindowDataset,
    prepare_panel,
    split_anchors,
    window_anchors,
)
from pecan_forecasting.trainer import get_device, set_seed  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "tables" / "dl_metrics.csv"
KEY = ["run_id", "split", "epoch"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="best.pt + preprocess.joblib klasörü.")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--confirm-test", action="store_true", help="Test kümesi yalnız bilinçli olarak, bir kez.")
    p.add_argument("--data", type=Path, default=None, help="15min_eda.parquet yolu (varsayılan: data/parquet/).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-batches", type=int, default=None, help="Yalnız süre ölçümü; dosya yazılmaz.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def check_test_allowed(
    split: str, confirm_test: bool, out: Path, run_id: str, max_batches: int | None = None
) -> None:
    """Test kümesi ikinci kez ya da onaysız değerlendirilemez (ADR-013 §8)."""
    if split != "test":
        return
    if max_batches is not None:
        # Kısmi test bakışı CSV'ye yazılmadan kayıt dışı kalırdı (R6a denetimi, Tur 4)
        raise RuntimeError("Test kümesinde --max-batches kullanılmaz; süre ölçümü val'de yapılır.")
    if not confirm_test:
        raise RuntimeError("Test kümesi --confirm-test olmadan değerlendirilmez (ADR-013 §8).")
    if out.exists():
        done = pd.read_csv(out, dtype={"run_id": str})
        if ((done["run_id"] == run_id) & (done["split"] == "test")).any():
            raise RuntimeError(f"{run_id} için test zaten değerlendirilmiş ({out}); ikinci kez yapılmaz.")


def check_preprocess(panel, saved: dict) -> None:
    """Yeniden kurulan panel eğitimdekiyle aynı öznitelik ve ölçeği taşımalı."""
    if panel.feature_names != saved["feature_names"]:
        raise ValueError("Öznitelik listesi eğitimdekinden farklı.")
    for name in ("feature_scaler", "target_scaler"):
        new, old = getattr(panel, name), saved[name]
        if not (np.allclose(new.mean_, old.mean_) and np.allclose(new.scale_, old.scale_)):
            raise ValueError(f"{name} eğitimdekinden farklı: veri ya da split değişmiş.")
    # Train medyanları da aynı olmalı (R1/R6a denetimi, Tur 4)
    if not np.allclose(panel.imputer.statistics_, saved["imputer"].statistics_, equal_nan=True):
        raise ValueError("imputer medyanları eğitimdekinden farklı: veri ya da split değişmiş.")


@torch.no_grad()
def predict_windows(
    model: torch.nn.Module,
    features: np.ndarray,
    target: np.ndarray,
    anchors: np.ndarray,
    lookback: int,
    horizon: int,
    target_mean: float,
    target_std: float,
    device: torch.device,
    batch_size: int = 1024,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Çapalar için tahmin; çıktılar kW (float64).

    `features` parametre olarak alınır: sadakat sınaması (ADR-013 §7a) permüte edilmiş
    öznitelikle aynı fonksiyonu çağırır.

    Returns:
        y [n, H], q_raw [n, H, Q], y_persist [n] = y(t0) = target[a − 1], n.
        Pencere a − lookback + 1'den başlayıp kesintisiz olduğu için a − 1 aynı hanededir.
    """
    ds = WindowDataset(features, target, anchors, lookback, horizon)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()
    preds, trues = [], []
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        preds.append(model(x.to(device)).cpu().numpy())
        trues.append(y.numpy())

    pred = np.concatenate(preds).astype(np.float64)
    true = np.concatenate(trues).astype(np.float64)
    n = len(true)
    persist = np.asarray(target, dtype=np.float64)[np.asarray(anchors[:n]) - 1]

    def kw(a: np.ndarray) -> np.ndarray:
        return a * target_std + target_mean

    return kw(true), kw(pred), kw(persist), n


def upsert(out: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Aynı (run_id, split, epoch) satırları yenisiyle değiştirilir; tekrar koşu çoğaltmaz."""
    if out.exists():
        old = pd.read_csv(out, dtype={"run_id": str, "horizon": str})
        same = old.set_index(KEY).index.isin(rows.set_index(KEY).index)
        rows = pd.concat([old[~same], rows], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    return rows


def predictions_frame(panel, anchors, y, q_raw, persist, quantiles) -> pd.DataFrame:
    """Uzun biçim: pencere × ufuk; anahtar (dataid, t0_utc) ortak küme ve DM içindir."""
    n, horizon = y.shape
    a = np.asarray(anchors[:n])
    frame = {
        "dataid": np.repeat(panel.groups[a], horizon),
        "t0_utc": np.repeat(panel.ts[a - 1], horizon),
        "h": np.tile(np.arange(1, horizon + 1), n),
        "target_utc": panel.ts[(a[:, None] + np.arange(horizon)).ravel()],
        "y": y.ravel(),
        "y_persist": np.repeat(persist, horizon),
    }
    for i, q in enumerate(quantiles):
        frame[f"q{round(q * 100)}_raw"] = q_raw[..., i].ravel()
    return pd.DataFrame(frame)


def main() -> None:
    args = parse_args()
    run_id = args.run_dir.name
    check_test_allowed(args.split, args.confirm_test, args.out, run_id, args.max_batches)
    set_seed(args.seed)
    device = get_device(args.device)

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    config = ckpt["config"]
    lookback, horizon, quantiles = config["lookback"], config["horizon"], config["quantiles"]

    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[config["feature_set"]])
    check_preprocess(panel, joblib.load(args.run_dir / "preprocess.joblib"))
    anchors = window_anchors(panel.ts, panel.groups, panel.anchor_ok, lookback, horizon)
    sel = split_anchors(anchors, panel.ts, horizon)[args.split]
    if not np.isfinite(panel.target[sel]).all():
        raise ValueError("Seçilen çapalarda hedef NaN.")

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=lookback, horizon=horizon, quantiles=quantiles
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[veri] {args.split}: {len(sel):,} pencere | best epoch {ckpt['epoch']} | cihaz {device}")

    t_start = time.perf_counter()
    y, q_raw, persist, n = predict_windows(
        model, panel.features, panel.target, sel, lookback, horizon,
        float(panel.target_scaler.mean_[0]), float(panel.target_scaler.scale_[0]),
        device, args.batch_size, args.max_batches,
    )
    seconds = time.perf_counter() - t_start
    n_batches = -(-n // args.batch_size)
    full_min = seconds / n_batches * -(-len(sel) // args.batch_size) / 60
    print(f"[süre] {n:,} pencere {seconds:.1f} sn → tam {args.split} ≈ {full_min:.1f} dk")

    report = horizon_report(y, q_raw, persist, quantiles)
    pooled = report.set_index("horizon").loc["pooled"]
    print(report[["horizon", "n", "rmse", "mae", "wape", "skill", "coverage_80", "crossing_rate_raw"]]
          .to_string(index=False))
    if args.max_batches is not None:
        print("[süre ölçümü] --max-batches verildi; dosya yazılmadı.")
        return

    meta = pd.DataFrame(
        {"run_id": run_id, "split": args.split, "epoch": ckpt["epoch"], "anchor_set": "cnn_tft"},
        index=report.index,
    )
    upsert(args.out, pd.concat([meta, report], axis=1))
    predictions_frame(panel, sel, y, q_raw, persist, quantiles).to_parquet(
        args.run_dir / f"preds_{args.split}.parquet", index=False
    )

    summary = {
        "run_id": run_id,
        "split": args.split,
        "best_epoch": ckpt["epoch"],
        "n_windows": n,
        "seconds": round(seconds, 1),
        "device": str(device),
        "torch": torch.__version__,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Eğitimdeki val ölçümü ham q50 kullanır: tutarlılık ham q50 RMSE ve kesişmeyle denetlenir
        "pooled_rmse_sorted": float(pooled["rmse"]),
        "pooled_rmse_raw_q50": rmse(y.ravel(), q_raw[..., quantiles.index(0.5)].ravel()),
        "pooled_crossing_raw": float(pooled["crossing_rate_raw"]),
        "train_time_val": ckpt.get("val") if args.split == "val" else None,
    }
    (args.run_dir / f"eval_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print("[bitti]", args.out, "|", args.run_dir / f"preds_{args.split}.parquet")


if __name__ == "__main__":
    main()
