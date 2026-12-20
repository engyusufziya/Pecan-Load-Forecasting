#!/usr/bin/env python3
"""XAI-003: CNN-TFT attention profili (ADR-005 adım 2).

Tahmin yalnız son zaman adımının çıkışından üretilir; bu yüzden açıklanan, son sorgunun 96
anahtar üzerindeki (baş ortalamalı) ağırlığıdır (`last_query_attention`). Küme val'dir: VSN
(XAI-001) ile aynı dönem, yalnız girdi; hedef ve metrik yoktur. Veri yolu ve ölçek denetimi
`explain_vsn.py` ile aynıdır.

Çıktılar:
    reports/tables/attention_profile.csv   geri adım k (0 = çapa satırı) başına: mean, p10, p90
    reports/tables/attention_by_hour.csv   çapa saati (Austin yerel) × geri adım ortalaması
    reports/figures/attention_profile.png  (a) profil + p10–p90, (b) saat × geri adım ısı haritası

    python scripts/explain_attention.py --run-dir "<Drive>/pecan/runs/DL-001"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_hybrid import check_preprocess  # noqa: E402
from fidelity import check_frozen  # noqa: E402
from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.explainability import last_query_attention, plot_attention_profile  # noqa: E402
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.segments import LOCAL_TZ  # noqa: E402
from pecan_forecasting.sequences import WindowDataset, prepare_panel, split_anchors, window_anchors  # noqa: E402
from pecan_forecasting.trainer import get_device, set_seed  # noqa: E402

TABLES = ROOT / "reports" / "tables"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    check_frozen(args.run_dir)
    set_seed(args.seed)
    device = get_device(args.device)

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    config = ckpt["config"]
    lookback, horizon = config["lookback"], config["horizon"]
    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[config["feature_set"]])
    check_preprocess(panel, joblib.load(args.run_dir / "preprocess.joblib"))
    anchors = window_anchors(panel.ts, panel.groups, panel.anchor_ok, lookback, horizon)
    sel = split_anchors(anchors, panel.ts, horizon)[args.split]

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=lookback, horizon=horizon, quantiles=config["quantiles"]
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    t_start = time.perf_counter()
    ds = WindowDataset(panel.features, panel.target, sel, lookback, horizon)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    w = np.concatenate([last_query_attention(model, x, str(device)) for x, _ in loader]).astype(np.float64)
    print(f"[süre] {args.split}: {len(w):,} pencere {time.perf_counter() - t_start:.1f} sn")
    if not np.allclose(w.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("Son sorgu ağırlıklarının toplamı 1 değil.")

    w = w[:, ::-1]  # pencere sırası → geri adım sırası (k = 0 çapa satırı)
    hour = pd.DatetimeIndex(panel.ts[sel]).tz_convert(LOCAL_TZ).hour.to_numpy()
    by_hour = np.stack([w[hour == h].mean(axis=0) for h in range(24)])
    mean = w.mean(axis=0)
    p10, p90 = np.percentile(w, [10, 90], axis=0)

    k = np.arange(lookback)
    pd.DataFrame({"steps_back": k, "mean": mean, "p10": p10, "p90": p90}).to_csv(
        TABLES / "attention_profile.csv", index=False, float_format="%.6f")
    pd.DataFrame(by_hour, index=pd.Index(range(24), name="local_hour"), columns=[f"k{i}" for i in k]).to_csv(
        TABLES / "attention_by_hour.csv", float_format="%.6f")
    n_text = f"{len(w):,}".replace(",", ".")
    plot_attention_profile(mean, p10, p90, by_hour,
                           subtitle=f"{args.run_dir.name} best.pt, {args.split}, {n_text} pencere; baş ortalamalı")

    top = np.argsort(mean)[::-1][:8]
    print(f"[eşit pay] 1/{lookback} = {1 / lookback:.4f} | üstünde {(mean > 1 / lookback).sum()} adım")
    print("[en yüksek 8 geri adım] " + ", ".join(f"k={i} ({mean[i]:.4f})" for i in top))
    for lo, hi in [(0, 4), (0, 16), (88, 96)]:
        print(f"[pay k={lo}…{hi - 1}] {mean[lo:hi].sum():.4f}")
    print("[bitti]", TABLES / "attention_profile.csv")


if __name__ == "__main__":
    main()
