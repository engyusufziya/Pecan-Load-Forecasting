#!/usr/bin/env python3
"""XAI-001: CNN-TFT VSN değişken önemi (ADR-005 adım 1; ADR-013 §7a sadakat sınamasının sıralama girdisi).

Veri yolu `evaluate_hybrid.py` ile aynıdır (`prepare_panel` → `window_anchors` → `split_anchors`);
ölçek `preprocess.joblib` ile denetlenir. Model yalnız girdi pencerelerini görür; hedef ve metrik yoktur.
Sıralama val'de kurulur, sadakat sınaması testte bağımsız kalır (kullanıcı kararı, 22 Kas).

Önem = VSN softmax ağırlığının pencere ve zaman adımı ortalaması (`vsn_variable_importance`);
p10/p90, pencere başına zaman ortalamasının pencereler arası dağılımıdır. `cnn_local` bir girdi
kolonu değil, CNN dalının payıdır (`kind = cnn`); §7a'nın top-5'i yalnız `kind = feature`
satırlarından seçilir.

Çıktılar:
    reports/tables/vsn_importance.csv    46 satır: feature, weight_mean, p10, p90, rank, kind
    reports/figures/vsn_importance.png   sıralı çubuklar, p10–p90, cnn_local vurgulu, eşit pay 1/46

    python scripts/explain_vsn.py --run-dir "<Drive>/pecan/runs/DL-001"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # yalnız dosyaya çizilir

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_hybrid import check_preprocess  # noqa: E402  (aynı klasör, aynı ölçek denetimi)
from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.explainability import (  # noqa: E402
    FIGURES_DIR,
    plot_vsn_importance,
    vsn_variable_importance,
)
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.sequences import (  # noqa: E402
    WindowDataset,
    prepare_panel,
    split_anchors,
    window_anchors,
)
from pecan_forecasting.trainer import get_device, set_seed  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "tables" / "vsn_importance.csv"
SPLIT = "val"
CNN_NAME = "cnn_local"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="best.pt + preprocess.joblib klasörü.")
    p.add_argument("--data", type=Path, default=None, help="15min_eda.parquet yolu (varsayılan: data/parquet/).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def window_weights(
    model: torch.nn.Module,
    panel,
    anchors: np.ndarray,
    lookback: int,
    horizon: int,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[list[str], np.ndarray]:
    """Değişken adları (+ `cnn_local`) ve pencere başına zaman ortalamalı VSN ağırlığı [n, n_vars].

    Her batch `vsn_variable_importance` ile açıklanır; aynı forward geçişinin ağırlıkları
    (`model.vsn_weights`) pencere başına zaman üzerinden ortalanır. İki yolun ortalaması eşit
    olmalıdır: betik, testli fonksiyondan sapamaz.
    """
    # Hedef yalnız pencere kesimi için verilir; önem girdilerden hesaplanır
    ds = WindowDataset(panel.features, panel.target, anchors, lookback, horizon)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    names: list[str] = []
    total, per_window = 0.0, []
    for x, _ in loader:
        imp = vsn_variable_importance(model, panel.feature_names, x, device=str(device))
        names = list(imp)
        total = total + np.array(list(imp.values())) * len(x)
        per_window.append(model.vsn_weights.mean(dim=1).cpu().numpy())

    weights = np.concatenate(per_window).astype(np.float64)
    if not np.allclose(weights.mean(axis=0), total / len(weights), atol=1e-6):
        raise RuntimeError("Pencere ortalaması vsn_variable_importance ile uyuşmuyor.")
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Pencere ağırlıklarının toplamı 1 değil (VSN softmax).")
    return names, weights


def importance_table(names: list[str], weights: np.ndarray) -> pd.DataFrame:
    """Önem sırasıyla tablo; rank 1 = en büyük ortalama ağırlık, `cnn_local` da sıralanır."""
    p10, p90 = np.percentile(weights, [10, 90], axis=0)
    table = pd.DataFrame(
        {"feature": names, "weight_mean": weights.mean(axis=0), "p10": p10, "p90": p90}
    ).sort_values("weight_mean", ascending=False, ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["kind"] = np.where(table["feature"] == CNN_NAME, "cnn", "feature")
    return table


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    config = ckpt["config"]
    lookback, horizon = config["lookback"], config["horizon"]

    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[config["feature_set"]])
    check_preprocess(panel, joblib.load(args.run_dir / "preprocess.joblib"))
    anchors = window_anchors(panel.ts, panel.groups, panel.anchor_ok, lookback, horizon)
    sel = split_anchors(anchors, panel.ts, horizon)[SPLIT]

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=lookback, horizon=horizon, quantiles=config["quantiles"]
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[veri] {SPLIT}: {len(sel):,} pencere | best epoch {ckpt['epoch']} | cihaz {device}")

    t_start = time.perf_counter()
    names, weights = window_weights(model, panel, sel, lookback, horizon, device, args.batch_size)
    print(f"[süre] {len(weights):,} pencere {time.perf_counter() - t_start:.1f} sn")

    table = importance_table(names, weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    n_text = f"{len(weights):,}".replace(",", ".")
    plot_vsn_importance(
        dict(zip(table["feature"], table["weight_mean"])),
        spread=dict(zip(table["feature"], zip(table["p10"], table["p90"]))),
        subtitle=f"{args.run_dir.name} best.pt, {SPLIT}, {n_text} pencere; çubuk = ortalama",
    )

    uniform = 1 / len(table)
    cnn = table.set_index("feature").loc[CNN_NAME]
    top5 = table[table["kind"] == "feature"].head(5)
    print(f"[toplam] Σ weight_mean = {table['weight_mean'].sum():.6f} | eşit pay 1/{len(table)} = {uniform:.4f}")
    print(
        f"[cnn_local] pay {cnn['weight_mean']:.4f} (p10 {cnn['p10']:.4f}, p90 {cnn['p90']:.4f}) | "
        f"sıra {int(cnn['rank'])}/{len(table)} | eşit payın {cnn['weight_mean'] / uniform:.2f} katı"
    )
    print(f"[eşit payın üstünde] {(table['weight_mean'] > uniform).sum()} / {len(table)} değişken")
    print(f"[top-5 öznitelik, §7a girdisi] {', '.join(top5['feature'])} | toplam pay {top5['weight_mean'].sum():.4f}")
    print(table.to_string(index=False))
    print("[bitti]", args.out, "|", FIGURES_DIR / "vsn_importance.png")


if __name__ == "__main__":
    main()
