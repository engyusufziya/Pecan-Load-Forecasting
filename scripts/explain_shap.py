#!/usr/bin/env python3
"""XAI-004: CNN-TFT SHAP önemi (ADR-005 adım 3) ve VSN ile tutarlılık (ADR-013 §7b).

GradientExplainer (beklenen gradyanlar) q50'nin iki çıkışını açıklar: h=1 ve dört ufkun
ortalaması (`SHAP_OUTPUTS`). Arka plan train'den 200, açıklanan pencereler testten 2.000
rastgele penceredir (seed 42; kullanıcı kararı 22 Kas: test alt örneği, yerel CPU). Öznitelik
önemi = pencere başına 96 adımın toplam atfının mutlak değerinin ortalaması, kW'a çevrilmiş.
Sıralama (havuz çıkışı) `fidelity.py --source shap` girdisidir. `cnn_local` SHAP'te ayrı bir
değişken değildir: gradyan CNN dalının içinden girdilere geçer.

Çıktılar:
    reports/tables/shap_importance.csv   feature, mean_abs_shap_kw, mean_abs_shap_h1_kw, rank, kind,
                                         vsn_rank
    reports/figures/shap_importance.png
    <run-dir>/shap_values_test.npz       ham değerler (yeniden hesaplamadan figür/lokal açıklama için)

    python scripts/explain_shap.py --run-dir "<Drive>/pecan/runs/DL-001"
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
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_hybrid import check_preprocess  # noqa: E402
from fidelity import check_frozen  # noqa: E402
from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.explainability import (  # noqa: E402
    SHAP_OUTPUTS,
    compute_shap_values,
    plot_vsn_importance,
    shap_feature_importance,
    vsn_feature_ranks,
)
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.sequences import WindowDataset, prepare_panel, split_anchors, window_anchors  # noqa: E402
from pecan_forecasting.trainer import get_device, set_seed  # noqa: E402

TABLES = ROOT / "reports" / "tables"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--n-background", type=int, default=200)
    p.add_argument("--n-explain", type=int, default=2000)
    p.add_argument("--nsamples", type=int, default=200, help="GradientExplainer örnek sayısı.")
    p.add_argument("--chunk", type=int, default=100, help="Açıklanan pencere grubu (ilerleme logu).")
    p.add_argument("--vsn", type=Path, default=TABLES / "vsn_importance.csv")
    p.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Yalnız süre ölçümü; dosya yazılmaz.")
    return p.parse_args()


def stack_windows(panel, anchors: np.ndarray, lookback: int, horizon: int) -> torch.Tensor:
    ds = WindowDataset(panel.features, panel.target, anchors, lookback, horizon)
    return torch.stack([ds[i][0] for i in range(len(ds))])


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
    split = split_anchors(anchors, panel.ts, horizon)

    rng = np.random.default_rng(args.seed)
    bg_idx = np.sort(rng.choice(split["train"], size=args.n_background, replace=False))
    ex_idx = np.sort(rng.choice(split["test"], size=args.n_explain, replace=False))
    if args.dry_run:
        ex_idx = ex_idx[: args.chunk]
    bg = stack_windows(panel, bg_idx, lookback, horizon)
    ex = stack_windows(panel, ex_idx, lookback, horizon)

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=lookback, horizon=horizon, quantiles=config["quantiles"]
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    q_idx = config["quantiles"].index(0.5)
    print(f"[veri] arka plan train {len(bg)} | açıklanan test {len(ex)} | nsamples {args.nsamples}", flush=True)

    t_start = time.perf_counter()
    parts = []
    for s in range(0, len(ex), args.chunk):
        # Her grup aynı arka planla; rseed grup başına sabit → koşu yeniden üretilebilir
        _, v = compute_shap_values(model, bg, ex[s : s + args.chunk], str(device), q_idx,
                                   args.nsamples, seed=args.seed + s)
        parts.append(v.astype(np.float32))
        done = s + len(v)
        elapsed = time.perf_counter() - t_start
        print(f"[ilerleme] {done}/{len(ex)} | {elapsed:.0f} sn | kalan ≈ {elapsed / done * (len(ex) - done) / 60:.1f} dk",
              flush=True)
    values = np.concatenate(parts)
    seconds = time.perf_counter() - t_start

    # Tamlık denetimi (betimsel): Σ SHAP ≈ f(x) − E[f(arka plan)]
    with torch.no_grad():
        def f(x: torch.Tensor) -> np.ndarray:
            q50 = model(x.to(device))[..., q_idx]
            return torch.stack([q50[:, 0], q50.mean(dim=1)], dim=1).cpu().numpy()
        gap = f(ex) - f(bg).mean(axis=0)
    total = values.sum(axis=(1, 2))
    corr = [float(np.corrcoef(total[:, j], gap[:, j])[0, 1]) for j in range(len(SHAP_OUTPUTS))]
    print(f"[tamlık] corr(Σ SHAP, f(x) − E f) h1 {corr[0]:.4f} | pooled {corr[1]:.4f} | {seconds:.0f} sn")
    if args.dry_run:
        print(f"[deneme] {len(ex)} pencere {seconds:.0f} sn → {args.n_explain} pencere ≈ "
              f"{seconds / len(ex) * args.n_explain / 60:.1f} dk; dosya yazılmadı.")
        return

    std = float(panel.target_scaler.scale_[0])   # z → kW (atıf farktır, ortalama düşer)
    imp = shap_feature_importance(values) * std  # [F, 2]
    table = pd.DataFrame({
        "feature": panel.feature_names,
        "mean_abs_shap_kw": imp[:, SHAP_OUTPUTS.index("pooled")],
        "mean_abs_shap_h1_kw": imp[:, SHAP_OUTPUTS.index("h1")],
    }).sort_values("mean_abs_shap_kw", ascending=False, ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["kind"] = "feature"
    vsn = vsn_feature_ranks(pd.read_csv(args.vsn))   # kayıtlı rank'e göre, yalnız öznitelikler arasında
    table = table.merge(vsn, on="feature", how="left")
    if table["vsn_rank"].isna().any():
        raise ValueError("VSN tablosunda olmayan öznitelik var.")
    table.to_csv(TABLES / "shap_importance.csv", index=False, float_format="%.6f")
    np.savez_compressed(args.run_dir / "shap_values_test.npz", values=values, anchors=ex_idx,
                        background=bg_idx, outputs=np.array(SHAP_OUTPUTS))

    rho, p = spearmanr(table["rank"], table["vsn_rank"])
    rho_h1, _ = spearmanr(table["mean_abs_shap_h1_kw"].rank(ascending=False), table["vsn_rank"])
    top_shap = table.head(5)["feature"].tolist()
    top_vsn = vsn.head(5)["feature"].tolist()
    print(f"[§7b] Spearman ρ (SHAP havuz, VSN) = {rho:.4f} (p {p:.2g}) | h1 çıkışıyla ρ = {rho_h1:.4f}")
    print(f"[top-5 SHAP] {', '.join(top_shap)} | VSN ile ortak: {len(set(top_shap) & set(top_vsn))}/5")
    plot_vsn_importance(
        dict(zip(table["feature"], table["mean_abs_shap_kw"])),
        subtitle=f"{args.run_dir.name} best.pt, test {f'{len(ex):,}'.replace(',', '.')} pencere, "
                 f"arka plan train {len(bg)}; q50 ufuk ortalaması",
        filename="shap_importance.png",
        title="CNN-TFT — ortalama |SHAP| (GradientExplainer)",
        xlabel="Ortalama |SHAP| (kW; pencere başına 96 adımın toplam atfı)",
        uniform_line=False,
    )
    print(table.to_string(index=False))
    print("[bitti]", TABLES / "shap_importance.csv")


if __name__ == "__main__":
    main()
