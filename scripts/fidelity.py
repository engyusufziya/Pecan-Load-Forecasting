#!/usr/bin/env python3
"""XAI-002: sadakat sınaması (ADR-013 §7a) — top-5 permütasyonu ile 10 rastgele 5'li permütasyon.

Sıralama val'den gelir (VSN: XAI-001; |SHAP|: sonraki katman), sınama test kümesinde bağımsız
yapılır (kullanıcı kararı, 22 Kas). Model ve ayar değişmez; bu bir model seçimi değildir.
Veri yolu ve ölçek denetimi `evaluate_hybrid.py` ile aynıdır; temel geçişin RMSE'si EVAL-003
ile birebir eşleşmelidir.

Tasarım (kullanıcı onayı, 22 Kas): panel çapında permütasyon (pencerelerin okuduğu satırlar
arasında, öznitelik başına bağımsız), sıralı q50 RMSE (havuz birincil, ufuk başına ek),
45 öznitelikten 10 rastgele 5'li (top-5 dahil olabilir), seed 42, geçiş başına 1 permütasyon.

Çıktı: reports/tables/fidelity.csv — (source, split) ile upsert; 1 temel + 1 top-5 + 10 rastgele.

    python scripts/fidelity.py --run-dir "<Drive>/pecan/runs/DL-001" \
        --ranking reports/tables/vsn_importance.csv --source vsn
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_hybrid import check_preprocess, predict_windows  # noqa: E402
from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.explainability import FIGURES_DIR, plot_fidelity  # noqa: E402
from pecan_forecasting.fidelity import (  # noqa: E402
    fidelity_verdict,
    permute_columns,
    q50_rmse,
    random_groups,
    window_rows,
)
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.sequences import prepare_panel, split_anchors, window_anchors  # noqa: E402
from pecan_forecasting.trainer import get_device, set_seed  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "tables" / "fidelity.csv"
# Dondurulan final model (ADR-013 notu, 22 Kas akşam)
FROZEN_SHA256 = {
    "best.pt": "2578b074df2ff8c32bc16ca352bd1bb2a5bda16f02e0d28b1057367fd0491296",
    "preprocess.joblib": "3211bc30e055015bf682678fcf8c2bf63ce70841068ee32a1a3eaeaacc2805d7",
}
TOP_K, N_DRAWS = 5, 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--ranking", type=Path, required=True, help="feature, rank[, kind] kolonlu CSV.")
    p.add_argument("--source", required=True, help="Sıralama kaynağı adı (vsn, shap).")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-windows", type=int, default=None, help="Yalnız deneme: ilk N pencere.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot-only", action="store_true", help="Figürü fidelity.csv'den yeniden çizer.")
    return p.parse_args()


SOURCE_LABELS = {"vsn": "VSN", "shap": "|SHAP|"}


def plot(out: Path, source: str, split: str) -> None:
    table = pd.read_csv(out)
    part = table[(table["source"] == source) & (table["split"] == split)]
    n_text = f"{int(part['n_windows'].iloc[0]):,}".replace(",", ".")
    plot_fidelity(part, SOURCE_LABELS.get(source, source), filename=f"fidelity_{source}.png",
                  subtitle=f"{part['run_id'].iloc[0]} best.pt, {split}, {n_text} pencere; panel çapında permütasyon, seed 42")
    print("[figür]", FIGURES_DIR / f"fidelity_{source}.png")


def check_frozen(run_dir: Path) -> None:
    for name, expected in FROZEN_SHA256.items():
        digest = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{name} SHA256 dondurulan modelle uyuşmuyor: {digest}")
    print("[sha256] best.pt ve preprocess.joblib dondurulan değerlerle eşleşti")


def top_features(ranking: Path, k: int) -> list[str]:
    table = pd.read_csv(ranking)
    if "kind" in table:
        table = table[table["kind"] == "feature"]  # `cnn_local` girdi kolonu değil
    return table.sort_values("rank")["feature"].head(k).tolist()


def upsert(out: Path, rows: pd.DataFrame) -> pd.DataFrame:
    key = ["source", "split"]
    if out.exists():
        old = pd.read_csv(out)
        same = old.set_index(key).index.isin(rows.set_index(key).index)
        rows = pd.concat([old[~same], rows], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False, float_format="%.6f")
    return rows


def main() -> None:
    args = parse_args()
    if args.plot_only:
        plot(args.out, args.source, args.split)
        return
    check_frozen(args.run_dir)
    set_seed(args.seed)
    device = get_device(args.device)

    ckpt = torch.load(args.run_dir / "best.pt", map_location=device)
    config = ckpt["config"]
    lookback, horizon, quantiles = config["lookback"], config["horizon"], config["quantiles"]

    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[config["feature_set"]])
    check_preprocess(panel, joblib.load(args.run_dir / "preprocess.joblib"))
    anchors = window_anchors(panel.ts, panel.groups, panel.anchor_ok, lookback, horizon)
    sel = split_anchors(anchors, panel.ts, horizon)[args.split]
    if args.max_windows is not None:
        sel = sel[: args.max_windows]
    rows = window_rows(sel, lookback)

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=lookback, horizon=horizon, quantiles=quantiles
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    mean, std = float(panel.target_scaler.mean_[0]), float(panel.target_scaler.scale_[0])

    names = panel.feature_names
    top = top_features(args.ranking, TOP_K)
    missing = set(top) - set(names)
    if missing:
        raise ValueError(f"Sıralamadaki öznitelikler panelde yok: {missing}")
    groups = [("baseline", "baseline", [])]
    groups.append(("top5", "top5", [names.index(f) for f in top]))
    for i, g in enumerate(random_groups(len(names), TOP_K, N_DRAWS, args.seed), start=1):
        groups.append((f"random_{i:02d}", "random", g.tolist()))
    print(f"[veri] {args.split}: {len(sel):,} pencere, {len(rows):,} satır | top-5 ({args.source}): {', '.join(top)}")

    records = []
    for pass_idx, (label, kind, cols) in enumerate(groups):
        t0 = time.perf_counter()
        rng = np.random.default_rng([args.seed, pass_idx])
        feats = permute_columns(panel.features, rows, cols, rng) if cols else panel.features
        y, q_raw, _, n = predict_windows(
            model, feats, panel.target, sel, lookback, horizon, mean, std, device, args.batch_size
        )
        scores = q50_rmse(y, q_raw, quantiles)
        seconds = time.perf_counter() - t0
        records.append({
            "source": args.source, "split": args.split, "run_id": args.run_dir.name, "epoch": ckpt["epoch"],
            "group": label, "kind": kind, "features": ";".join(names[c] for c in cols),
            "n_windows": n, **scores, "seconds": round(seconds, 1),
        })
        print(f"[{label}] RMSE havuz {scores['rmse_pooled']:.6f} h1 {scores['rmse_h1']:.6f} | {seconds:.0f} sn"
              f" | {records[-1]['features']}", flush=True)

    table = pd.DataFrame(records)
    base = table.iloc[0]
    metric_cols = [c for c in table if c.startswith("rmse_")]
    for c in metric_cols:
        table[c.replace("rmse_", "delta_")] = table[c] - base[c]

    for c in ("delta_pooled", "delta_h1"):
        v = fidelity_verdict(
            table.loc[table["kind"] == "top5", c].iloc[0], table.loc[table["kind"] == "random", c].to_numpy()
        )
        print(f"[§7a {c}] top-5 Δ {v['delta_top5']:.6f} | rastgele ort. {v['delta_random_mean']:.6f} "
              f"(std {v['delta_random_std']:.6f}) | rastgele ≥ top-5: {v['n_random_ge_top5']}/{N_DRAWS} "
              f"| {'GEÇTİ' if v['passed'] else 'GEÇMEDİ'}")
    if args.max_windows is None:
        upsert(args.out, table)
        plot(args.out, args.source, args.split)
        print("[bitti]", args.out)
    else:
        print("[deneme] --max-windows verildi; dosya yazılmadı.")


if __name__ == "__main__":
    main()
