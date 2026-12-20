#!/usr/bin/env python3
"""XAI-006: lokal SHAP figürleri (ADR-005 adım 4) — XAI-004'ün kayıtlı değerlerinden, yeniden hesaplama yok.

İki "tipik" test penceresi seçilir: (a) solarlı hane, çapa 12–15 (Austin yerel); (b) herhangi
bir hane, çapa 18–21. Her segmentte Σ|SHAP|'i (havuz çıkışı) segment medyanına en yakın pencere
alınır; uç örnek seçilmez. Atıflar havuz çıkışının (q50 ufuk ortalaması) kW cinsinden katkısıdır;
beklenen değer arka plan (train 200) üzerindeki ortalama tahmindir.

Çıktılar:
    reports/figures/shap_local_midday_solar.png, shap_local_evening.png
    reports/tables/shap_local_examples.csv   pencere, base, pred, gerçek, Σ katkı, top-3

    python scripts/explain_shap_local.py --run-dir "<Drive>/pecan/runs/DL-001"
"""

from __future__ import annotations

import argparse
import sys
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
from explain_shap import stack_windows  # noqa: E402
from fidelity import check_frozen  # noqa: E402
from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.explainability import SHAP_OUTPUTS, plot_local_attribution  # noqa: E402
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.segments import LOCAL_TZ  # noqa: E402
from pecan_forecasting.sequences import prepare_panel  # noqa: E402
from pecan_forecasting.trainer import set_seed  # noqa: E402

TABLES = ROOT / "reports" / "tables"
CASES = [  # ad, başlık, saat aralığı, yalnız solarlı mı
    ("midday_solar", "Öğle, solarlı hane", (12, 15), True),
    ("evening", "Akşam", (18, 21), False),
]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, default=None)
    args = p.parse_args(argv)
    check_frozen(args.run_dir)
    set_seed(42)

    saved = np.load(args.run_dir / "shap_values_test.npz")
    values, anchors, bg_idx = saved["values"], saved["anchors"], saved["background"]
    out_j = list(saved["outputs"]).index("pooled")
    assert list(saved["outputs"]) == SHAP_OUTPUTS

    ckpt = torch.load(args.run_dir / "best.pt", map_location="cpu")
    config = ckpt["config"]
    lookback, horizon, q_idx = config["lookback"], config["horizon"], config["quantiles"].index(0.5)
    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[config["feature_set"]])
    check_preprocess(panel, joblib.load(args.run_dir / "preprocess.joblib"))
    model = CNNTFTHybrid(n_features=len(panel.feature_names), lookback=lookback, horizon=horizon,
                         quantiles=config["quantiles"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    mean, std = float(panel.target_scaler.mean_[0]), float(panel.target_scaler.scale_[0])

    @torch.no_grad()
    def pooled_kw(idx: np.ndarray) -> np.ndarray:
        q50 = model(stack_windows(panel, idx, lookback, horizon))[..., q_idx]
        return q50.mean(dim=1).numpy() * std + mean

    base = float(pooled_kw(bg_idx).mean())
    hour = pd.DatetimeIndex(panel.ts[anchors]).tz_convert(LOCAL_TZ).hour.to_numpy()
    solar_col = panel.feature_names.index("solar_owner")
    raw = panel.feature_scaler.inverse_transform(panel.features[anchors])
    solar = np.round(raw[:, solar_col]).astype(int) == 1
    total_abs = np.abs(values[..., out_j].sum(axis=1)).sum(axis=1)

    rows = []
    for name, title, (h0, h1), solar_only in CASES:
        mask = (hour >= h0) & (hour < h1) & (solar if solar_only else True)
        cand = np.flatnonzero(mask)
        i = cand[np.argmin(np.abs(total_abs[cand] - np.median(total_abs[cand])))]
        a = int(anchors[i])
        contrib = dict(zip(panel.feature_names, values[i].sum(axis=0)[:, out_j] * std))
        pred = float(pooled_kw(np.array([a]))[0])
        actual = float(panel.target[a : a + horizon].mean() * std + mean)
        ts_local = pd.Timestamp(panel.ts[a]).tz_convert(LOCAL_TZ)
        plot_local_attribution(
            contrib, base, pred, filename=f"shap_local_{name}.png",
            title=f"{title} — hane {panel.groups[a]}, çapa {ts_local:%d.%m.%Y %H:%M} (Austin); "
                  f"gerçek ort. {f'{actual:.3f}'.replace('.', ',')} kW",
        )
        top3 = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        rows.append({"case": name, "dataid": panel.groups[a], "anchor_local": ts_local.isoformat(),
                     "n_candidates": len(cand), "base_kw": base, "pred_kw": pred, "actual_kw": actual,
                     "sum_contrib_kw": sum(contrib.values()),
                     "top3": "; ".join(f"{k} {v:+.3f}" for k, v in top3)})
        print(f"[{name}] aday {len(cand)} | hane {panel.groups[a]} {ts_local} | base {base:.3f} + Σ "
              f"{sum(contrib.values()):+.3f} = {base + sum(contrib.values()):.3f} vs tahmin {pred:.3f} "
              f"| gerçek {actual:.3f} | {rows[-1]['top3']}")
    pd.DataFrame(rows).to_csv(TABLES / "shap_local_examples.csv", index=False, float_format="%.6f")
    print("[bitti]", TABLES / "shap_local_examples.csv")


if __name__ == "__main__":
    main()
