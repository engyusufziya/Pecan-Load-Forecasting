"""CNN-TFT tahmin servisi (FastAPI): /health, /predict, /explain.

Veri ve model yolu `scripts/evaluate_hybrid.py` ile aynıdır: `prepare_panel` → `window_anchors`
→ `split_anchors`; scaler'lar `preprocess.joblib` ile, model dosyaları dondurulan SHA256 ile
doğrulanır. Yalnız val ve test pencereleri sunulur (eğitim pencereleri örneklem içi olurdu).

İstek anahtarı (household_id, t0): t0 son ölçülen adımdır, `preds_<split>.parquet`'teki `t0_utc`
ile aynı (ADR-013 §2). Tahmin edilen adımlar t0 + 15 dk … t0 + 60 dk (h = 1…4).

/explain modelin kendi açıklamalarını canlı hesaplar (VSN payları, son sorgu dikkati). SHAP
yeniden hesaplanmaz: pencere `shap_values_test.npz` içindeyse kayıtlı değer döner, değilse null.

Çalıştırma:
    PECAN_RUN_DIR="<Drive>/pecan/runs/DL-001" .venv/bin/uvicorn pecan_forecasting.api:app --app-dir src
"""

from __future__ import annotations

import hashlib
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset
from pecan_forecasting.explainability import last_query_attention, vsn_variable_importance
from pecan_forecasting.models.hybrid import CNNTFTHybrid
from pecan_forecasting.sequences import STEP, Panel, prepare_panel, split_anchors, window_anchors

# Dondurulan final model (scripts/fidelity.py::FROZEN_SHA256 ile aynı değerler)
FROZEN_SHA256 = {
    "best.pt": "2578b074df2ff8c32bc16ca352bd1bb2a5bda16f02e0d28b1057367fd0491296",
    "preprocess.joblib": "3211bc30e055015bf682678fcf8c2bf63ce70841068ee32a1a3eaeaacc2805d7",
}
SERVED_SPLITS = ("val", "test")
# Yerel Next.js geliştirme sunucusu; virgülle ayrılmış liste PECAN_CORS_ORIGINS ile değişir
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


class ForecastRequest(BaseModel):
    household_id: int
    t0: datetime


def verify_frozen(run_dir: Path) -> None:
    for name, expected in FROZEN_SHA256.items():
        digest = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{name} SHA256 dondurulan modelle uyuşmuyor: {digest}")


def verify_preprocess(panel: Panel, saved: dict) -> None:
    """Yeniden kurulan panel eğitimdekiyle aynı öznitelik, medyan ve ölçeği taşımalı."""
    if panel.feature_names != saved["feature_names"]:
        raise ValueError("Öznitelik listesi eğitimdekinden farklı.")
    for name in ("feature_scaler", "target_scaler"):
        new, old = getattr(panel, name), saved[name]
        if not (np.allclose(new.mean_, old.mean_) and np.allclose(new.scale_, old.scale_)):
            raise ValueError(f"{name} eğitimdekinden farklı: veri ya da split değişmiş.")
    if not np.allclose(panel.imputer.statistics_, saved["imputer"].statistics_, equal_nan=True):
        raise ValueError("imputer medyanları eğitimdekinden farklı: veri ya da split değişmiş.")


@dataclass
class ForecastService:
    model: CNNTFTHybrid
    panel: Panel
    lookback: int
    horizon: int
    quantiles: list[float]
    run_id: str
    best_epoch: int | None = None
    shap: dict | None = None    # {"anchors": [n], "values": [n, lookback, F, 2], "outputs": [2]}
    _index: dict = field(init=False, repr=False)
    _lock: threading.Lock = field(init=False, repr=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.model.eval()
        p = self.panel
        anchors = window_anchors(p.ts, p.groups, p.anchor_ok, self.lookback, self.horizon)
        by_split = split_anchors(anchors, p.ts, self.horizon)
        self.splits = {s: by_split[s] for s in SERVED_SPLITS}
        self._index = {
            (int(g), t0): (int(a), s)
            for s, idx in self.splits.items()
            for g, t0, a in zip(p.groups[idx], p.ts[idx - 1], idx)
        }
        self._shap_row = {} if self.shap is None else {int(a): i for i, a in enumerate(self.shap["anchors"])}
        self._mean = float(p.target_scaler.mean_[0])
        self._std = float(p.target_scaler.scale_[0])

    @classmethod
    def from_run_dir(cls, run_dir: Path, data_path: Path | None = None) -> "ForecastService":
        verify_frozen(run_dir)
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
        config = ckpt["config"]
        panel = prepare_panel(load_eda_dataset(data_path), FEATURE_SETS[config["feature_set"]])
        verify_preprocess(panel, joblib.load(run_dir / "preprocess.joblib"))
        model = CNNTFTHybrid(
            n_features=len(panel.feature_names), lookback=config["lookback"],
            horizon=config["horizon"], quantiles=config["quantiles"],
        )
        model.load_state_dict(ckpt["model_state"])
        shap_path = run_dir / "shap_values_test.npz"
        shap = None
        if shap_path.exists():
            saved = np.load(shap_path)
            shap = {"anchors": saved["anchors"], "values": saved["values"], "outputs": list(saved["outputs"])}
        return cls(model, panel, config["lookback"], config["horizon"], config["quantiles"],
                   run_id=run_dir.name, best_epoch=ckpt.get("epoch"), shap=shap)

    def _kw(self, z: np.ndarray) -> list[float]:
        return (np.asarray(z, dtype=np.float64) * self._std + self._mean).tolist()

    def locate(self, household_id: int, t0: datetime) -> tuple[int, str]:
        ts = pd.Timestamp(t0)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        hit = self._index.get((household_id, ts))
        if hit is None:
            raise KeyError(
                f"Hane {household_id}, t0 {ts.isoformat()} için val/test penceresi yok "
                "(15 dk ızgarası, kesintisiz 24 saat geçmiş ve 1 saat hedef gerekir)."
            )
        return hit

    def _window(self, a: int) -> torch.Tensor:
        x = self.panel.features[a - self.lookback + 1 : a + 1]
        return torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)    # [1, lookback, F]

    def predict(self, household_id: int, t0: datetime) -> dict:
        a, split = self.locate(household_id, t0)
        with self._lock, torch.no_grad():
            q = self.model(self._window(a))[0].numpy()                  # [H, Q]
        q = np.sort(q, axis=-1)    # raporlanan metrikler sıralı kuantillerle (evaluate_hybrid.py)
        p = self.panel
        out = {
            "household_id": household_id,
            "t0": p.ts[a - 1].isoformat(),
            "split": split,
            "horizons": list(range(1, self.horizon + 1)),
            "target_times": [t.isoformat() for t in p.ts[a : a + self.horizon]],
            "actual_kw": self._kw(p.target[a : a + self.horizon]),
            "persistence_kw": self._kw(p.target[a - 1 : a])[0],
        }
        for i, level in enumerate(self.quantiles):
            out[f"q{round(level * 100)}_kw"] = self._kw(q[:, i])
        return out

    def explain(self, household_id: int, t0: datetime) -> dict:
        a, split = self.locate(household_id, t0)
        x = self._window(a)
        with self._lock:
            vsn = vsn_variable_importance(self.model, self.panel.feature_names, x)
            attn = last_query_attention(self.model, x)[0]
        shap = None
        row = self._shap_row.get(a)
        if row is not None:
            per_feature = self.shap["values"][row].sum(axis=0) * self._std    # [F, 2], kW
            shap = {
                out: dict(sorted(zip(self.panel.feature_names, per_feature[:, j].tolist()),
                                 key=lambda kv: abs(kv[1]), reverse=True))
                for j, out in enumerate(self.shap["outputs"])
            }
        return {
            "household_id": household_id,
            "t0": self.panel.ts[a - 1].isoformat(),
            "split": split,
            "vsn": dict(sorted(vsn.items(), key=lambda kv: kv[1], reverse=True)),
            "attention": {
                "times": [t.isoformat() for t in self.panel.ts[a - self.lookback + 1 : a + 1]],
                "weights": attn.astype(np.float64).tolist(),
            },
            "shap_kw": shap,
        }

    def health(self) -> dict:
        ts = self.panel.ts
        return {
            "status": "ok",
            "run_id": self.run_id,
            "best_epoch": self.best_epoch,
            "horizon": self.horizon,
            "lookback": self.lookback,
            "quantiles": self.quantiles,
            "n_features": len(self.panel.feature_names),
            "households": sorted({int(g) for g in self.panel.groups}),
            "splits": {
                s: {"n_windows": int(len(idx)),
                    "t0_min": ts[int(idx.min()) - 1].isoformat() if len(idx) else None,
                    "t0_max": ts[int(idx.max()) - 1].isoformat() if len(idx) else None}
                for s, idx in self.splits.items()
            },
            "shap_windows": 0 if self.shap is None else int(len(self.shap["anchors"])),
        }


def create_app(service: ForecastService | None = None) -> FastAPI:
    """`service` verilmezse başlangıçta PECAN_RUN_DIR (ve isteğe bağlı PECAN_DATA) ile yüklenir."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            run_dir = os.environ.get("PECAN_RUN_DIR")
            if not run_dir:
                raise RuntimeError("PECAN_RUN_DIR tanımlı değil (best.pt + preprocess.joblib klasörü).")
            data = os.environ.get("PECAN_DATA")
            app.state.service = ForecastService.from_run_dir(Path(run_dir), Path(data) if data else None)
        yield

    app = FastAPI(title="Pecan CNN-TFT Forecast API", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    origins = os.environ.get("PECAN_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins if o.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    def svc(request: Request) -> ForecastService:
        return request.app.state.service

    @app.get("/health")
    def health(request: Request) -> dict:
        return svc(request).health()

    @app.post("/predict")
    def predict(body: ForecastRequest, request: Request) -> dict:
        try:
            return svc(request).predict(body.household_id, body.t0)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc

    @app.post("/explain")
    def explain(body: ForecastRequest, request: Request) -> dict:
        try:
            return svc(request).explain(body.household_id, body.t0)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc

    return app


app = create_app()
