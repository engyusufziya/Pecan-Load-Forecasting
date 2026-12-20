"""API testleri — sentetik panel + eğitilmemiş küçük model; Drive ve parquet gerekmez.

Korunan sözleşmeler:
    1. Yalnız val/test pencereleri sunulur; eğitim dönemi ve bilinmeyen hane 404
    2. /predict: h = 1…4, hedef zamanları t0 + 15 dk·h, kuantiller sıralı, kW = z·std + mean
    3. Saat dilimi olmayan t0 UTC kabul edilir; eksik alan 422
    4. /explain: VSN payları + `cnn_local` toplamı 1, dikkat lookback uzunluğunda ve toplamı 1,
       SHAP yalnız kayıtlı pencerede dolu, değilse null
    5. Gerçek model (PECAN_RUN_DIR tanımlıysa): /predict, preds_test.parquet ile aynı değerleri verir
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pecan_forecasting.api import ForecastService, create_app
from pecan_forecasting.models.hybrid import CNNTFTHybrid
from pecan_forecasting.sequences import Panel
from pecan_forecasting.trainer import set_seed

LOOKBACK, HORIZON, N_FEAT = 8, 4, 5
QUANTILES = [0.1, 0.5, 0.9]
N_STEPS = 40                                    # hane başına adım
START = {101: "2018-08-31 18:00", 202: "2018-10-20 00:00"}   # 101: train→val sınırı, 202: test


def synthetic_panel() -> Panel:
    rng = np.random.default_rng(0)
    ts = pd.DatetimeIndex(
        np.concatenate([pd.date_range(s, periods=N_STEPS, freq="15min", tz="UTC") for s in START.values()])
    )
    groups = np.repeat(list(START), N_STEPS)
    X = rng.normal(size=(len(ts), N_FEAT)).astype("float32")
    y = rng.normal(2.0, 0.5, size=(len(ts), 1)).astype("float32")
    imputer = SimpleImputer(strategy="median").fit(X)
    fs, tsc = StandardScaler().fit(X), StandardScaler().fit(y)
    return Panel(
        features=fs.transform(X).astype("float32"), target=tsc.transform(y).ravel().astype("float32"),
        ts=ts, groups=groups, anchor_ok=np.ones(len(ts), dtype=bool),
        feature_names=[f"f{i}" for i in range(N_FEAT)],
        imputer=imputer, feature_scaler=fs, target_scaler=tsc,
    )


@pytest.fixture(scope="module")
def service() -> ForecastService:
    set_seed(42)
    model = CNNTFTHybrid(n_features=N_FEAT, lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES)
    svc = ForecastService(model, synthetic_panel(), LOOKBACK, HORIZON, QUANTILES, run_id="TEST")
    first_test = int(svc.splits["test"][0])
    svc.shap = {"anchors": np.array([first_test]),
                "values": np.ones((1, LOOKBACK, N_FEAT, 2), dtype="float32"),
                "outputs": ["h1", "pooled"]}
    svc.__post_init__()
    return svc


@pytest.fixture(scope="module")
def client(service) -> TestClient:
    with TestClient(create_app(service)) as c:
        yield c


def t0_of(service: ForecastService, split: str, i: int = 0) -> str:
    a = int(service.splits[split][i])
    return service.panel.ts[a - 1].isoformat()


def test_health_lists_only_val_and_test(client, service):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["households"] == [101, 202]
    assert set(body["splits"]) == {"val", "test"}
    assert body["splits"]["test"]["n_windows"] == len(service.splits["test"]) > 0
    assert body["splits"]["val"]["n_windows"] > 0 and body["shap_windows"] == 1


def test_predict_shapes_units_and_order(client, service):
    t0 = t0_of(service, "test")
    body = client.post("/predict", json={"household_id": 202, "t0": t0}).json()
    assert body["split"] == "test" and body["horizons"] == [1, 2, 3, 4]
    expected = [(pd.Timestamp(t0) + pd.Timedelta(minutes=15 * h)).isoformat() for h in range(1, 5)]
    assert body["target_times"] == expected
    q10, q50, q90 = (np.array(body[k]) for k in ("q10_kw", "q50_kw", "q90_kw"))
    assert q10.shape == (HORIZON,) and np.all(q10 <= q50) and np.all(q50 <= q90)

    a = int(service.splits["test"][0])
    scaler = service.panel.target_scaler
    actual = service.panel.target[a : a + HORIZON] * scaler.scale_[0] + scaler.mean_[0]
    np.testing.assert_allclose(body["actual_kw"], actual, rtol=1e-6)


def test_predict_naive_t0_is_utc(client, service):
    t0 = pd.Timestamp(t0_of(service, "test")).tz_localize(None).isoformat()
    assert client.post("/predict", json={"household_id": 202, "t0": t0}).status_code == 200


def test_predict_rejects_train_unknown_and_malformed(client, service):
    train_t0 = "2018-08-31T20:00:00+00:00"    # hane 101, hedefler train döneminde
    assert client.post("/predict", json={"household_id": 101, "t0": train_t0}).status_code == 404
    assert client.post("/predict", json={"household_id": 999, "t0": t0_of(service, "test")}).status_code == 404
    assert client.post("/predict", json={"household_id": 202}).status_code == 422


def test_explain_vsn_attention_and_shap(client, service):
    body = client.post("/explain", json={"household_id": 202, "t0": t0_of(service, "test")}).json()
    assert set(body["vsn"]) == {f"f{i}" for i in range(N_FEAT)} | {"cnn_local"}
    assert sum(body["vsn"].values()) == pytest.approx(1.0, abs=1e-5)
    assert len(body["attention"]["weights"]) == len(body["attention"]["times"]) == LOOKBACK
    assert sum(body["attention"]["weights"]) == pytest.approx(1.0, abs=1e-5)
    assert body["attention"]["times"][-2] == body["t0"]    # son sütun çapa satırı (t0 + 1)
    std = service.panel.target_scaler.scale_[0]
    assert body["shap_kw"]["pooled"]["f0"] == pytest.approx(LOOKBACK * std, rel=1e-5)

    other = client.post("/explain", json={"household_id": 202, "t0": t0_of(service, "test", 1)}).json()
    assert other["shap_kw"] is None


def test_cors_allows_local_ui_only(client):
    ok = client.options("/predict", headers={"Origin": "http://localhost:3000",
                                             "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    other = client.options("/predict", headers={"Origin": "https://example.com",
                                                "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in other.headers


RUN_DIR = os.environ.get("PECAN_RUN_DIR")


@pytest.mark.skipif(not RUN_DIR, reason="PECAN_RUN_DIR tanımlı değil (Drive DL-001).")
def test_real_model_matches_saved_test_predictions():
    run_dir = Path(RUN_DIR)
    service = ForecastService.from_run_dir(run_dir)
    preds = pd.read_parquet(run_dir / "preds_test.parquet")
    row = preds[preds["h"] == 1].sample(n=3, random_state=42)
    for _, r in row.iterrows():
        body = service.predict(int(r["dataid"]), r["t0_utc"])
        saved = preds[(preds["dataid"] == r["dataid"]) & (preds["t0_utc"] == r["t0_utc"])].sort_values("h")
        raw = np.sort(saved[["q10_raw", "q50_raw", "q90_raw"]].to_numpy(), axis=1)
        np.testing.assert_allclose(body["q50_kw"], raw[:, 1], atol=1e-4)
        np.testing.assert_allclose(body["actual_kw"], saved["y"], atol=1e-4)
