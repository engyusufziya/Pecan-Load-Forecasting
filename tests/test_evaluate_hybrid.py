"""`scripts/evaluate_hybrid.py` testleri — sentetik dizi + minik model, CPU.

Korunan sözleşmeler:
    1. predict_windows hizalaması: y = target[a … a+H−1], persistence = target[a−1], ölçek geri alınır
    2. Test kümesi onaysız ya da ikinci kez değerlendirilmez (ADR-013 §8)
    3. CSV upsert'i aynı (run_id, split, epoch) satırlarını çoğaltmaz
    4. Eğitimdekinden farklı scaler reddedilir
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pecan_forecasting.models.hybrid import CNNTFTHybrid
from pecan_forecasting.trainer import set_seed

LOOKBACK = 8
HORIZON = 2
QUANTILES = [0.1, 0.5, 0.9]
N_FEATURES = 3
CPU = torch.device("cpu")


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_hybrid.py"
    spec = importlib.util.spec_from_file_location("evaluate_hybrid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = _script()


def _tiny_model() -> CNNTFTHybrid:
    set_seed(42)
    return CNNTFTHybrid(
        n_features=N_FEATURES, cnn_channels=[4], cnn_out_dim=8, d_model=8,
        n_heads=2, n_lstm_layers=1, lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES,
    )


class TestPredictWindows:
    def test_alignment_and_inverse_scaling(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(60, N_FEATURES)).astype("float32")
        target = np.arange(60, dtype="float32")          # değer = indeks: hizalama doğrudan okunur
        anchors = np.array([10, 20, 30, 40])
        mean, std = 5.0, 2.0
        y, q, persist, n = ev.predict_windows(
            _tiny_model(), features, target, anchors, LOOKBACK, HORIZON, mean, std, CPU, batch_size=3
        )
        assert n == 4 and y.shape == (4, HORIZON) and q.shape == (4, HORIZON, 3)
        expected_y = (anchors[:, None] + np.arange(HORIZON)) * std + mean
        np.testing.assert_allclose(y, expected_y)
        np.testing.assert_allclose(persist, (anchors - 1) * std + mean)

    def test_max_batches_truncates_consistently(self):
        features = np.zeros((60, N_FEATURES), dtype="float32")
        target = np.arange(60, dtype="float32")
        anchors = np.arange(10, 30)
        y, q, persist, n = ev.predict_windows(
            _tiny_model(), features, target, anchors, LOOKBACK, HORIZON, 0.0, 1.0, CPU,
            batch_size=4, max_batches=2,
        )
        assert n == 8 and len(y) == len(q) == len(persist) == 8
        np.testing.assert_allclose(persist, anchors[:8] - 1)


class TestPredictionsFrame:
    def test_keys_are_t0_and_target_time(self):
        ts = pd.date_range("2018-10-16", periods=20, freq="15min", tz="UTC")
        panel = SimpleNamespace(ts=ts, groups=np.full(20, 7))
        anchors = np.array([5, 9])
        y = np.array([[1.0, 2.0], [3.0, 4.0]])
        q = np.stack([y - 1, y, y + 1], axis=-1)
        df = ev.predictions_frame(panel, anchors, y, q, np.array([0.5, 2.5]), QUANTILES)
        assert len(df) == 4 and list(df["h"]) == [1, 2, 1, 2]
        assert df.loc[0, "t0_utc"] == ts[4] and df.loc[1, "target_utc"] == ts[6]
        assert list(df["q50_raw"]) == [1.0, 2.0, 3.0, 4.0] and list(df["y_persist"]) == [0.5, 0.5, 2.5, 2.5]


class TestTestGuard:
    def test_val_always_allowed(self, tmp_path):
        ev.check_test_allowed("val", False, tmp_path / "m.csv", "DL-001")

    def test_test_requires_confirmation(self, tmp_path):
        with pytest.raises(RuntimeError, match="confirm-test"):
            ev.check_test_allowed("test", False, tmp_path / "m.csv", "DL-001")

    def test_test_refused_second_time(self, tmp_path):
        out = tmp_path / "m.csv"
        pd.DataFrame({"run_id": ["DL-001"], "split": ["test"], "epoch": [5]}).to_csv(out, index=False)
        ev.check_test_allowed("test", True, out, "DL-002")       # başka koşu serbest
        with pytest.raises(RuntimeError, match="zaten"):
            ev.check_test_allowed("test", True, out, "DL-001")

    def test_max_batches_refused_on_test_only(self, tmp_path):
        ev.check_test_allowed("val", False, tmp_path / "m.csv", "DL-001", max_batches=20)
        with pytest.raises(RuntimeError, match="max-batches"):
            ev.check_test_allowed("test", True, tmp_path / "m.csv", "DL-009", max_batches=20)


class TestUpsert:
    def test_rerun_replaces_rows(self, tmp_path):
        out = tmp_path / "m.csv"
        rows = pd.DataFrame({"run_id": "DL-001", "split": "val", "epoch": 5,
                             "horizon": ["1", "pooled"], "rmse": [1.0, 1.1]})
        ev.upsert(out, rows)
        ev.upsert(out, rows.assign(rmse=[0.9, 1.0]))
        ev.upsert(out, rows.assign(run_id="DL-002"))
        saved = pd.read_csv(out, dtype={"horizon": str})
        assert len(saved) == 4
        assert saved.query("run_id == 'DL-001'")["rmse"].tolist() == [0.9, 1.0]


class TestPreprocessCheck:
    def test_rejects_different_scaler(self):
        X = np.arange(20, dtype=float).reshape(10, 2)
        fs, ts = StandardScaler().fit(X), StandardScaler().fit(X[:, :1])
        imp = SimpleImputer(strategy="median").fit(X)
        panel = SimpleNamespace(feature_names=["a", "b"], feature_scaler=fs, target_scaler=ts, imputer=imp)
        saved = {"feature_names": ["a", "b"], "feature_scaler": fs, "target_scaler": ts, "imputer": imp}
        ev.check_preprocess(panel, saved)
        with pytest.raises(ValueError, match="target_scaler"):
            ev.check_preprocess(panel, {**saved, "target_scaler": StandardScaler().fit(X[:, :1] * 2)})
        with pytest.raises(ValueError, match="Öznitelik"):
            ev.check_preprocess(panel, {**saved, "feature_names": ["b", "a"]})

    def test_rejects_different_imputer_medians(self):
        X = np.arange(20, dtype=float).reshape(10, 2)
        fs, ts = StandardScaler().fit(X), StandardScaler().fit(X[:, :1])
        panel = SimpleNamespace(feature_names=["a", "b"], feature_scaler=fs, target_scaler=ts,
                                imputer=SimpleImputer(strategy="median").fit(X))
        saved = {"feature_names": ["a", "b"], "feature_scaler": fs, "target_scaler": ts,
                 "imputer": SimpleImputer(strategy="median").fit(X + 1.0)}
        with pytest.raises(ValueError, match="imputer"):
            ev.check_preprocess(panel, saved)
