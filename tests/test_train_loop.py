"""Eğitim döngüsü testleri (`trainer.train_epoch`, `trainer.evaluate`).

Sentetik veri + minik model; CPU'da birkaç batch. Gerçek eğitim değildir (ADR-014).

Korunan sözleşmeler:
    1. max_batches ve start_batch (checkpoint'ten devam) doğru sayıda batch işler
    2. NaN kayıp sessizce sürmez: FloatingPointError
    3. evaluate: RMSE kW cinsinden (hedef ölçeği geri alınır), kesişme oranı [0, 1]
    4. Checkpoint yüklenince model ağırlıkları birebir geri gelir
    5. Erken durdurma: patience doğru sayılır; durum last.pt üzerinden devamda korunur
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from pecan_forecasting.models.hybrid import CNNTFTHybrid
from pecan_forecasting.sequences import WindowDataset
from pecan_forecasting.trainer import EarlyStopping, evaluate, load_checkpoint, set_seed, train_epoch

LOOKBACK = 8
HORIZON = 2
QUANTILES = [0.1, 0.5, 0.9]
N_FEATURES = 3
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _seed() -> None:
    set_seed(42)


def _tiny_model() -> CNNTFTHybrid:
    return CNNTFTHybrid(
        n_features=N_FEATURES, cnn_channels=[4], cnn_out_dim=8, d_model=8,
        n_heads=2, n_lstm_layers=1, lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES,
    )


def _loader(target: np.ndarray | None = None, batch_size: int = 16) -> torch.utils.data.DataLoader:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, N_FEATURES)).astype("float32")
    if target is None:
        target = rng.normal(size=200).astype("float32")
    anchors = np.arange(LOOKBACK - 1, 200 - HORIZON + 1)
    ds = WindowDataset(features, target, anchors, LOOKBACK, HORIZON)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)


class TestTrainEpoch:
    def test_max_and_start_batch(self):
        model = _tiny_model()
        seen = []
        result = train_epoch(
            model, _loader(), torch.optim.Adam(model.parameters()), QUANTILES, CPU,
            max_batches=4, start_batch=1, on_batch_end=lambda i, loss: seen.append(i),
        )
        assert seen == [1, 2, 3]
        assert result["n_batches"] == 3 and result["end_batch"] == 4
        assert np.isfinite(result["loss"]) and result["sec_per_batch"] > 0

    def test_nan_loss_raises(self):
        model = _tiny_model()
        target = np.full(200, np.nan, dtype="float32")
        with pytest.raises(FloatingPointError):
            train_epoch(model, _loader(target), torch.optim.Adam(model.parameters()), QUANTILES, CPU, max_batches=1)


class TestEvaluate:
    def test_metrics_and_target_rescaling(self):
        model = _tiny_model()
        base = evaluate(model, _loader(), QUANTILES, CPU, max_batches=3)
        scaled = evaluate(model, _loader(), QUANTILES, CPU, max_batches=3, target_mean=5.0, target_std=2.0)
        assert base["n_samples"] == 48
        assert 0.0 <= base["crossing_rate"] <= 1.0
        assert scaled["rmse_kw"] == pytest.approx(2.0 * base["rmse_kw"], rel=1e-5)


class TestCheckpoint:
    def test_roundtrip_restores_weights(self, tmp_path):
        model = _tiny_model()
        optimizer = torch.optim.Adam(model.parameters())
        train_epoch(model, _loader(), optimizer, QUANTILES, CPU, max_batches=2)
        path = tmp_path / "last.pt"
        torch.save({"model_state": model.state_dict(), "optim_state": optimizer.state_dict(), "epoch": 0, "batch": 2}, path)

        restored = _tiny_model()
        ckpt = load_checkpoint(path, restored, torch.optim.Adam(restored.parameters()))
        assert ckpt["batch"] == 2
        for p_old, p_new in zip(model.parameters(), restored.parameters()):
            assert torch.equal(p_old, p_new)


def _train_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_hybrid.py"
    spec = importlib.util.spec_from_file_location("train_hybrid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VAL_LOSSES = [1.0, 0.8, 0.9, 0.85, 0.95, 0.7]


class TestEarlyStopping:
    def test_patience_counts_epochs_without_improvement(self):
        stopper = EarlyStopping(patience=3)
        improved = [stopper.step(loss, epoch) for epoch, loss in enumerate(VAL_LOSSES[:5])]
        assert improved == [True, True, False, False, False]
        assert stopper.should_stop
        assert stopper.best_epoch == 1 and stopper.best_loss == 0.8

    def test_improvement_resets_counter(self):
        stopper = EarlyStopping(patience=3)
        for epoch, loss in enumerate([1.0, 1.1, 1.2, 0.9]):
            stopper.step(loss, epoch)
        assert stopper.bad_epochs == 0 and not stopper.should_stop and stopper.best_epoch == 3

    def test_nan_is_not_improvement(self):
        stopper = EarlyStopping(patience=1)
        assert stopper.step(1.0, 0)
        assert not stopper.step(float("nan"), 1)
        assert stopper.should_stop and stopper.best_loss == 1.0

    def test_patience_must_be_positive(self):
        with pytest.raises(ValueError):
            EarlyStopping(patience=0)

    def test_resume_from_last_pt_matches_uninterrupted(self, tmp_path):
        """Koşu 2. epoch'tan sonra kopar, last.pt'den devam eder: kararlar kesintisiz koşuyla aynı."""
        script = _train_script()
        model = _tiny_model()
        optimizer = torch.optim.Adam(model.parameters())

        uninterrupted = EarlyStopping(patience=3)
        expected = [uninterrupted.step(loss, epoch) for epoch, loss in enumerate(VAL_LOSSES)]

        before = EarlyStopping(patience=3)
        got = [before.step(loss, epoch) for epoch, loss in enumerate(VAL_LOSSES[:3])]
        path = tmp_path / "last.pt"
        script.save_last(path, model, optimizer, 3, 0, {}, before)

        after = EarlyStopping(patience=3)
        ckpt = load_checkpoint(path, _tiny_model())
        after.load_state_dict(ckpt["early_stop"])
        assert ckpt["early_stop"] == {"best_loss": 0.8, "best_epoch": 1, "bad_epochs": 1}
        got += [after.step(loss, epoch) for epoch, loss in enumerate(VAL_LOSSES[3:], start=3)]

        assert got == expected
        assert after.state_dict() == uninterrupted.state_dict()

    def test_save_best_restores_weights(self, tmp_path):
        script = _train_script()
        model = _tiny_model()
        path = tmp_path / "best.pt"
        script.save_best(path, model, 4, {"loss": 0.5}, {"patience": 3})

        restored = _tiny_model()
        ckpt = load_checkpoint(path, restored)
        assert ckpt["epoch"] == 4 and ckpt["val"]["loss"] == 0.5
        for p_old, p_new in zip(model.parameters(), restored.parameters()):
            assert torch.equal(p_old, p_new)
