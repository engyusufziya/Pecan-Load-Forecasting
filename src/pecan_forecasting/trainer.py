"""Eğitim döngüsü ve checkpoint yardımcıları."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from pecan_forecasting.metrics import mae, rmse
from pecan_forecasting.models.hybrid import quantile_loss

PROJECT_ROOT   = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR        = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# Tekrarlanabilirlik
# ─────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Tüm kütüphaneler için deterministik seed ayarlar.

    PyTorch Lightning kullanıldığında `pl.seed_everything(seed)` tercih edilir;
    yoksa bu fonksiyon çağrılabilir.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
# Cihaz seçimi
# ─────────────────────────────────────────────

def get_device(prefer: str | None = None) -> torch.device:
    """Eğitim cihazını seçer: cuda → mps (Apple Silicon) → cpu.

    Args:
        prefer: "cuda", "mps" veya "cpu". Verilirse yalnız o cihaz kullanılır;
                kullanılamıyorsa sessizce başka cihaza düşülmez, hata verilir.
    """
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if prefer is not None:
        if prefer not in available:
            raise ValueError(f"prefer 'cuda', 'mps' veya 'cpu' olmalı, alınan: {prefer!r}")
        if not available[prefer]:
            raise RuntimeError(f"İstenen cihaz kullanılamıyor: {prefer}")
        return torch.device(prefer)
    return torch.device(next(name for name, ok in available.items() if ok))


# ─────────────────────────────────────────────
# Checkpoint yardımcıları
# ─────────────────────────────────────────────

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric_val: float,
    model_name: str = "cnn_tft",
    date_range: str = "",
    extra: dict | None = None,
) -> Path:
    """Modeli ve optimizer durumunu checkpoint olarak kaydeder.

    Dosya adlandırma: `{model_name}_{date_range}_epoch{epoch:03d}_mae{metric:.4f}.pt`

    Args:
        model:       PyTorch modeli.
        optimizer:   Optimizer.
        epoch:       Mevcut epoch numarası.
        metric_val:  Doğrulama metriği (dosya adına yansıtılır).
        model_name:  Model adı (dosya adı için).
        date_range:  Eğitim verisi tarih aralığı (opsiyonel, dosya adına eklenir).
        extra:       Ek meta veri sözlüğü (W&B run ID, config, vb.).

    Returns:
        Kaydedilen checkpoint dosya yolu.
    """
    suffix = f"_{date_range}" if date_range else ""
    filename = f"{model_name}{suffix}_epoch{epoch:03d}_mae{metric_val:.4f}.pt"
    path = CHECKPOINTS_DIR / filename

    payload: dict = {
        "epoch"      : epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "metric_val" : metric_val,
    }
    if extra:
        payload.update(extra)

    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> dict:
    """Checkpoint yükler ve model / optimizer durumunu geri yükler.

    Returns:
        Checkpoint sözlüğü (epoch, metric_val, vb. içerir).
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt


def find_best_checkpoint(model_name: str = "cnn_tft") -> Path | None:
    """CHECKPOINTS_DIR içinde belirtilen model için en düşük MAE'ye sahip dosyayı döner."""
    candidates = list(CHECKPOINTS_DIR.glob(f"{model_name}*.pt"))
    if not candidates:
        return None

    def extract_mae(p: Path) -> float:
        try:
            return float(p.stem.split("_mae")[-1])
        except (ValueError, IndexError):
            return float("inf")

    return min(candidates, key=extract_mae)


class EarlyStopping:
    """Val kaybı `patience` epoch üst üste iyileşmezse durdurma sinyali verir.

    Durum (`state_dict`) last.pt'ye yazılır; `--resume` aynı kararları verir.
    """

    def __init__(self, patience: int = 3) -> None:
        if patience < 1:
            raise ValueError(f"patience ≥ 1 olmalı, alınan: {patience}")
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def step(self, val_loss: float, epoch: int) -> bool:
        """Epoch sonucunu işler; True → yeni en iyi (çağıran best.pt yazar). NaN iyileşme sayılmaz."""
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch, self.bad_epochs = val_loss, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    def state_dict(self) -> dict:
        return {"best_loss": self.best_loss, "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state: dict) -> None:
        self.best_loss = state["best_loss"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]


# ─────────────────────────────────────────────
# Eğitim / değerlendirme döngüsü
# ─────────────────────────────────────────────

def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    quantiles: list[float],
    device: torch.device,
    max_batches: int | None = None,
    start_batch: int = 0,
    grad_clip: float = 1.0,
    on_batch_end: Callable[[int, float], None] | None = None,
) -> dict:
    """Bir epoch eğitir; `max_batches` verilirse ilk o kadar batch'te durur.

    Args:
        start_batch:  Checkpoint'ten devamda zaten işlenmiş batch'ler atlanır
                      (loader aynı seed'le karıştırıldığı için sıra aynıdır).
        on_batch_end: Her adımdan sonra `(batch_idx, loss)` ile çağrılır (checkpoint için).

    Returns:
        loss (ortalama), first_loss, last_loss, n_batches, end_batch, sec_per_batch.
        Süre veri yüklemeyi de kapsar: gerçek iş hacmidir.

    Raises:
        FloatingPointError: Kayıp NaN/inf olursa (sessizce sürmez).
    """
    model.train()
    losses: list[float] = []
    t_start = time.perf_counter()

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if batch_idx < start_batch:
            t_start = time.perf_counter()  # atlanan batch'ler süreye girmez
            continue

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = quantile_loss(model(x), y, quantiles)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"batch {batch_idx}: kayıp {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        losses.append(loss.item())
        if on_batch_end is not None:
            on_batch_end(batch_idx, losses[-1])

    elapsed = time.perf_counter() - t_start
    n = len(losses)
    return {
        "loss": float(np.mean(losses)) if n else float("nan"),
        "first_loss": losses[0] if n else float("nan"),
        "last_loss": losses[-1] if n else float("nan"),
        "n_batches": n,
        "end_batch": start_batch + n,
        "sec_per_batch": elapsed / n if n else float("nan"),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    quantiles: list[float],
    device: torch.device,
    max_batches: int | None = None,
    target_mean: float = 0.0,
    target_std: float = 1.0,
) -> dict:
    """Kuantil kaybı (ölçekli) + q50 RMSE/MAE (kW) + kuantil kesişme oranı.

    Kesişme oranı: q10 ≤ q50 ≤ q90 sırasının bozulduğu (örnek, ufuk) çiftlerinin payı.
    """
    model.eval()
    preds, trues = [], []
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        preds.append(model(x.to(device)).cpu())
        trues.append(y)

    pred = torch.cat(preds)   # [n, horizon, n_quantiles]
    true = torch.cat(trues)   # [n, horizon]

    q50 = pred[..., quantiles.index(0.5)].numpy() * target_std + target_mean
    y_kw = true.numpy() * target_std + target_mean
    crossing = (pred[..., :-1] > pred[..., 1:]).any(dim=-1).float().mean().item()

    return {
        "loss": quantile_loss(pred, true, quantiles).item(),
        "rmse_kw": rmse(y_kw.ravel(), q50.ravel()),
        "mae_kw": mae(y_kw.ravel(), q50.ravel()),
        "crossing_rate": crossing,
        "n_samples": len(true),
    }
