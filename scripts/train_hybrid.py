#!/usr/bin/env python3
"""CNN-TFT hibrit eğitimi (ADR-013 hizalaması; ortam ve GPU kararı kullanıcının — ADR-014).

Model seçimi yalnız validation'da; test dönemi bu betikte hiç değerlendirilmez.

Kademe 0 — tek batch ezberleme (model + kayıp sağlığı; kayıp sıfıra yaklaşmalı):
    python scripts/train_hybrid.py --out-dir runs/overfit --overfit-steps 100

Kademe 1 — smoke run (100. batch'te durur, checkpoint yazar):
    python scripts/train_hybrid.py --out-dir /content/drive/MyDrive/pecan/runs/SMOKE-001 \\
        --max-train-batches 100 --max-val-batches 50

Devam testi — aynı klasörden sürer ve 200. batch'e tamamlar:
    python scripts/train_hybrid.py --out-dir /content/drive/MyDrive/pecan/runs/SMOKE-001 \\
        --max-train-batches 200 --max-val-batches 50 --resume

Tam eğitim — val kaybı en iyi olan epoch best.pt'ye yazılır; `--patience` epoch üst üste
iyileşme yoksa durur. Yalnız tam biten epoch'lar sayılır (kısmi smoke epoch'u sayılmaz).
    python scripts/train_hybrid.py --out-dir /content/drive/MyDrive/pecan/runs/DL-001 \\
        --epochs 20 --patience 3
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.data import FEATURE_SETS, load_eda_dataset  # noqa: E402
from pecan_forecasting.models.hybrid import CNNTFTHybrid, quantile_loss  # noqa: E402
from pecan_forecasting.sequences import (  # noqa: E402
    WindowDataset,
    prepare_panel,
    split_anchors,
    window_anchors,
)
from pecan_forecasting.trainer import (  # noqa: E402
    EarlyStopping,
    evaluate,
    get_device,
    load_checkpoint,
    set_seed,
    train_epoch,
)

LOOKBACK = 96
HORIZON = 4
QUANTILES = [0.1, 0.5, 0.9]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True, help="Checkpoint, scaler ve metrik klasörü (Colab'da Drive).")
    p.add_argument("--data", type=Path, default=None, help="15min_eda.parquet yolu (varsayılan: data/parquet/).")
    p.add_argument("--feature-set", default="B_tight", choices=list(FEATURE_SETS))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-train-batches", type=int, default=None, help="Epoch başına en çok batch (smoke run).")
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--patience", type=int, default=3, help="Val kaybı kaç epoch iyileşmezse durulur.")
    p.add_argument("--ckpt-every", type=int, default=50, help="Kaç batch'te bir last.pt yazılır.")
    p.add_argument("--resume", action="store_true", help="out-dir/last.pt'den sürdür.")
    p.add_argument("--overfit-steps", type=int, default=0, help="> 0 ise Kademe 0: tek batch ezberleme.")
    p.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def environment(device: torch.device) -> dict:
    """Deney kaydına yazılacak ortam bilgisi (ADR-014 madde 5)."""
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def save_last(
    path: Path, model, optimizer, epoch: int, batch: int, config: dict, stopper: EarlyStopping
) -> None:
    """Devam için son durum: `epoch` içinde `batch` adet batch işlenmiş (+ erken durdurma durumu)."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "epoch": epoch,
            "batch": batch,
            "config": config,
            "early_stop": stopper.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        path,
    )


def save_best(path: Path, model, epoch: int, val: dict, config: dict) -> None:
    """Val kaybı en düşük epoch'un ağırlıkları (değerlendirme ve SHAP bu dosyadan yüklenir)."""
    torch.save({"model_state": model.state_dict(), "epoch": epoch, "val": val, "config": config}, path)


def overfit_one_batch(model, optimizer, dataset, steps: int, device) -> dict:
    """Kademe 0: aynı 32 örneği tekrar tekrar öğren; kayıp hızla düşmeli."""
    x = torch.stack([dataset[i][0] for i in range(32)]).to(device)
    y = torch.stack([dataset[i][1] for i in range(32)]).to(device)
    model.train()
    history = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = quantile_loss(model(x), y, QUANTILES)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if step % 20 == 0 or step == steps - 1:
            print(f"[overfit] adım {step:4d}  kayıp {loss.item():.4f}")
    return {"first_loss": history[0], "last_loss": history[-1], "steps": steps}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = get_device(args.device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES)

    # Veri: ADR-013 hizalaması, scaler yalnız train'e fit
    panel = prepare_panel(load_eda_dataset(args.data), FEATURE_SETS[args.feature_set])
    anchors = window_anchors(panel.ts, panel.groups, panel.anchor_ok, LOOKBACK, HORIZON)
    splits = split_anchors(anchors, panel.ts, HORIZON)
    print("[veri] pencere:", {k: len(v) for k, v in splits.items()}, "| öznitelik:", len(panel.feature_names))
    joblib.dump(
        {
            "imputer": panel.imputer,
            "feature_scaler": panel.feature_scaler,
            "target_scaler": panel.target_scaler,
            "feature_names": panel.feature_names,
        },
        args.out_dir / "preprocess.joblib",
    )

    train_ds = WindowDataset(panel.features, panel.target, splits["train"], LOOKBACK, HORIZON)
    val_ds = WindowDataset(panel.features, panel.target, splits["val"], LOOKBACK, HORIZON)

    model = CNNTFTHybrid(
        n_features=len(panel.feature_names), lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[model] parametre: {sum(p.numel() for p in model.parameters()):,} | cihaz: {device}")

    report = {
        "config": config,
        "environment": environment(device),
        "n_windows": {k: len(v) for k, v in splits.items()},
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if args.overfit_steps > 0:
        report["overfit"] = overfit_one_batch(model, optimizer, train_ds, args.overfit_steps, device)
        (args.out_dir / "overfit.json").write_text(json.dumps(report, indent=2))
        return

    last_path = args.out_dir / "last.pt"
    best_path = args.out_dir / "best.pt"
    stopper = EarlyStopping(args.patience)
    start_epoch, start_batch = 0, 0
    if args.resume:
        ckpt = load_checkpoint(last_path, model, optimizer, device=str(device))
        start_epoch, start_batch = ckpt["epoch"], ckpt["batch"]
        if "early_stop" in ckpt:  # erken durdurma öncesi last.pt'ler (SMOKE-001) bu anahtarı taşımaz
            stopper.load_state_dict(ckpt["early_stop"])
        # map_location RNG durumunu da GPU'ya taşır; set_rng_state CPU ByteTensor ister.
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if ckpt["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])
        print(f"[devam] epoch {start_epoch}, batch {start_batch}'den sürüyor | erken durdurma {stopper.state_dict()}")

    pin = device.type == "cuda"
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )
    target_mean = float(panel.target_scaler.mean_[0])
    target_std = float(panel.target_scaler.scale_[0])
    report["epochs"] = []

    for epoch in range(start_epoch, args.epochs):
        if stopper.should_stop:
            print(f"[erken durdurma] {stopper.patience} epoch iyileşme yok; en iyi epoch {stopper.best_epoch}")
            break
        # Epoch'a bağlı seed: devamda karıştırma sırası aynı kalır
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, generator=generator,
            num_workers=args.num_workers, pin_memory=pin,
        )

        def checkpoint(batch_idx: int, loss: float, epoch: int = epoch) -> None:
            if (batch_idx + 1) % args.ckpt_every == 0:
                save_last(last_path, model, optimizer, epoch, batch_idx + 1, config, stopper)
                print(f"[ckpt] epoch {epoch} batch {batch_idx + 1}  kayıp {loss:.4f}")

        train = train_epoch(
            model, train_loader, optimizer, QUANTILES, device,
            max_batches=args.max_train_batches, start_batch=start_batch, on_batch_end=checkpoint,
        )
        epoch_done = train["end_batch"] >= len(train_loader)
        start_batch = 0

        val = evaluate(
            model, val_loader, QUANTILES, device,
            max_batches=args.max_val_batches, target_mean=target_mean, target_std=target_std,
        )
        # last.pt val'den sonra yazılır: val sırasında kopan koşu devamda bu epoch'un val'ini atlamaz
        if epoch_done and stopper.step(val["loss"], epoch):
            save_best(best_path, model, epoch, val, config)
            print(f"[best] epoch {epoch}  val kayıp {val['loss']:.4f} → {best_path.name}")
        save_last(
            last_path, model, optimizer,
            epoch + 1 if epoch_done else epoch, 0 if epoch_done else train["end_batch"], config, stopper,
        )
        full_epoch_min = train["sec_per_batch"] * len(train_loader) / 60
        print(
            f"[epoch {epoch}] train kayıp {train['first_loss']:.4f} → {train['last_loss']:.4f} "
            f"| val kayıp {val['loss']:.4f}  RMSE {val['rmse_kw']:.4f} kW  kesişme {val['crossing_rate']:.3f} "
            f"| {train['sec_per_batch']:.3f} sn/batch → tam epoch ≈ {full_epoch_min:.1f} dk"
        )
        report["epochs"].append(
            {"epoch": epoch, "train": train, "val": val,
             "train_batches_per_epoch": len(train_loader), "est_full_epoch_min": full_epoch_min,
             "early_stop": stopper.state_dict()}
        )

    report["early_stopping"] = {**stopper.state_dict(), "patience": args.patience, "stopped": stopper.should_stop}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (args.out_dir / f"metrics_{stamp}.json").write_text(json.dumps(report, indent=2))
    print("[bitti] metrikler:", args.out_dir / f"metrics_{stamp}.json")


if __name__ == "__main__":
    main()
