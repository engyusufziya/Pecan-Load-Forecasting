"""CNN-TFT için pencere verisi (ADR-013 hizalaması).

Hizalama (ADR-013 §2):
    t0     = son ölçülen adım
    çapa a = t0 + 1  (modelin gördüğü son satır; ölçüm öznitelikleri ≥ 1 adım gecikmeli)
    X      = öznitelik satırları a − lookback + 1 … a      → [lookback, n_features]
    y      = hedef                a … a + horizon − 1      → [horizon]

Ham hedef X'e girmez; geçmiş hedef yalnız B_tight'taki gecikmeli kolonlarla (lag_1, …) görülür.
Böylece CNN-TFT, LightGBM ile aynı satırları ve aynı bilgi kümesini görür.

Pencereler bellekte tutulmaz: `WindowDataset` 2B tablodan indeksle keser
(train dönemi ~553 bin pencere × 96 × 45 ≈ 9,5 GB yerine tablo ~160 MB).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pecan_forecasting.data import TARGET, TRAIN_END, VAL_END

STEP = pd.Timedelta(minutes=15)

# Baseline ile aynı satır kümesi: bu kolonlar boşsa satır tahmin çapası olamaz
# (scripts/reproduce_baseline.py::prepare_features, ADR-013 ortak küme).
ANCHOR_REQUIRED: list[str] = ["lag_672", "roll_mean_672"]


@dataclass
class Panel:
    """Hane + zamana göre sıralı, ölçeklenmiş 2B tablo."""

    features: np.ndarray        # [N, F] float32, ölçekli, NaN yok
    target: np.ndarray          # [N] float32, ölçekli
    ts: pd.DatetimeIndex        # [N] UTC
    groups: np.ndarray          # [N] dataid
    anchor_ok: np.ndarray       # [N] bool
    feature_names: list[str]
    imputer: SimpleImputer
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


def prepare_panel(df: pd.DataFrame, feature_cols: list[str], train_end: str = TRAIN_END) -> Panel:
    """Sıralama, season one-hot, medyan doldurma ve ölçekleme.

    Doldurucu ve scaler'lar yalnız train satırlarına (ts ≤ train_end, çapa olabilen) fit edilir.
    """
    data = df.sort_values(["dataid", "ts_utc"]).reset_index(drop=True)
    if TARGET in feature_cols:
        raise ValueError(f"Hedef ({TARGET}) öznitelik listesinde olamaz.")

    feature_names = list(feature_cols)
    if "season" in feature_names:
        dummies = pd.get_dummies(data["season"], prefix="season", dtype="float32")
        data = pd.concat([data, dummies], axis=1)
        feature_names = [c for c in feature_names if c != "season"] + list(dummies.columns)

    X = data[feature_names].astype("float32").to_numpy()
    y = data[[TARGET]].astype("float32").to_numpy()
    ts = pd.DatetimeIndex(pd.to_datetime(data["ts_utc"], utc=True))
    anchor_ok = data[ANCHOR_REQUIRED].notna().all(axis=1).to_numpy()

    fit_rows = (ts <= pd.Timestamp(train_end, tz="UTC")) & anchor_ok

    imputer = SimpleImputer(strategy="median").fit(X[fit_rows])
    X = imputer.transform(X)
    feature_scaler = StandardScaler().fit(X[fit_rows])
    target_scaler = StandardScaler().fit(y[fit_rows])

    return Panel(
        features=feature_scaler.transform(X).astype("float32"),
        target=target_scaler.transform(y).ravel().astype("float32"),
        ts=ts,
        groups=data["dataid"].to_numpy(),
        anchor_ok=anchor_ok,
        feature_names=feature_names,
        imputer=imputer,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )


def window_anchors(
    ts: pd.DatetimeIndex,
    groups: np.ndarray,
    anchor_ok: np.ndarray,
    lookback: int = 96,
    horizon: int = 4,
) -> np.ndarray:
    """Geçerli çapa indeksleri: pencere tek hanede ve 15 dk adımlarla kesintisiz.

    Kesinti = hane değişimi ya da 15 dk'dan farklı adım. `breaks` kümülatif toplamı,
    [s, e] aralığında kesinti olup olmadığını O(1)'de söyler: cum[e] − cum[s] == 0.
    """
    n = len(ts)
    groups = np.asarray(groups)
    step_ok = np.zeros(n, dtype=bool)
    # Timedelta karşılaştırması zaman birimine (ns / us) bağlı değil
    step_ok[1:] = (groups[1:] == groups[:-1]) & np.asarray(ts[1:] - ts[:-1] == STEP)
    cum = np.cumsum(~step_ok)

    a = np.arange(lookback - 1, n - horizon + 1)
    start = a - lookback + 1
    end = a + horizon - 1
    contiguous = cum[end] - cum[start] == 0
    return a[contiguous & np.asarray(anchor_ok)[a]]


def split_anchors(
    anchors: np.ndarray,
    ts: pd.DatetimeIndex,
    horizon: int = 4,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
) -> dict[str, np.ndarray]:
    """Çapaları hedef zamanlarına göre böler (ADR-009): hedeflerin tamamı aynı dönemde.

    Girdi penceresi önceki döneme uzanabilir (geçmiş bilgi); hedef asla sonraki döneme taşmaz.
    """
    first = ts[anchors]
    last = ts[anchors + horizon - 1]
    t_end = pd.Timestamp(train_end, tz="UTC")
    v_end = pd.Timestamp(val_end, tz="UTC")
    return {
        "train": anchors[last <= t_end],
        "val": anchors[(first > t_end) & (last <= v_end)],
        "test": anchors[first > v_end],
    }


class WindowDataset(torch.utils.data.Dataset):
    """Çapa indeksinden (X, y) penceresi keser; pencereler önceden üretilmez."""

    def __init__(
        self,
        features: np.ndarray,
        target: np.ndarray,
        anchors: np.ndarray,
        lookback: int = 96,
        horizon: int = 4,
    ) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.target = torch.as_tensor(target, dtype=torch.float32)
        self.anchors = np.asarray(anchors)
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        a = int(self.anchors[i])
        x = self.features[a - self.lookback + 1 : a + 1]   # [lookback, F]
        y = self.target[a : a + self.horizon]              # [horizon]
        return x, y
