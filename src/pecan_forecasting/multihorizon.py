"""Çok ufuklu baseline'lar (ADR-013 §1–3): persistence, SN_lag96, LightGBM direct.

Hizalama CNN-TFT ile aynıdır (`sequences.py`):
    t0         = son ölçülen adım; çapa satırı t0 + 1
    persistence  ŷ(t0+h) = y(t0)
    SN_lag96     ŷ(t0+h) = y(t0+h−96)
    LightGBM     satır(t0+1) → y(t0+h), ufuk başına bir model

Bütün hedef ve kaynak değerleri (hane, zaman damgası) ile aranır, satır kaydırmayla aranmaz.
Böylece flag2 boşlukları ve hane sınırları kendiliğinden NaN verir; komşu satır sızmaz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from pecan_forecasting.data import TARGET
from pecan_forecasting.sequences import ANCHOR_REQUIRED, STEP

SEASONAL_LAG = 96

# BASE-018 ile aynı (notebooks/04_baseline_model.ipynb hücre 2 ve 16)
LGB_PARAMS: dict = dict(
    objective="regression",
    metric="rmse",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)
NUM_BOOST_ROUND = 2000
ES_ROUNDS = 50


def prepare_rows(
    data: pd.DataFrame, feature_cols: list[str], imputer: SimpleImputer | None = None
) -> tuple[np.ndarray, pd.DataFrame, list[str], SimpleImputer]:
    """BASE-018 öznitelik hazırlığı + (dataid, ts_utc) anahtarı.

    `scripts/reproduce_baseline.py::prepare_features` ile aynı adımlar ve aynı satır sırası:
    season one-hot, `lag_672`/`roll_mean_672` boş satırlar düşer, medyan doldurucu train'e fit.
    """
    data = data.copy()
    feature_names = list(feature_cols)
    if "season" in feature_names and "season" in data.columns:
        dummies = pd.get_dummies(data["season"], prefix="season", dtype="float32")
        data = pd.concat([data, dummies], axis=1)
        feature_names = [c for c in feature_names if c != "season"] + list(dummies.columns)
    feature_names = [c for c in feature_names if c in data.columns]

    key_lags = [c for c in ANCHOR_REQUIRED if c in data.columns]
    if key_lags:
        data = data.dropna(subset=key_lags)

    X = data[feature_names].astype("float32")
    if imputer is None:
        imputer = SimpleImputer(strategy="median").fit(X)
    keys = pd.DataFrame(
        {"dataid": data["dataid"].to_numpy(), "ts_utc": pd.DatetimeIndex(data["ts_utc"])}
    )
    return imputer.transform(X), keys, feature_names, imputer


def target_lookup(df: pd.DataFrame) -> pd.Series:
    """(dataid, ts_utc) → hedef (kW, float64)."""
    s = df.set_index(["dataid", "ts_utc"])[TARGET].astype("float64")
    if not s.index.is_unique:
        raise ValueError("(dataid, ts_utc) tekil değil.")
    return s


def lookup(series: pd.Series, dataid, ts) -> np.ndarray:
    """Anahtar bulunmazsa NaN (boşluk ya da hane sınırı)."""
    idx = pd.MultiIndex.from_arrays([np.asarray(dataid), pd.DatetimeIndex(ts)])
    return series.reindex(idx).to_numpy()


def row_positions(keys: pd.DataFrame, dataid, ts) -> np.ndarray:
    """Öznitelik satırının `keys` içindeki konumu; yoksa −1."""
    idx = pd.MultiIndex.from_arrays([keys["dataid"].to_numpy(), pd.DatetimeIndex(keys["ts_utc"])])
    query = pd.MultiIndex.from_arrays([np.asarray(dataid), pd.DatetimeIndex(ts)])
    return idx.get_indexer(query)


def direct_targets(
    keys: pd.DataFrame, y_lookup: pd.Series, h: int, period_end: str
) -> tuple[np.ndarray, np.ndarray]:
    """LightGBM direct eğitim çifti: satır(t0+1) → y(t0+h), yani satırdan h − 1 adım sonrası.

    Hedef aynı hanede ve `period_end`'i aşmaz: train hedefi val'e, val hedefi teste taşmaz.

    Returns:
        y [n] (geçersizde NaN), ok [n] bool.
    """
    target_ts = pd.DatetimeIndex(keys["ts_utc"]) + (h - 1) * STEP
    y = lookup(y_lookup, keys["dataid"], target_ts)
    ok = np.isfinite(y) & np.asarray(target_ts <= pd.Timestamp(period_end, tz="UTC"))
    return y, ok


def anchor_arrays(
    preds: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """CNN-TFT uzun tahmin tablosu (`evaluate_hybrid.predictions_frame`) → çapalar + geniş diziler.

    Returns:
        anchors (dataid, t0_utc) [n], y [n, H], y_persist [n], q_raw [n, H, Q].
    """
    p = preds.sort_values(["dataid", "t0_utc", "h"], kind="stable").reset_index(drop=True)
    n = len(p) // horizon
    if len(p) != n * horizon or not (p["h"].to_numpy().reshape(n, horizon) == np.arange(1, horizon + 1)).all():
        raise ValueError("Her çapada h = 1…H satırlarının tamamı olmalı.")
    # h deseni tutsa da blok iki ayrı çapayı birleştirebilir (ör. A'nın h=1'i + B'nin h=2'si);
    # her blokta (dataid, t0) aynı olmalı (R6b denetimi, Tur 4).
    for col in ("dataid", "t0_utc"):
        block = p[col].to_numpy().reshape(n, horizon)
        if not (block == block[:, :1]).all():
            raise ValueError(f"Bir çapa bloğunda {col} farklı: eksik ufuk başka çapayla birleşmiş.")
    anchors = p.iloc[::horizon][["dataid", "t0_utc"]].reset_index(drop=True)
    qcols = sorted((c for c in p.columns if c.startswith("q") and c.endswith("_raw")),
                   key=lambda c: int(c[1:-4]))
    y = p["y"].to_numpy().reshape(n, horizon)
    y_persist = p["y_persist"].to_numpy()[::horizon]
    q_raw = p[qcols].to_numpy().reshape(n, horizon, len(qcols))
    return anchors, y, y_persist, q_raw


def naive_forecasts(
    anchors: pd.DataFrame, y_lookup: pd.Series, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gerçek değer ve iki naive tahmin, çapa başına.

    Returns:
        y [n, H] = y(t0+h), persist [n] = y(t0), sn [n, H] = y(t0+h−96).
    """
    d, t0 = anchors["dataid"], pd.DatetimeIndex(anchors["t0_utc"])
    y = np.column_stack([lookup(y_lookup, d, t0 + h * STEP) for h in range(1, horizon + 1)])
    persist = lookup(y_lookup, d, t0)
    sn = np.column_stack(
        [lookup(y_lookup, d, t0 + (h - SEASONAL_LAG) * STEP) for h in range(1, horizon + 1)]
    )
    return y, persist, sn


def common_mask(*arrays: np.ndarray) -> np.ndarray:
    """Ortak küme (ADR-013 §3): çapa, bütün modellerin bütün ufuklarında geçerliyse kalır."""
    ok = None
    for a in arrays:
        valid = np.isfinite(a).reshape(len(a), -1).all(axis=1)
        ok = valid if ok is None else ok & valid
    return ok
