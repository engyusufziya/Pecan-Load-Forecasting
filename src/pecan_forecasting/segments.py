"""Segment analizi (ADR-013 §6): ortak (hane, t0) kümesindeki tahminlerin betimsel kırılımı.

Segmentler hedef zamanına (`target_utc`) göre kurulur: saat dilimi ve ay Austin yerel saatiyle
(America/Chicago), solar sahipliği hane düzeyinde (`solar_owner`, train'den). Segmentlerde DM
uygulanmaz (çoklu test); sonuçlar betimseldir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOCAL_TZ = "America/Chicago"
HOUR_BANDS = ["00–06", "06–12", "12–18", "18–24"]


def add_segments(df: pd.DataFrame, solar_owner: pd.Series) -> pd.DataFrame:
    """`hour_band`, `month`, `solar` kolonlarını ekler; `solar_owner` dataid → 0/1."""
    local = pd.DatetimeIndex(df["target_utc"]).tz_convert(LOCAL_TZ)
    out = df.copy()
    out["hour_band"] = np.array(HOUR_BANDS)[local.hour // 6]
    # Yerel yıl-ay ("2018-10"): sabit "Eki 16–31" etiketi test başındaki yerel 15 Ekim akşamını
    # yanlış adlandırıyor, val'de Eylül'ü NaN yapıyordu (R7/R4/R3 denetimi, Tur 4)
    out["month"] = local.strftime("%Y-%m").to_numpy()
    owner = df["dataid"].map(solar_owner)
    if owner.isna().any():
        raise ValueError("Bazı hanelerin solar_owner değeri yok.")
    out["solar"] = np.where(owner.astype(int) == 1, "solarlı", "solarsız")
    return out


def segment_table(df: pd.DataFrame, segment: str, models: list[str], ref: str = "persistence") -> pd.DataFrame:
    """Segment × ufuk (1…H + havuz) × model: n, RMSE, MAE, `ref`'e göre beceri."""
    rows = []
    for (value, h), part in _with_pooled(df).groupby([segment, "h"], sort=True):
        err = {m: part[m].to_numpy() - part["y"].to_numpy() for m in models + [ref]}
        ref_rmse = float(np.sqrt(np.mean(err[ref] ** 2)))
        for m in models:
            r = float(np.sqrt(np.mean(err[m] ** 2)))
            rows.append({
                "segment": segment, "value": value, "horizon": h, "model": m, "n": len(part),
                "rmse": r, "mae": float(np.mean(np.abs(err[m]))), "skill": 1 - r / ref_rmse if ref_rmse > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def household_table(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Hane × ufuk (1…H + havuz) başına RMSE; geniş biçim, her model bir kolon."""
    a = _with_pooled(df)
    sq = a[models].sub(a["y"], axis=0) ** 2
    sq[["dataid", "h"]] = a[["dataid", "h"]]
    out = np.sqrt(sq.groupby(["dataid", "h"])[models].mean())
    return out.reset_index().rename(columns={"h": "horizon"})


def _with_pooled(df: pd.DataFrame) -> pd.DataFrame:
    """Ufuk kolonunu metne çevirir ve tüm satırları bir kez daha `pooled` ufkuyla ekler."""
    a = df.assign(h=df["h"].astype(str))
    return pd.concat([a, df.assign(h="pooled")], ignore_index=True)
