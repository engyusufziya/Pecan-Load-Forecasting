"""Ortak test fixture'ları — küçük sentetik panel verisi.

Gerçek parquet'e dokunmaz; tüm testler milisaniyeler içinde koşar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def panel_df() -> pd.DataFrame:
    """2 haneli, ADR-009 split sınırlarını kapsayan sentetik 15dk panel.

    Aralık: 2018-08-30 → 2018-10-20 (UTC) — train/val ve val/test
    sınırlarının her iki yakasında da satır bulunur.
    """
    ts = pd.date_range("2018-08-30", "2018-10-20", freq="15min", tz="UTC")
    frames = []
    rng = np.random.default_rng(42)
    for dataid in (100, 200):
        frames.append(
            pd.DataFrame(
                {
                    "dataid": dataid,
                    "ts_utc": ts,
                    "net_load": rng.normal(loc=dataid / 100, scale=0.5, size=len(ts)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def two_household_series() -> pd.DataFrame:
    """Hane bazlı lag sızıntısını yakalamak için ayırt edilebilir iki seri.

    Hane 1'in tüm değerleri 1000'ler, hane 2'ninkiler 2000'ler bandında —
    lag bir haneden diğerine taşarsa değer bandından anında belli olur.
    """
    ts = pd.date_range("2018-01-01", periods=10, freq="15min", tz="UTC")
    rows = []
    for dataid, base in ((1, 1000.0), (2, 2000.0)):
        for i, t in enumerate(ts):
            rows.append({"dataid": dataid, "local_15min": t, "net_load": base + i})
    return pd.DataFrame(rows)


@pytest.fixture
def leak_panel() -> pd.DataFrame:
    """3 haneli, train sınırını (2018-08-31) kapsayan sentetik ölçüm paneli.

    Hane 100 ve 200 solarlı, 300 solarsız. `dishwasher1` hiçbir hanede ölçülmüyor.
    Aralık: 2018-08-28 → 2018-09-04 (UTC), 15 dk.
    """
    ts = pd.date_range("2018-08-28", "2018-09-04 23:45", freq="15min", tz="UTC")
    rng = np.random.default_rng(42)
    sun = np.clip(np.sin((ts.hour + ts.minute / 60 - 6) / 12 * np.pi), 0, None)
    frames = []
    for dataid, capacity in ((100, 4.0), (200, 6.0), (300, 0.0)):
        n = len(ts)
        solar = capacity * sun * rng.uniform(0.6, 1.0, n) if capacity else np.full(n, np.nan)
        gross = rng.uniform(0.3, 3.0, n)
        frames.append(
            pd.DataFrame(
                {
                    "dataid": dataid,
                    "ts_utc": ts,
                    "grid": gross - np.nan_to_num(solar),
                    "solar": solar,
                    "air1": rng.uniform(0.0, 2.0, n),
                    "furnace1": rng.uniform(0.0, 0.5, n),
                    "dishwasher1": np.nan,
                    "refrigerator1": rng.uniform(0.05, 0.2, n),
                    "grid_1m_std": rng.uniform(0.0, 0.5, n),
                    "grid_1m_range": rng.uniform(0.0, 1.5, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def hourly_weather() -> pd.DataFrame:
    """`leak_panel` aralığını kapsayan saatlik sıcaklık (günlük döngü + gürültü)."""
    ts = pd.date_range("2018-08-28", "2018-09-04 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    temp = 25 + 8 * np.sin((ts.hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.5, len(ts))
    return pd.DataFrame({"timestamp": ts, "temperature_2m": temp})
