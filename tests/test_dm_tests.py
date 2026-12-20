"""dm_tests.py: ADR-013 §8 kategorisi, aile içi Holm ve h=1 tutucu birleştirme kuralı (§5)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.metrics import holm_adjust


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "dm_tests.py"
    spec = importlib.util.spec_from_file_location("dm_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dm = _load()


@pytest.mark.parametrize("reject,diff,expected", [
    (False, -1.0, "ayırt edilemez"),
    (True, -1.0, "anlamlı daha iyi"),
    (True, 1.0, "anlamlı daha kötü"),
])
def test_category(reject, diff, expected):
    assert dm.category(reject, diff) == expected


def _verdict_table(primary: str, daily: str) -> pd.DataFrame:
    return pd.DataFrame({
        "family": ["primary", "primary", "daily_h1"],
        "h": [1, 2, 1],
        "category": [primary, "anlamlı daha iyi", daily],
    })


@pytest.mark.parametrize("primary,daily,expected", [
    ("anlamlı daha kötü", "anlamlı daha kötü", "anlamlı daha kötü"),
    ("anlamlı daha kötü", "ayırt edilemez", "ayırt edilemez"),     # çelişki → reddetmeyen
    ("ayırt edilemez", "anlamlı daha iyi", "ayırt edilemez"),
    ("anlamlı daha iyi", "anlamlı daha iyi", "anlamlı daha iyi"),
])
def test_h1_verdict_is_conservative(primary, daily, expected):
    assert dm.h1_verdict(_verdict_table(primary, daily)) == expected


def test_run_family_groups_by_timestamp_and_applies_holm_within_family():
    rng = np.random.default_rng(0)
    ts = pd.date_range("2018-10-16", periods=100, freq="15min", tz="UTC")
    frames = []
    for h in dm.HORIZONS:
        for dataid in (1, 2):
            y = rng.normal(0, 1, ts.size)
            frames.append(pd.DataFrame({
                "h": h, "dataid": dataid, "target_utc": ts, "y": y,
                "cnn_q50": y + rng.normal(0, 0.3, ts.size),
                "lgb_direct": y + rng.normal(0, 0.3, ts.size),
            }))
    preds = pd.concat(frames, ignore_index=True)
    table = dm.run_family(preds, "primary", "cnn_q50", "lgb_direct", 2, "target_utc", dm.HORIZONS)
    assert list(table["h"]) == dm.HORIZONS
    assert (table["n"] == ts.size).all()                  # 2 hane bir zaman damgasında birleşir
    np.testing.assert_allclose(table["p_holm"], holm_adjust(table["p_value"]))
    assert (table["reject_05"] == (table["p_holm"] < dm.ALPHA)).all()
