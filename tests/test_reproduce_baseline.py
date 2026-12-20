"""reproduce_baseline.compare: NaN metrik ve satır sayısı sapması PASS vermemeli (Tur 4 C7)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_baseline.py"
    spec = importlib.util.spec_from_file_location("reproduce_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rb = _load()
EXPECTED = pd.Series({"n_test": 100, "rmse": 0.5, "mae": 0.25, "r2": 0.8, "smape": 30.0})


def _report(**override):
    return {**EXPECTED.to_dict(), **override}


def test_exact_match_passes():
    ok, problems = rb.compare("m", _report(), EXPECTED)
    assert ok and problems == []


def test_within_tolerance_passes():
    assert rb.compare("m", _report(rmse=0.5005), EXPECTED)[0]


@pytest.mark.parametrize("metric", ["rmse", "mae", "r2", "smape"])
def test_nan_metric_fails(metric):
    ok, problems = rb.compare("m", _report(**{metric: np.nan}), EXPECTED)
    assert not ok and metric in problems[0]


def test_row_count_mismatch_fails():
    ok, problems = rb.compare("m", _report(n_test=99), EXPECTED)
    assert not ok and "n_test" in problems[0]
