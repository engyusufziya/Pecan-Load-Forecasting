"""fidelity: §7a sadakat sınamasının yapı taşları (ADR-013)."""

from __future__ import annotations

import numpy as np

from pecan_forecasting.fidelity import (
    fidelity_verdict,
    permute_columns,
    q50_rmse,
    random_groups,
    window_rows,
)


def test_window_rows_covers_lookback_unique_sorted():
    rows = window_rows(np.array([5, 6, 20]), lookback=3)
    assert rows.tolist() == [3, 4, 5, 6, 18, 19, 20]


def test_permute_columns_only_touches_selected_rows_and_cols():
    rng = np.random.default_rng(0)
    x = np.arange(40, dtype=np.float32).reshape(10, 4)
    rows = np.arange(2, 8)
    out = permute_columns(x, rows, [1, 3], rng)
    untouched = np.setdiff1d(np.arange(10), rows)
    np.testing.assert_array_equal(out[untouched], x[untouched])
    np.testing.assert_array_equal(out[:, [0, 2]], x[:, [0, 2]])
    for c in (1, 3):  # aynı değerler, yalnız yer değiştirmiş
        np.testing.assert_array_equal(np.sort(out[rows, c]), np.sort(x[rows, c]))
    assert not np.shares_memory(out, x)
    np.testing.assert_array_equal(x, np.arange(40, dtype=np.float32).reshape(10, 4))


def test_permute_columns_reproducible_with_seed():
    x = np.random.default_rng(1).normal(size=(50, 3))
    rows = np.arange(50)
    a = permute_columns(x, rows, [0], np.random.default_rng(42))
    b = permute_columns(x, rows, [0], np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[:, 0], x[:, 0])


def test_random_groups_distinct_within_group_and_reproducible():
    g1 = random_groups(45, 5, 10, seed=42)
    g2 = random_groups(45, 5, 10, seed=42)
    assert len(g1) == 10
    for a, b in zip(g1, g2):
        np.testing.assert_array_equal(a, b)
        assert len(set(a.tolist())) == 5 and a.max() < 45


def test_q50_rmse_uses_sorted_quantiles():
    y = np.zeros((2, 2))
    # Ham q50 = 3.0 (kesişmiş); sıralama sonrası orta değer 2.0
    q_raw = np.array([[[2.0, 3.0, 1.0]] * 2] * 2)
    out = q50_rmse(y, q_raw, [0.1, 0.5, 0.9])
    assert np.isclose(out["rmse_pooled"], 2.0)
    assert set(out) == {"rmse_h1", "rmse_h2", "rmse_pooled"}


def test_fidelity_verdict():
    v = fidelity_verdict(0.3, np.array([0.1, 0.2, 0.35]))
    assert v["passed"] and v["n_random_ge_top5"] == 1
    assert np.isclose(v["delta_random_mean"], 0.65 / 3)
    assert not fidelity_verdict(0.1, np.array([0.2, 0.3]))["passed"]


def test_permute_columns_uses_independent_permutation_per_column():
    """R3/R5 (Tur 4): kolonlar ortak satır permütasyonu paylaşmaz (ör. hour_sin/hour_cos ayrışır)."""
    n = 200
    x = np.tile(np.arange(n, dtype=np.float64)[:, None], (1, 3))  # üç özdeş kolon
    rows = np.arange(n)
    out = permute_columns(x, rows, [0, 1, 2], np.random.default_rng(7))
    for c in range(3):
        np.testing.assert_array_equal(np.sort(out[:, c]), x[:, c])
    # Ortak permütasyonda kolonlar satır satır aynı kalırdı; bağımsızda neredeyse hiç örtüşmez
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        assert np.mean(out[:, a] == out[:, b]) < 0.05
