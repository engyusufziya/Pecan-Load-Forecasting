"""CNN-TFT pencere verisi testleri (`sequences.py`).

Korunan sözleşmeler:
    1. ADR-013 hizalaması: X'in son satırı çapa (t0+1), y'nin ilk değeri hedef(t0+1)
    2. Ham hedef X'e girmez
    3. Pencere tek hanede ve 15 dk adımlarla kesintisiz (hane geçişi / zaman boşluğu yok)
    4. Çapa olamayan satırlar (lag_672 boş) pencere üretmez — baseline ile ortak küme
    5. Split hedef zamanına göre: train hedefleri ≤ TRAIN_END, val/test çapaları sonraki dönemde
    6. Doldurucu ve scaler yalnız train satırlarına fit edilir
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.data import TARGET, TRAIN_END, VAL_END
from pecan_forecasting.sequences import (
    WindowDataset,
    prepare_panel,
    split_anchors,
    window_anchors,
)

LOOKBACK = 8
HORIZON = 2


def _sequence_df(panel_df: pd.DataFrame) -> pd.DataFrame:
    """`panel_df`'e iki öznitelik, season ve çapa kolonları ekler; satırları karıştırır."""
    df = panel_df.copy()
    rng = np.random.default_rng(0)
    df["f_signal"] = rng.normal(size=len(df))
    df["f_with_nan"] = rng.normal(size=len(df))
    df.loc[df.index[::7], "f_with_nan"] = np.nan
    df["season"] = pd.Categorical(
        np.where(df["ts_utc"].dt.month >= 9, "fall", "summer"), categories=["fall", "summer"]
    )
    df["lag_672"] = 1.0
    df["roll_mean_672"] = 1.0
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


FEATURES = ["f_signal", "f_with_nan", "season"]


@pytest.fixture
def seq_panel(panel_df):
    return prepare_panel(_sequence_df(panel_df), FEATURES)


class TestPreparePanel:
    def test_sorted_by_household_then_time(self, seq_panel):
        order = pd.DataFrame({"g": seq_panel.groups, "ts": seq_panel.ts})
        assert order.equals(order.sort_values(["g", "ts"]))

    def test_target_not_in_features(self, seq_panel, panel_df):
        assert TARGET not in seq_panel.feature_names
        with pytest.raises(ValueError):
            prepare_panel(_sequence_df(panel_df), FEATURES + [TARGET])

    def test_season_one_hot_and_no_nan(self, seq_panel):
        assert "season" not in seq_panel.feature_names
        assert {"season_fall", "season_summer"} <= set(seq_panel.feature_names)
        assert np.isfinite(seq_panel.features).all()

    def test_scalers_fit_on_train_only(self, panel_df):
        df = _sequence_df(panel_df)
        base = prepare_panel(df, FEATURES)
        shifted = df.copy()
        after_train = shifted["ts_utc"] > pd.Timestamp(TRAIN_END, tz="UTC")
        shifted.loc[after_train, ["f_signal", TARGET]] += 1000.0
        moved = prepare_panel(shifted, FEATURES)
        np.testing.assert_allclose(moved.feature_scaler.mean_, base.feature_scaler.mean_)
        np.testing.assert_allclose(moved.target_scaler.mean_, base.target_scaler.mean_)


class TestWindowAnchors:
    def test_adr013_alignment(self, seq_panel):
        anchors = window_anchors(seq_panel.ts, seq_panel.groups, seq_panel.anchor_ok, LOOKBACK, HORIZON)
        ds = WindowDataset(seq_panel.features, seq_panel.target, anchors, LOOKBACK, HORIZON)
        x, y = ds[0]
        a = anchors[0]
        assert x.shape == (LOOKBACK, len(seq_panel.feature_names))
        assert y.shape == (HORIZON,)
        np.testing.assert_array_equal(x[-1].numpy(), seq_panel.features[a])   # son görülen satır = t0+1
        assert y[0].item() == seq_panel.target[a]                             # ilk hedef = y(t0+1)

    def test_no_window_crosses_household(self, seq_panel):
        anchors = window_anchors(seq_panel.ts, seq_panel.groups, seq_panel.anchor_ok, LOOKBACK, HORIZON)
        g = seq_panel.groups
        assert (g[anchors - LOOKBACK + 1] == g[anchors + HORIZON - 1]).all()

    def test_time_gap_breaks_windows(self):
        ts = pd.DatetimeIndex(
            list(pd.date_range("2018-01-01", periods=10, freq="15min", tz="UTC"))
            + list(pd.date_range("2018-01-01 05:00", periods=10, freq="15min", tz="UTC"))
        )
        groups = np.zeros(len(ts), dtype=int)
        anchors = window_anchors(ts, groups, np.ones(len(ts), dtype=bool), LOOKBACK, HORIZON)
        # Boşluk 9 → 10 arasında; hiçbir pencere iki parçayı birden kapsamaz
        assert all((a - LOOKBACK + 1 >= 10) or (a + HORIZON - 1 <= 9) for a in anchors)
        assert len(anchors) == 2 * (10 - LOOKBACK - HORIZON + 2)

    def test_anchor_ok_filters(self, seq_panel):
        anchor_ok = seq_panel.anchor_ok.copy()
        anchor_ok[: len(anchor_ok) // 2] = False
        anchors = window_anchors(seq_panel.ts, seq_panel.groups, anchor_ok, LOOKBACK, HORIZON)
        assert anchor_ok[anchors].all()


class TestSplitAnchors:
    def test_targets_stay_in_their_period(self, seq_panel):
        anchors = window_anchors(seq_panel.ts, seq_panel.groups, seq_panel.anchor_ok, LOOKBACK, HORIZON)
        splits = split_anchors(anchors, seq_panel.ts, HORIZON)
        ts = seq_panel.ts
        t_end = pd.Timestamp(TRAIN_END, tz="UTC")
        v_end = pd.Timestamp(VAL_END, tz="UTC")
        assert (ts[splits["train"] + HORIZON - 1] <= t_end).all()
        assert (ts[splits["val"]] > t_end).all() and (ts[splits["val"] + HORIZON - 1] <= v_end).all()
        assert (ts[splits["test"]] > v_end).all()
        assert all(len(v) > 0 for v in splits.values())
