"""Feature engineering testleri (T4) — zamansal özellikler ve pencereleme.

Korunan sözleşmeler:
    1. Döngüsel (sin/cos) özellikler [-1, 1] aralığında ve bilinen açılarda doğru
    2. hour/dayofweek/month değer aralıkları geçerli
    3. is_weekend / is_holiday bayrakları doğru
    4. create_windows şekilleri, hedef hizalaması ve kenar durumları
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.features import add_temporal_features, create_windows


# ─────────────────────────────────────────────
# 1. Zamansal döngüsel özellikler
# ─────────────────────────────────────────────

@pytest.fixture
def one_day_utc() -> pd.DataFrame:
    """2018-07-04 (Çarşamba, ABD tatili) boyunca 15dk UTC zaman damgaları."""
    ts = pd.date_range("2018-07-04 00:00", "2018-07-04 23:45", freq="15min", tz="UTC")
    return pd.DataFrame({"local_15min": ts})


class TestTemporalFeatures:
    def test_cyclical_features_within_unit_range(self, one_day_utc):
        out = add_temporal_features(one_day_utc)
        for col in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"):
            assert out[col].between(-1.0, 1.0).all(), f"{col} [-1,1] dışına çıktı"

    def test_hour_sin_cos_known_values(self, one_day_utc):
        out = add_temporal_features(one_day_utc)
        # saat 0 → sin=0, cos=1
        row0 = out[out["hour"] == 0].iloc[0]
        assert row0["hour_sin"] == pytest.approx(0.0, abs=1e-9)
        assert row0["hour_cos"] == pytest.approx(1.0, abs=1e-9)
        # saat 6 → sin=1, cos=0
        row6 = out[out["hour"] == 6].iloc[0]
        assert row6["hour_sin"] == pytest.approx(1.0, abs=1e-9)
        assert row6["hour_cos"] == pytest.approx(0.0, abs=1e-9)

    def test_calendar_component_ranges(self, one_day_utc):
        out = add_temporal_features(one_day_utc)
        assert out["hour"].between(0, 23).all()
        assert out["dayofweek"].between(0, 6).all()
        assert out["month"].between(1, 12).all()
        # 2018-07-04 → month=7, dayofweek=2 (Çarşamba)
        assert (out["month"] == 7).all()
        assert (out["dayofweek"] == 2).all()

    def test_is_weekend_flag(self):
        # 2018-01-06 Cumartesi (5), 2018-01-08 Pazartesi (0)
        df = pd.DataFrame(
            {"local_15min": pd.to_datetime(
                ["2018-01-06 12:00", "2018-01-07 12:00", "2018-01-08 12:00"], utc=True
            )}
        )
        out = add_temporal_features(df)
        assert out["is_weekend"].tolist() == [1, 1, 0]

    def test_is_holiday_present_and_binary(self, one_day_utc):
        out = add_temporal_features(one_day_utc)
        assert "is_holiday" in out.columns
        assert set(out["is_holiday"].unique()).issubset({0, 1})

    def test_does_not_mutate_input(self, one_day_utc):
        before = one_day_utc.copy()
        add_temporal_features(one_day_utc)
        pd.testing.assert_frame_equal(one_day_utc, before)


# ─────────────────────────────────────────────
# 2. Pencereleme (create_windows)
# ─────────────────────────────────────────────

class TestCreateWindows:
    def test_output_shapes(self):
        n, feat, lookback, horizon = 50, 3, 10, 4
        values = np.arange(n * feat, dtype=float).reshape(n, feat)
        X, y = create_windows(values, lookback=lookback, horizon=horizon)
        n_windows = n - lookback - horizon + 1
        assert X.shape == (n_windows, lookback, feat)
        assert y.shape == (n_windows, horizon)

    def test_target_taken_from_last_column(self):
        # Son sütun = hedef; ayırt edilebilir olması için 1000'lik banda koy
        values = np.column_stack([np.zeros(20), np.arange(1000, 1020, dtype=float)])
        X, y = create_windows(values, lookback=5, horizon=2)
        # İlk pencerenin hedefi: index 5 ve 6 → 1005, 1006
        assert y[0].tolist() == [1005.0, 1006.0]

    def test_window_aligns_with_target(self):
        values = np.arange(30, dtype=float).reshape(30, 1)
        lookback, horizon = 8, 3
        X, y = create_windows(values, lookback=lookback, horizon=horizon)
        # İlk X penceresi 0..7, ilk y 8..10
        assert X[0, :, 0].tolist() == list(range(0, 8))
        assert y[0].tolist() == [8.0, 9.0, 10.0]

    def test_output_dtype_is_float32(self):
        values = np.arange(40, dtype=float).reshape(40, 1)
        X, y = create_windows(values, lookback=5, horizon=2)
        assert X.dtype == np.float32 and y.dtype == np.float32

    def test_raises_when_too_short(self):
        values = np.zeros((10, 2))
        with pytest.raises(ValueError):
            create_windows(values, lookback=8, horizon=4)  # 10 < 12

    def test_minimum_length_produces_single_window(self):
        lookback, horizon = 6, 3
        values = np.arange(lookback + horizon, dtype=float).reshape(-1, 1)
        X, y = create_windows(values, lookback=lookback, horizon=horizon)
        assert X.shape[0] == 1 and y.shape[0] == 1
