"""Veri sızıntısı guard testleri — tezin ana metodolojik iddialarını korur.

Korunan sözleşmeler:
    1. ADR-009 kronolojik split sınırları (train ≤ 2018-08-31, val ≤ 2018-10-15 UTC)
    2. B_tight birincil feature setinde ham şebeke/solar ölçümü bulunmaz
    3. Scaler yalnızca train verisine fit edilir
    4. Lag özellikleri hane bazlı üretilir (haneler arası taşma yok)
    5. ADR-011: hedef = grid; hedefle aynı aralığın kolonları B_tight'a giremez
    6. ADR-011: türetilmiş özellikler o anki ve sonraki ölçümlere bağlı değildir
    7. ADR-011: hane statikleri yalnız train döneminden hesaplanır
    8. ADR-011: hava gecikmeleri gerçekten 16 / 96 zaman adımıdır
    9. create_windows her pencereyi tek haneden üretir (hane geçişinde pencere yok)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.data import (
    DROP_ALWAYS,
    FEATURE_SETS,
    FORBIDDEN_FEATURES,
    TARGET,
    chronological_split,
)
from pecan_forecasting.features import (
    WEATHER_LAG_COLUMNS,
    add_group_lags,
    add_household_statics,
    add_lag_features,
    add_leakage_safe_features,
    add_prev_day_kwh,
    add_weather_lag_features,
    build_weather_lag_table,
    compute_net_load,
    create_windows,
    fit_and_save_scaler,
    merge_weather_hourly_ts_utc,
)

TRAIN_END = pd.Timestamp("2018-08-31 23:59:59", tz="UTC")
VAL_END = pd.Timestamp("2018-10-15 23:59:59", tz="UTC")

# A_wide'ın kasıtlı sızıntı referansı; `grid` yok çünkü hedefin kendisi (ADR-011)
LEAKAGE_COLUMNS = ["grid_1m_mean", "solar"]

# add_leakage_safe_features'ın ürettiği, ölçümden türeyen B_tight özellikleri
MEASUREMENT_DERIVED = [
    "solar_owner", "solar_capacity_proxy",
    "has_air1", "has_furnace1", "has_dishwasher1", "has_refrigerator1",
    "air1_prev_day_kwh", "furnace1_prev_day_kwh", "refrigerator1_prev_day_kwh",
    "solar_normalized_lag_1", "solar_normalized_lag_96",
    "grid_1m_std_lag_1", "grid_1m_range_lag_1",
]
MEASURED = ["grid", "solar", "air1", "furnace1", "dishwasher1", "refrigerator1",
            "grid_1m_std", "grid_1m_range"]


# ─────────────────────────────────────────────
# 1. ADR-009: kronolojik split
# ─────────────────────────────────────────────

class TestChronologicalSplit:
    def test_boundaries_respect_adr009(self, panel_df):
        train, val, test = chronological_split(panel_df)
        assert train["ts_utc"].max() <= TRAIN_END
        assert val["ts_utc"].min() > TRAIN_END
        assert val["ts_utc"].max() <= VAL_END
        assert test["ts_utc"].min() > VAL_END

    def test_no_row_lost_or_duplicated(self, panel_df):
        train, val, test = chronological_split(panel_df)
        assert len(train) + len(val) + len(test) == len(panel_df)

    def test_splits_are_disjoint_in_time(self, panel_df):
        train, val, test = chronological_split(panel_df)
        assert train["ts_utc"].max() < val["ts_utc"].min()
        assert val["ts_utc"].max() < test["ts_utc"].min()

    def test_all_households_cut_at_same_date(self, panel_df):
        """Panel kesimi global zaman çizelgesine göre: her hane aynı tarihte kesilir."""
        train, _, _ = chronological_split(panel_df)
        per_household_max = train.groupby("dataid")["ts_utc"].max()
        assert per_household_max.nunique() == 1

    def test_ratio_based_split_removed(self):
        """Tek yetkili split `data.chronological_split`; oran bazlı eski yol geri gelmemeli."""
        import pecan_forecasting.features as features
        assert not hasattr(features, "chronological_split")


# ─────────────────────────────────────────────
# 2. Feature seti sözleşmeleri
# ─────────────────────────────────────────────

class TestFeatureSets:
    def test_b_tight_excludes_leakage_columns(self):
        for col in LEAKAGE_COLUMNS:
            assert col not in FEATURE_SETS["B_tight"], (
                f"Sızıntı riski: '{col}' birincil B_tight setinde bulunamaz"
            )

    def test_a_wide_is_b_tight_plus_leakage_reference(self):
        """A_wide, B_tight + sızıntı referans kolonları olmalı (kasıtlı üst sınır)."""
        extra = set(FEATURE_SETS["A_wide"]) - set(FEATURE_SETS["B_tight"])
        assert extra == set(LEAKAGE_COLUMNS)

    def test_target_never_a_feature(self):
        for name, cols in FEATURE_SETS.items():
            assert TARGET not in cols, f"Hedef '{TARGET}' feature olarak kullanılamaz ({name})"

    def test_raw_time_and_appliance_columns_always_dropped(self):
        for col in ("ts_utc", "local_15min", "hour", "month"):
            assert col in DROP_ALWAYS


# ─────────────────────────────────────────────
# 3. Scaler yalnız train'e fit
# ─────────────────────────────────────────────

class TestScalerTrainOnly:
    def test_scaler_statistics_come_from_train_only(self, tmp_path, monkeypatch):
        import pecan_forecasting.features as feats

        monkeypatch.setattr(feats, "CHECKPOINTS", tmp_path)

        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 3))
        X_test = rng.normal(loc=10.0, scale=1.0, size=(50, 3))  # kasıtlı farklı dağılım

        scaler = fit_and_save_scaler(X_train, save_name="pytest_scaler.pkl")

        np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0), atol=1e-9)
        # Test dağılımı (ort≈10) fit'e sızmış olsaydı mean_ 0'dan uzaklaşırdı
        assert np.all(np.abs(scaler.mean_) < 1.0)
        combined_mean = np.vstack([X_train, X_test]).mean(axis=0)
        assert not np.allclose(scaler.mean_, combined_mean, atol=0.5)

    def test_invalid_scaler_type_rejected(self, tmp_path, monkeypatch):
        import pecan_forecasting.features as feats

        monkeypatch.setattr(feats, "CHECKPOINTS", tmp_path)
        with pytest.raises(ValueError):
            fit_and_save_scaler(np.zeros((10, 2)), scaler_type="robust")


# ─────────────────────────────────────────────
# 4. Lag özellikleri hane bazlı
# ─────────────────────────────────────────────

class TestLagFeaturesGrouped:
    def test_lag_does_not_bleed_across_households(self, two_household_series):
        out = add_lag_features(
            two_household_series, lags=[1], rolling_windows=[2], group_col="dataid"
        )
        # Her hanenin ilk satırında lag NaN olmalı (önceki haneden değer taşmamalı)
        first_rows = out.groupby("dataid", observed=True).head(1)
        assert first_rows["lag_1"].isna().all()

        # Hane 2'nin lag değerleri kendi bandında (2000'ler) kalmalı
        h2 = out[out["dataid"] == 2].dropna(subset=["lag_1"])
        assert (h2["lag_1"] >= 2000).all()

    def test_lag_values_match_own_history(self, two_household_series):
        out = add_lag_features(
            two_household_series, lags=[1], rolling_windows=[2], group_col="dataid"
        )
        h1 = out[out["dataid"] == 1].reset_index(drop=True)
        expected = h1["net_load"].shift(1)
        pd.testing.assert_series_equal(h1["lag_1"], expected, check_names=False)


# ─────────────────────────────────────────────
# 5. ADR-011: hedef ve yasaklı kolonlar
# ─────────────────────────────────────────────

class TestTargetAndForbiddenColumns:
    def test_net_load_is_grid_not_grid_minus_solar(self, leak_panel):
        out = compute_net_load(leak_panel)
        pd.testing.assert_series_equal(out["net_load"], leak_panel["grid"], check_names=False)

    def test_b_tight_has_no_forbidden_column(self):
        overlap = set(FEATURE_SETS["B_tight"]) & set(FORBIDDEN_FEATURES)
        assert not overlap, f"Hedefle aynı aralığın kolonları B_tight'ta: {sorted(overlap)}"

    def test_grid_is_never_a_feature(self):
        """`grid` hedefin kendisidir; referans setinde bile bulunamaz."""
        for name, cols in FEATURE_SETS.items():
            assert "grid" not in cols, f"'grid' feature olamaz ({name})"

    def test_pipeline_produces_every_derived_b_tight_feature(self, leak_panel, hourly_weather):
        out = add_leakage_safe_features(leak_panel, hourly_weather)
        for col in MEASUREMENT_DERIVED + WEATHER_LAG_COLUMNS:
            assert col in FEATURE_SETS["B_tight"]
            assert col in out.columns
        assert "solar_normalized" not in out.columns


# ─────────────────────────────────────────────
# 6. ADR-011: özellikler o anki / sonraki ölçüme bağlı değil
# ─────────────────────────────────────────────

class TestNoSameIntervalDependence:
    def test_features_ignore_measurements_from_t0_onward(self, leak_panel, hourly_weather):
        """t0 ve sonrasındaki tüm ölçümler değişse bile ts <= t0 satırlarının özellikleri aynı kalır."""
        t0 = pd.Timestamp("2018-09-02 17:15", tz="UTC")  # train sonrası, gün ortası
        perturbed = leak_panel.copy()
        later = perturbed["ts_utc"] >= t0
        rng = np.random.default_rng(7)
        for col in MEASURED:
            perturbed.loc[later, col] = rng.normal(50.0, 10.0, size=later.sum())

        base = add_leakage_safe_features(leak_panel, hourly_weather)
        pert = add_leakage_safe_features(perturbed, hourly_weather)

        upto = base["ts_utc"] <= t0
        pd.testing.assert_frame_equal(
            base.loc[upto, MEASUREMENT_DERIVED], pert.loc[upto, MEASUREMENT_DERIVED]
        )
        # Kontrol: t0'dan sonraki satırlar gerçekten etkileniyor (test boş geçmiyor)
        assert not base.loc[~upto, "grid_1m_std_lag_1"].equals(pert.loc[~upto, "grid_1m_std_lag_1"])

    def test_lag_equals_own_previous_step_not_current(self, leak_panel):
        out = add_group_lags(leak_panel, ["grid_1m_std"], [1])
        for _, g in out.sort_values("ts_utc").groupby("dataid"):
            assert np.isnan(g["grid_1m_std_lag_1"].iloc[0])
            np.testing.assert_allclose(
                g["grid_1m_std_lag_1"].to_numpy()[1:], g["grid_1m_std"].to_numpy()[:-1], rtol=1e-6
            )
            assert not np.allclose(
                g["grid_1m_std_lag_1"].to_numpy()[1:], g["grid_1m_std"].to_numpy()[1:]
            )

    def test_lag_keeps_row_order_and_index(self, leak_panel):
        shuffled = leak_panel.sample(frac=1.0, random_state=0)
        out = add_group_lags(shuffled, ["grid_1m_std"], [1])
        assert out.index.equals(shuffled.index)

    def test_irregular_panel_is_rejected(self, leak_panel):
        with pytest.raises(ValueError):
            add_group_lags(leak_panel.drop(index=leak_panel.index[5]), ["grid_1m_std"], [1])

    def test_prev_day_kwh_is_previous_utc_day_total(self, leak_panel):
        out = add_prev_day_kwh(leak_panel)
        day = out["ts_utc"].dt.floor("D")
        daily = out.groupby(["dataid", day])["air1"].sum() * 0.25

        first_day = day == day.min()
        assert out.loc[first_day, "air1_prev_day_kwh"].isna().all()

        row = out[(out["dataid"] == 100) & (out["ts_utc"] == pd.Timestamp("2018-09-01 13:30", tz="UTC"))]
        prev_total = daily[(100, pd.Timestamp("2018-08-31", tz="UTC"))]
        same_total = daily[(100, pd.Timestamp("2018-09-01", tz="UTC"))]
        assert row["air1_prev_day_kwh"].item() == pytest.approx(prev_total, rel=1e-5)
        assert row["air1_prev_day_kwh"].item() != pytest.approx(same_total, rel=1e-5)


# ─────────────────────────────────────────────
# 7. ADR-011: statikler yalnız train'den
# ─────────────────────────────────────────────

class TestHouseholdStaticsTrainOnly:
    def test_statics_unchanged_by_post_train_data(self, leak_panel):
        perturbed = leak_panel.copy()
        after_train = perturbed["ts_utc"] > TRAIN_END
        perturbed.loc[after_train, "solar"] = 99.0          # p99'u ve ortalamayı şişirir
        perturbed.loc[after_train, "dishwasher1"] = 1.0     # cihaz train'den sonra ortaya çıkıyor

        static_cols = ["solar_owner", "solar_capacity_proxy", "has_dishwasher1", "has_air1"]
        base = add_household_statics(leak_panel)
        pert = add_household_statics(perturbed)
        pd.testing.assert_frame_equal(base[static_cols], pert[static_cols])

    def test_static_values_match_train_period(self, leak_panel):
        out = add_household_statics(leak_panel)
        per_household = out.groupby("dataid")[["solar_owner", "solar_capacity_proxy", "has_dishwasher1"]]
        assert (per_household.nunique() == 1).all().all()

        train = leak_panel[leak_panel["ts_utc"] <= TRAIN_END]
        statics = per_household.first()
        assert statics["solar_owner"].to_dict() == {100: 1, 200: 1, 300: 0}
        assert statics.loc[300, "solar_capacity_proxy"] == 0.0
        expected_p99 = train[train["dataid"] == 100]["solar"].quantile(0.99)
        assert statics.loc[100, "solar_capacity_proxy"] == pytest.approx(expected_p99, rel=1e-5)
        # dishwasher1 fixture'da train döneminde hiç ölçülmüyor
        assert (statics["has_dishwasher1"] == 0).all()


# ─────────────────────────────────────────────
# 8. ADR-011: hava gecikmeleri gerçekten 16 / 96 adım
# ─────────────────────────────────────────────

class TestWeatherLags:
    @pytest.fixture
    def weather_panel(self, leak_panel, hourly_weather):
        merged = merge_weather_hourly_ts_utc(leak_panel, hourly_weather)
        return add_weather_lag_features(merged, hourly_weather)

    @pytest.mark.parametrize("col, steps", [("temp_lag_4h", 16), ("temp_lag_24h", 96)])
    def test_temp_lag_is_exact_number_of_steps(self, weather_panel, col, steps):
        for _, g in weather_panel.sort_values("ts_utc").groupby("dataid"):
            lagged = g[col].to_numpy()
            current = g["temperature_2m"].to_numpy()
            assert np.isnan(lagged[:steps]).all()
            np.testing.assert_allclose(lagged[steps:], current[:-steps], rtol=1e-6)
            # Eski hata: gecikme çoğu satırda o anki sıcaklığa eşitti
            assert np.mean(np.isclose(lagged[steps:], current[steps:])) < 0.05

    def test_same_timestamp_same_weather_for_all_households(self, weather_panel):
        per_ts = weather_panel.groupby("ts_utc")[WEATHER_LAG_COLUMNS].nunique(dropna=False)
        assert (per_ts == 1).all().all()

    def test_cdd_roll_is_previous_24_hours(self, hourly_weather):
        table = build_weather_lag_table(hourly_weather, base_temp=18.3)
        temp = hourly_weather.set_index("timestamp")["temperature_2m"]
        cdd = (temp - 18.3).clip(lower=0)
        t = pd.Timestamp("2018-09-01 15:00", tz="UTC")
        expected = cdd[(cdd.index >= t - pd.Timedelta(hours=24)) & (cdd.index < t)].sum()
        assert table.loc[t, "CDD_roll_24h"] == pytest.approx(expected, rel=1e-5)


# ─────────────────────────────────────────────
# 9. Pencereleme hane sınırını aşmaz
# ─────────────────────────────────────────────

class TestWindowsRespectHouseholds:
    LOOKBACK, HORIZON, N_PER_HOUSE = 5, 2, 20

    @pytest.fixture
    def two_household_values(self):
        # Sütun 0 = hane kimliği, son sütun (hedef) = 1000·hane + t → kaynak hane okunabilir
        ids = np.repeat([1, 2], self.N_PER_HOUSE)
        t = np.tile(np.arange(self.N_PER_HOUSE), 2)
        return np.column_stack([ids, 1000 * ids + t]).astype(float), ids

    def test_each_window_comes_from_one_household(self, two_household_values):
        values, ids = two_household_values
        X, y = create_windows(values, self.LOOKBACK, self.HORIZON, groups=ids)
        x_house = X[:, :, 0]
        y_house = y // 1000
        assert (x_house == x_house[:, :1]).all(), "girdi penceresi iki haneyi karıştırıyor"
        assert (y_house == x_house[:, :1]).all(), "hedef, girdiden farklı haneden geliyor"

    def test_no_window_spans_household_switch(self, two_household_values):
        values, ids = two_household_values
        X, y = create_windows(values, self.LOOKBACK, self.HORIZON, groups=ids)
        per_house = self.N_PER_HOUSE - self.LOOKBACK - self.HORIZON + 1
        assert X.shape[0] == y.shape[0] == 2 * per_house
