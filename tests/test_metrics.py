"""Metrik doğruluk testleri — benchmark tablosundaki sayıların matematiksel güvencesi.

Her metrik, elle hesaplanmış küçük örneklerle doğrulanır.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.metrics import (
    diebold_mariano,
    grouped_dm,
    holm_adjust,
    horizon_report,
    interval_coverage,
    interval_width,
    mae,
    mape_filtered,
    persistence_forecast,
    pinball_loss,
    point_horizon_report,
    quantile_tail_table,
    r2_block_bootstrap,
    r2_score_manual,
    rmse,
    seasonal_naive_forecast,
    smape,
    sort_quantiles,
    wape,
)


class TestR2BlockBootstrap:
    """ADR-018: gün bloklu bootstrap R²."""

    @staticmethod
    def _data(seed=0):
        rng = np.random.default_rng(seed)
        blocks = np.repeat(np.arange(30), 20)
        y = rng.normal(size=600) + blocks * 0.1
        return y, y + rng.normal(scale=0.5, size=600), blocks

    def test_sample_equals_r2_on_resampled_rows(self):
        """İlk örneklem, aynı çekilişle yeniden kurulan satırlarda r2_score_manual'a eşittir."""
        y, p, blocks = self._data()
        boot = r2_block_bootstrap(y, p, blocks, n_boot=3, seed=7)
        counts = np.random.default_rng(7).multinomial(30, np.full(30, 1 / 30), size=3)[0]
        rows = np.concatenate([np.flatnonzero(blocks == b).repeat(1) for b in range(30) for _ in range(counts[b])])
        assert boot[0] == pytest.approx(r2_score_manual(y[rows], p[rows]))

    def test_perfect_forecast_and_seed(self):
        y, _, blocks = self._data()
        assert np.allclose(r2_block_bootstrap(y, y, blocks, n_boot=50), 1.0)
        y, p, blocks = self._data()
        a = r2_block_bootstrap(y, p, blocks, n_boot=50, seed=1)
        assert np.array_equal(a, r2_block_bootstrap(y, p, blocks, n_boot=50, seed=1))

    def test_interval_brackets_point_estimate(self):
        y, p, blocks = self._data()
        lo, hi = np.percentile(r2_block_bootstrap(y, p, blocks, n_boot=500), [2.5, 97.5])
        assert lo < r2_score_manual(y, p) < hi


class TestSortQuantiles:
    QS = (0.1, 0.5, 0.9)

    @staticmethod
    def _total_pinball(y, q_pred, qs):
        return sum(pinball_loss(y, q_pred[..., i], q) for i, q in enumerate(qs))

    def test_removes_crossing_and_keeps_sorted_input(self):
        rng = np.random.default_rng(42)
        q = rng.normal(size=(500, 4, 3))
        s = sort_quantiles(q)
        assert (np.diff(s, axis=-1) >= 0).all()
        assert np.array_equal(sort_quantiles(s), s)

    def test_never_increases_total_pinball(self):
        rng = np.random.default_rng(42)
        y = rng.normal(size=(2000, 4))
        q = y[..., None] + rng.normal(scale=1.0, size=(2000, 4, 3))  # çoğu örnekte kesişme var
        assert self._total_pinball(y, sort_quantiles(q), self.QS) <= self._total_pinball(y, q, self.QS) + 1e-12


class TestHorizonReport:
    QS = [0.1, 0.5, 0.9]

    def test_zero_denominators_give_nan(self):
        # Σ|y| = 0 → WAPE NaN; persistence kusursuz (RMSE_p = 0) → skill NaN, hata fırlatmaz
        assert np.isnan(wape(np.zeros(3), np.ones(3)))
        y = np.ones((4, 2))
        rep = point_horizon_report(y, y + 0.1, np.ones(4))
        assert rep["skill"].isna().all()

    def test_wape_and_interval_hand_computed(self):
        # Σ|e| = 1 + 0 + 2 = 3, Σ|y| = 1 + 2 + 3 = 6 → 0.5 (negatif hedefte de |y| kullanılır)
        assert wape(np.array([1.0, -2.0, 3.0]), np.array([2.0, -2.0, 5.0])) == pytest.approx(0.5)
        y, lo, hi = np.array([0.0, 5.0, 2.0]), np.array([-1.0, 0.0, 2.0]), np.array([1.0, 4.0, 3.0])
        assert interval_coverage(y, lo, hi) == pytest.approx(2 / 3)   # sınırlar dahil
        assert interval_width(lo, hi) == pytest.approx((2 + 4 + 1) / 3)

    def test_rows_pooled_and_skill(self):
        rng = np.random.default_rng(42)
        y = rng.normal(size=(300, 4))
        q = np.sort(y[..., None] + rng.normal(scale=0.5, size=(300, 4, 3)), axis=-1)
        persist = rng.normal(size=300)
        rep = horizon_report(y, q, persist, self.QS).set_index("horizon")
        assert list(rep.index) == ["1", "2", "3", "4", "pooled"]
        assert rep.loc["pooled", "n"] == 1200
        assert rep.loc["2", "rmse"] == pytest.approx(rmse(y[:, 1], q[:, 1, 1]))
        assert rep.loc["pooled", "rmse"] == pytest.approx(rmse(y.ravel(), q[..., 1].ravel()))
        p_rmse = rmse(y.ravel(), np.repeat(persist, 4))
        assert rep.loc["pooled", "skill"] == pytest.approx(1 - rep.loc["pooled", "rmse"] / p_rmse)

    def test_crossing_from_raw_metrics_from_sorted(self):
        # Örnek 0 ufuk 1 kesişiyor: ham q10 = 2 > q90 = 0. Ham aralıkta y = 1 kapsanmaz, sıralıda kapsanır.
        y = np.array([[1.0, 1.0]])
        q = np.array([[[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]])
        rep = horizon_report(y, q, np.array([0.0]), self.QS).set_index("horizon")
        assert rep.loc["1", "crossing_rate_raw"] == 1.0
        assert rep.loc["pooled", "crossing_rate_raw"] == 0.5
        assert rep.loc["1", "coverage_80"] == 1.0
        assert rep.loc["1", "width_80"] == pytest.approx(2.0)

    def test_column_order_matches_dl_metrics(self):
        """dl_metrics.csv (EVAL-001) ile horizon_benchmark.csv aynı sütunları taşır."""
        rep = horizon_report(np.ones((2, 2)), np.zeros((2, 2, 3)), np.zeros(2), self.QS)
        assert list(rep.columns) == [
            "horizon", "n", "rmse", "mae", "wape", "rmse_persistence", "skill", "pinball_q10",
            "pinball_q50", "pinball_q90", "coverage_80", "width_80", "crossing_rate_raw", "smape", "mape_eps",
        ]

    def test_point_report_equals_q50_columns(self):
        """Baseline'ların nokta metrikleri CNN-TFT'ninkilerle aynı formülle hesaplanır."""
        rng = np.random.default_rng(0)
        y = rng.normal(size=(200, 4))
        q = y[..., None] + rng.normal(size=(200, 4, 3))       # kesişmeli: q50 sıralı tahminden gelir
        persist = rng.normal(size=200)
        full = horizon_report(y, q, persist, self.QS)
        point = point_horizon_report(y, sort_quantiles(q)[..., 1], persist)
        pd.testing.assert_frame_equal(point, full[point.columns])


class TestPointMetrics:
    def test_mae_hand_computed(self):
        # |1-2| + |2-2| + |3-5| = 3 → /3 = 1.0
        assert mae(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])) == pytest.approx(1.0)

    def test_rmse_hand_computed(self):
        # (9 + 16) / 2 = 12.5 → sqrt
        assert rmse(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(math.sqrt(12.5))

    def test_rmse_perfect_prediction_is_zero(self):
        y = np.array([1.5, -2.0, 0.3])
        assert rmse(y, y) == 0.0

    def test_smape_hand_computed(self):
        # |1-3| / ((1+3)/2) = 1.0 → %100
        assert smape(np.array([1.0]), np.array([3.0])) == pytest.approx(100.0, rel=1e-6)

    def test_smape_symmetric(self):
        a, b = np.array([1.0]), np.array([3.0])
        assert smape(a, b) == pytest.approx(smape(b, a))

    def test_r2_perfect_and_mean_predictor(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert r2_score_manual(y, y) == pytest.approx(1.0)
        assert r2_score_manual(y, np.full_like(y, y.mean())) == pytest.approx(0.0)

    def test_mape_filtered_ignores_near_zero_truth(self):
        # |y|<=0.1 satırları dışarıda: yalnız y=2 satırı sayılır → |2-3|/2 = %50
        y_true = np.array([0.0, 0.05, 2.0])
        y_pred = np.array([5.0, 5.0, 3.0])
        assert mape_filtered(y_true, y_pred, eps=0.1) == pytest.approx(50.0)


class TestPinballLoss:
    def test_median_quantile_is_half_mae(self):
        y_true = np.array([2.0, -1.0, 4.0])
        y_pred = np.array([0.0, 0.0, 7.0])
        assert pinball_loss(y_true, y_pred, quantile=0.5) == pytest.approx(
            mae(y_true, y_pred) / 2
        )

    def test_high_quantile_penalizes_underprediction_more(self):
        y_true, under, over = np.array([10.0]), np.array([8.0]), np.array([12.0])
        # q=0.9: gerçeğin altında kalmak (under) daha pahalı olmalı
        assert pinball_loss(y_true, under, 0.9) > pinball_loss(y_true, over, 0.9)
        # q=0.1: tersi
        assert pinball_loss(y_true, under, 0.1) < pinball_loss(y_true, over, 0.1)


class TestDieboldMariano:
    def test_clearly_better_model_gives_negative_stat_and_small_p(self):
        rng = np.random.default_rng(42)
        y_true = np.zeros(500)
        pred_good = rng.normal(0, 0.1, 500)   # küçük hata
        pred_bad = rng.normal(0, 1.0, 500)    # büyük hata
        res = diebold_mariano(y_true, pred_good, pred_bad)
        assert res["dm_stat"] < 0            # negatif → model 1 daha iyi
        assert res["p_value"] < 0.01

    def test_sign_flips_when_models_swapped(self):
        rng = np.random.default_rng(7)
        y_true = rng.normal(0, 1, 300)
        p1 = y_true + rng.normal(0, 0.2, 300)
        p2 = y_true + rng.normal(0, 0.5, 300)
        r12 = diebold_mariano(y_true, p1, p2)
        r21 = diebold_mariano(y_true, p2, p1)
        assert r12["dm_stat"] == pytest.approx(-r21["dm_stat"])
        assert r12["p_value"] == pytest.approx(r21["p_value"])

    def test_identical_forecasts_are_not_significant(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([1.1, 2.1, 2.9, 4.2])
        res = diebold_mariano(y_true, pred, pred.copy())
        assert res["dm_stat"] == 0.0
        assert res["p_value"] == 1.0

    def test_equal_quality_noise_is_not_significant(self):
        rng = np.random.default_rng(123)
        y_true = rng.normal(0, 1, 2000)
        p1 = y_true + rng.normal(0, 0.3, 2000)
        p2 = y_true + rng.normal(0, 0.3, 2000)
        res = diebold_mariano(y_true, p1, p2)
        assert res["p_value"] > 0.05

    def test_nan_rows_are_dropped(self):
        y_true = np.array([1.0, 2.0, np.nan, 4.0])
        p1 = np.array([1.0, 2.0, 3.0, 4.0])
        p2 = np.array([0.0, 1.0, 3.0, 3.0])
        res = diebold_mariano(y_true, p1, p2)
        assert res["n"] == 3

    def test_negative_hac_variance_raises(self):
        # d_t = +1, −1, +1, … → γ0 = 1, γ1 ≈ −1 → h=2'de var_d < 0 (seri sabit değil)
        n = 100
        y_true = np.zeros(n)
        p1 = np.where(np.arange(n) % 2 == 0, np.sqrt(2.0), 0.0)
        p2 = np.ones(n)
        with pytest.raises(ValueError, match="negatif HAC"):
            diebold_mariano(y_true, p1, p2, h=2)

    def test_constant_nonzero_loss_diff_still_infinite(self):
        y_true = np.zeros(10)
        res = diebold_mariano(y_true, np.zeros(10), np.ones(10))
        assert res["dm_stat"] == -np.inf and res["p_value"] == 0.0


def _grouped_frame(n_groups: int, n_per_group: int, seed: int) -> pd.DataFrame:
    """Grup (zaman damgası) başına n_per_group hane; p1 p2'den isabetli."""
    rng = np.random.default_rng(seed)
    key = np.repeat(np.arange(n_groups), n_per_group)
    y = rng.normal(0, 1, key.size)
    return pd.DataFrame({
        "key": key,
        "y": y,
        "p1": y + rng.normal(0, 0.3, key.size),
        "p2": y + rng.normal(0, 0.5, key.size),
    })


class TestGroupedDM:
    @pytest.mark.parametrize("power,h", [(2, 1), (1, 1), (2, 3)])
    def test_one_row_per_group_equals_plain_dm(self, power, h):
        f = _grouped_frame(200, 1, seed=1)
        expected = diebold_mariano(f["y"], f["p1"], f["p2"], h=h, power=power)
        got = grouped_dm(f, "p1", "p2", by="key", h=h, power=power)
        for k in ("dm_stat", "p_value", "mean_loss_diff"):
            assert got[k] == pytest.approx(expected[k])
        assert got["n"] == expected["n"] == 200

    def test_households_averaged_per_timestamp(self):
        # 2 hane × 50 zaman damgası → n = 50; hane satırları bağımsız sayılmaz
        f = _grouped_frame(50, 2, seed=2)
        d = (f["y"] - f["p1"]) ** 2 - (f["y"] - f["p2"]) ** 2
        d_t = d.groupby(f["key"]).mean().to_numpy()
        n = d_t.size
        # h=1: DM = d̄ / sqrt(γ0 / n), HLN çarpanı sqrt((n − 1) / n)
        gamma0 = np.mean((d_t - d_t.mean()) ** 2)
        expected = d_t.mean() / np.sqrt(gamma0 / n) * np.sqrt((n - 1) / n)
        got = grouped_dm(f, "p1", "p2", by="key", h=1, power=2)
        assert got["n"] == 50
        assert got["dm_stat"] == pytest.approx(expected)
        assert got["mean_loss_diff"] == pytest.approx(d.mean())

    def test_missing_prediction_drops_row_for_both_models(self):
        # p1'de bir hane eksik → o satır p2'nin ortalamasından da düşmeli
        f = _grouped_frame(50, 2, seed=3)
        f.loc[0, "p1"] = np.nan
        got = grouped_dm(f, "p1", "p2", by="key", h=1, power=2)
        expected = grouped_dm(f.drop(index=0), "p1", "p2", by="key", h=1, power=2)
        assert got["n"] == 50
        assert got["mean_loss_diff"] == pytest.approx(expected["mean_loss_diff"])
        assert got["dm_stat"] == pytest.approx(expected["dm_stat"])

    def test_row_order_does_not_matter(self):
        f = _grouped_frame(80, 3, seed=3)
        shuffled = f.sample(frac=1.0, random_state=0)
        a = grouped_dm(f, "p1", "p2", by="key", h=2)
        b = grouped_dm(shuffled, "p1", "p2", by="key", h=2)
        assert a["dm_stat"] == pytest.approx(b["dm_stat"])
        assert a["p_value"] == pytest.approx(b["p_value"])


class TestHolmAdjust:
    def test_known_example(self):
        # sıralı: 0.005×4 = 0.02, 0.01×3 = 0.03, 0.03×2 = 0.06, 0.04×1 = 0.04 → azalmaz: 0.06
        adjusted = holm_adjust([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])

    def test_capped_at_one(self):
        np.testing.assert_allclose(holm_adjust([0.5, 0.6]), [1.0, 1.0])

    def test_single_test_unchanged(self):
        np.testing.assert_allclose(holm_adjust([0.03]), [0.03])

    @pytest.mark.parametrize("bad", [np.nan, -0.1, 1.5])
    def test_invalid_p_raises(self, bad):
        with pytest.raises(ValueError, match="geçersiz p"):
            holm_adjust([0.001, bad, 0.2])


class TestNaiveBaselines:
    def test_persistence_is_one_step_shift(self):
        s = pd.Series([10.0, 20.0, 30.0])
        pred = persistence_forecast(s)
        assert math.isnan(pred.iloc[0])
        assert pred.iloc[1] == 10.0 and pred.iloc[2] == 20.0

    def test_seasonal_naive_shifts_by_period(self):
        s = pd.Series(np.arange(10, dtype=float))
        pred = seasonal_naive_forecast(s, season_period=3)
        assert pred.iloc[:3].isna().all()
        assert pred.iloc[3] == 0.0 and pred.iloc[9] == 6.0

    def test_seasonal_naive_default_period_is_one_week(self):
        """15dk frekansta varsayılan periyot 672 = 7 gün × 96 adım (ADR/plan sözleşmesi)."""
        s = pd.Series(np.arange(700, dtype=float))
        pred = seasonal_naive_forecast(s)
        assert pred.iloc[:672].isna().all()
        assert pred.iloc[672] == 0.0


class TestQuantileTailTable:
    """R7 (Tur 4): alt/üst kuyruk ihlalleri ufuk başına ve havuzlanmış."""

    @staticmethod
    def _frame() -> pd.DataFrame:
        # h=1: alt ihlal, sınıra eşit (içeride), içeride; h=2: üst ihlal, üst sınıra eşit (içeride)
        return pd.DataFrame({
            "h": [1, 1, 1, 2, 2],
            "y": [-1.0, 0.0, 0.5, 2.0, 1.0],
            "cnn_q10": [0.0, 0.0, 0.0, 0.0, 0.0],
            "cnn_q90": [1.0, 1.0, 1.0, 1.0, 1.0],
        })

    def test_counts_per_horizon_and_pooled(self):
        out = quantile_tail_table(self._frame()).set_index("horizon")
        assert out.index.tolist() == ["1", "2", "pooled"]
        assert out["n"].tolist() == [3, 2, 5]
        assert out["n_below_q10"].tolist() == [1, 0, 1]
        assert out["n_above_q90"].tolist() == [0, 1, 1]
        assert out.loc["1", "below_q10_rate"] == pytest.approx(1 / 3)
        assert out.loc["pooled", "above_q90_rate"] == pytest.approx(1 / 5)

    def test_boundary_values_match_interval_coverage(self):
        df = self._frame()
        pooled = quantile_tail_table(df).set_index("horizon").loc["pooled"]
        cov = interval_coverage(df["y"].to_numpy(), df["cnn_q10"].to_numpy(), df["cnn_q90"].to_numpy())
        assert pooled["below_q10_rate"] + pooled["above_q90_rate"] == pytest.approx(1 - cov)

    def test_crossed_interval_raises(self):
        df = self._frame()
        df.loc[0, "cnn_q10"] = 2.0
        with pytest.raises(ValueError, match="cnn_q10 > cnn_q90"):
            quantile_tail_table(df)

    def test_non_finite_raises(self):
        df = self._frame()
        df.loc[0, "y"] = np.nan
        with pytest.raises(ValueError, match="sonlu olmayan"):
            quantile_tail_table(df)
