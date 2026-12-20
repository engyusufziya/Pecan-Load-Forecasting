"""Çok ufuklu baseline'lar: hizalama ve sızıntı guard'ları (ADR-013 §1–3).

Sentetik panelde hedef = dataid·1000 + adım indeksi; böylece aranan değerin hangi hane ve
hangi adımdan geldiği değerden okunur.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.data import TRAIN_END
from pecan_forecasting.metrics import regression_report
from pecan_forecasting.multihorizon import (
    SEASONAL_LAG,
    anchor_arrays,
    common_mask,
    direct_targets,
    naive_forecasts,
    prepare_rows,
    row_positions,
    target_lookup,
)
from pecan_forecasting.sequences import STEP

FEATS = ["f1", "season", "lag_672", "roll_mean_672"]
SEASONS = ["fall", "spring", "summer", "winter"]


def _load(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeBooster:
    """`lgb.Booster` yerine: `check_h1`'in kullandığı iki şey, `best_iteration` ve `predict`.

    Gerçek LightGBM burada hesap yapmaz. macOS'ta torch, LightGBM ve sklearn ayrı libomp kopyaları
    yükler; suite'te torch testleri de koştuğu için LightGBM hesabı segfault verir. Gerçek `.pkl`
    dosyaları val provasıyla sınanır.
    """

    def __init__(self, weights, best_iteration: int):
        self.weights = np.asarray(weights, dtype=float)
        self.best_iteration = best_iteration

    def predict(self, X, num_iteration: int):
        return (X @ self.weights) * num_iteration / 10      # iterasyon sayısı tahmini değiştirir


@pytest.fixture
def panel() -> pd.DataFrame:
    """2 hane, train sınırını kapsayan 15 dk panel; ilk 3 satırda lag_672 boş."""
    ts = pd.date_range("2018-08-29", "2018-09-02 23:45", freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    frames = []
    for dataid in (100, 200):
        n = len(ts)
        f1 = rng.normal(size=n).astype("float32")
        f1[5] = np.nan                                   # doldurucu devreye girsin
        lag = rng.normal(size=n)
        lag[:3] = np.nan
        frames.append(pd.DataFrame({
            "dataid": dataid,
            "ts_utc": ts,
            "net_load": (dataid * 1000 + np.arange(n)).astype("float32"),
            "f1": f1,
            "season": pd.Categorical(np.where(ts.month == 8, "summer", "fall"), categories=SEASONS),
            "lag_672": lag,
            "roll_mean_672": rng.normal(size=n),
        }))
    return pd.concat(frames, ignore_index=True).sort_values("ts_utc", kind="stable").reset_index(drop=True)


class TestPrepareRows:
    def test_matches_base018_preparation(self, panel):
        """Aynı satırlar, aynı sıra, aynı öznitelikler: h=1 direct = BASE-018 kurulumu."""
        rb = _load("reproduce_baseline")
        tr, va = panel[panel.ts_utc <= TRAIN_END], panel[panel.ts_utc > TRAIN_END]
        X_ref, _, names_ref, imp_ref = rb.prepare_features(tr, FEATS)
        X, keys, names, imp = prepare_rows(tr, FEATS)
        np.testing.assert_array_equal(X, X_ref)
        assert names == names_ref
        np.testing.assert_array_equal(prepare_rows(va, FEATS, imp)[0], rb.prepare_features(va, FEATS, imp_ref)[0])
        assert len(keys) == len(X)

    def test_season_columns_fixed_across_splits(self, panel):
        """Val'de yalnız 'fall' var; one-hot sütunları yine train ile aynı olmalı."""
        tr, va = panel[panel.ts_utc <= TRAIN_END], panel[panel.ts_utc > TRAIN_END]
        _, _, names_tr, imp = prepare_rows(tr, FEATS)
        _, _, names_va, _ = prepare_rows(va, FEATS, imp)
        assert names_tr == names_va
        assert {f"season_{s}" for s in SEASONS} <= set(names_tr)


class TestDirectTargets:
    def test_target_is_h_minus_1_steps_after_row(self, panel):
        _, keys, _, _ = prepare_rows(panel, FEATS)
        own = target_lookup(panel).reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
        for h in (1, 2, 4):
            y, ok = direct_targets(keys, target_lookup(panel), h, "2018-12-31")
            np.testing.assert_array_equal(y[ok] - own[ok], h - 1)
            assert (y[ok] // 1000 == keys["dataid"].to_numpy()[ok]).all()   # aynı hane

    def test_h1_keeps_every_row(self, panel):
        _, keys, _, _ = prepare_rows(panel, FEATS)
        _, ok = direct_targets(keys, target_lookup(panel), 1, "2018-12-31")
        assert ok.all()

    def test_gap_gives_nan_not_next_row(self, panel):
        """flag2 boşluğu: hedef satırı yoksa bir sonraki satır kullanılmaz."""
        gap_ts = pd.Timestamp("2018-08-30 12:00", tz="UTC")
        p = panel[~((panel.dataid == 100) & (panel.ts_utc == gap_ts))]
        _, keys, _, _ = prepare_rows(p, FEATS)
        y, ok = direct_targets(keys, target_lookup(p), 2, "2018-12-31")
        before = ((keys.dataid == 100) & (keys.ts_utc == gap_ts - STEP)).to_numpy()
        assert before.sum() == 1 and not ok[before].any() and np.isnan(y[before]).all()

    def test_no_target_from_other_household(self, panel):
        _, keys, _, _ = prepare_rows(panel, FEATS)
        y, ok = direct_targets(keys, target_lookup(panel), 4, "2018-12-31")
        last = (keys.ts_utc > keys.ts_utc.max() - 3 * STEP).to_numpy()
        assert not ok[last].any()

    def test_train_targets_never_cross_train_end(self, panel):
        tr = panel[panel.ts_utc <= TRAIN_END]
        _, keys, _, _ = prepare_rows(tr, FEATS)
        lookup = target_lookup(panel)                   # tam tablo: val hedefleri erişilebilir
        for h in (2, 4):
            _, ok = direct_targets(keys, lookup, h, TRAIN_END)
            target_ts = keys.ts_utc + (h - 1) * STEP
            assert (target_ts[ok] <= pd.Timestamp(TRAIN_END, tz="UTC")).all()
            assert (~ok).sum() == 2 * (h - 1)          # 2 hane × sınırdaki h − 1 satır


class TestNaiveForecasts:
    def _anchors(self, t0s, dataid=100):
        return pd.DataFrame({"dataid": dataid, "t0_utc": pd.DatetimeIndex(t0s)})

    def test_persistence_and_sn_sources(self, panel):
        lookup = target_lookup(panel)
        t0 = pd.Timestamp("2018-09-01 06:00", tz="UTC")
        y, persist, sn = naive_forecasts(self._anchors([t0]), lookup, 4)
        base = lookup[(100, t0)]
        np.testing.assert_array_equal(y[0], base + np.arange(1, 5))
        assert persist[0] == base
        np.testing.assert_array_equal(sn[0], base + np.arange(1, 5) - SEASONAL_LAG)
        assert (sn[0] <= base).all()                    # kaynak t0'dan sonra olamaz

    def test_sn_gap_gives_nan(self, panel):
        t0 = pd.Timestamp("2018-09-01 06:00", tz="UTC")
        src = t0 + (1 - SEASONAL_LAG) * STEP
        p = panel[~((panel.dataid == 100) & (panel.ts_utc == src))]
        _, _, sn = naive_forecasts(self._anchors([t0]), target_lookup(p), 4)
        assert np.isnan(sn[0, 0]) and np.isfinite(sn[0, 1:]).all()


class TestAnchorsAndCommonSet:
    def test_anchor_arrays_reshape(self):
        t0 = pd.date_range("2018-09-01", periods=3, freq="15min", tz="UTC")
        long = pd.DataFrame({
            "dataid": np.repeat([100, 100, 200], 2), "t0_utc": np.repeat(t0, 2), "h": np.tile([1, 2], 3),
            "y": np.arange(6.0), "y_persist": np.repeat([10.0, 11.0, 12.0], 2),
            "q10_raw": np.arange(6.0) - 1, "q50_raw": np.arange(6.0), "q90_raw": np.arange(6.0) + 1,
        }).sample(frac=1, random_state=0)
        anchors, y, persist, q = anchor_arrays(long, 2)
        assert y.shape == (3, 2) and q.shape == (3, 2, 3)
        np.testing.assert_array_equal(y, [[0, 1], [2, 3], [4, 5]])
        np.testing.assert_array_equal(persist, [10, 11, 12])
        np.testing.assert_array_equal(q[1, 0], [1, 2, 3])
        assert list(anchors["dataid"]) == [100, 100, 200]

    def test_anchor_arrays_rejects_missing_horizon(self):
        long = pd.DataFrame({"dataid": [1, 1, 1], "t0_utc": pd.Timestamp("2018-09-01", tz="UTC"),
                             "h": [1, 2, 1], "y": 0.0, "y_persist": 0.0, "q50_raw": 0.0})
        with pytest.raises(ValueError):
            anchor_arrays(long, 2)

    @pytest.mark.parametrize("dataid,t0_offset", [([100, 200], [0, 0]), ([100, 100], [0, 1])])
    def test_anchor_arrays_rejects_blocks_mixing_anchors(self, dataid, t0_offset):
        # A çapasının yalnız h=1'i, B çapasının yalnız h=2'si var → h deseni 1,2 tutar ama çapa farklı
        t0 = pd.Timestamp("2018-09-01", tz="UTC") + pd.to_timedelta(np.array(t0_offset) * 15, unit="min")
        long = pd.DataFrame({"dataid": dataid, "t0_utc": t0, "h": [1, 2],
                             "y": 0.0, "y_persist": 0.0, "q50_raw": 0.0})
        with pytest.raises(ValueError, match="çapa bloğunda"):
            anchor_arrays(long, 2)

    def test_common_mask_drops_anchor_if_any_model_horizon_missing(self):
        a = np.ones((4, 2))
        b = np.ones((4, 2))
        q = np.ones((4, 2, 3))
        a[1, 1] = np.nan
        q[2, 0, 2] = np.nan
        persist = np.array([1.0, 1.0, 1.0, np.nan])
        np.testing.assert_array_equal(common_mask(a, b, q, persist), [True, False, False, False])

    def test_row_positions_missing_is_minus_one(self, panel):
        _, keys, _, _ = prepare_rows(panel, FEATS)
        ts = pd.DatetimeIndex([keys.ts_utc.iloc[10], pd.Timestamp("2030-01-01", tz="UTC")])
        pos = row_positions(keys, [keys.dataid.iloc[10], 100], ts)
        assert pos[0] == 10 and pos[1] == -1


class TestScriptGuards:
    ev = _load("evaluate_baselines")

    def test_val_always_allowed(self, tmp_path):
        self.ev.check_test_allowed("val", False, tmp_path / "x.csv")

    def test_test_requires_confirm(self, tmp_path):
        with pytest.raises(RuntimeError, match="confirm-test"):
            self.ev.check_test_allowed("test", False, tmp_path / "x.csv")

    def test_test_only_once(self, tmp_path):
        out = tmp_path / "hb.csv"
        pd.DataFrame({"model": ["LightGBM_direct"], "split": ["val"]}).to_csv(out, index=False)
        self.ev.check_test_allowed("test", True, out)
        pd.DataFrame({"model": ["LightGBM_direct"], "split": ["test"]}).to_csv(out, index=False)
        with pytest.raises(RuntimeError, match="ikinci kez"):
            self.ev.check_test_allowed("test", True, out)

    def test_upsert_replaces_same_key(self, tmp_path):
        out = tmp_path / "hb.csv"
        row = {"model": "Persistence", "run_id": "EVAL-X", "split": "val", "anchor_set": "common",
               "horizon": "1", "rmse": 1.0}
        self.ev.upsert(out, pd.DataFrame([row]))
        self.ev.upsert(out, pd.DataFrame([{**row, "rmse": 2.0}]))
        saved = pd.read_csv(out)
        assert len(saved) == 1 and saved["rmse"].iloc[0] == 2.0

    @pytest.fixture
    def base018(self, tmp_path, monkeypatch):
        """Sentetik BASE-018: `lgb_B.pkl` + `model_benchmark.csv` satırı.

        CSV satırı gerçekteki gibi `regression_report` ile yazılır: n NaN hedefi saymaz, RMSE 6
        haneye yuvarlı. Döner: aynı dosyadan yüklenen kopya (= `lgb_direct_h1.pkl`), X, y.
        """
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 3))
        y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.1, size=400)
        model = FakeBooster([0.7, -1.3, 0.3], best_iteration=15)
        joblib.dump(model, tmp_path / "lgb_B.pkl")
        y[5] = np.nan
        rpt = regression_report(y, model.predict(X, num_iteration=15))
        csv = tmp_path / "model_benchmark.csv"
        pd.DataFrame([{"model": "LightGBM_B", "n_test": rpt["n_test"], "rmse": rpt["rmse"]}]).to_csv(csv, index=False)
        monkeypatch.setattr(self.ev, "CHECKPOINTS", tmp_path)
        monkeypatch.setattr(self.ev, "BENCHMARK_CSV", csv)
        return joblib.load(tmp_path / "lgb_B.pkl"), X, y

    def test_h1_test_mode_accepts_base018_copy(self, base018):
        """Aynı model, aynı satırlar: n, RMSE ve tahmin BASE-018 ile aynı (yuvarlama tolerans içinde)."""
        model, X, y = base018
        r = self.ev.check_h1(model, X, y)
        assert r["n"] == r["n_base018"] == len(y) - 1
        assert r["max_abs_pred_diff"] == 0.0

    def test_h1_test_mode_rejects_missing_row(self, base018):
        """Test satır kümesi BASE-018'inkinden farklı (bir satır eksik): n tutmaz."""
        model, X, y = base018
        with pytest.raises(RuntimeError, match="BASE-018"):
            self.ev.check_h1(model, X[:-1], y[:-1])

    def test_h1_test_mode_rejects_feature_drift(self, base018):
        """Öznitelik hattı farklı (ör. başka doldurucu): tahmin kontrolü geçer, RMSE yakalar."""
        model, X, y = base018
        X_drift = X + np.array([0.5, 0.0, 0.0])
        self.ev.check_h1(model, X_drift)                # yalnız tahmin: iki model aynı X'te aynı
        with pytest.raises(RuntimeError, match="BASE-018"):
            self.ev.check_h1(model, X_drift, y)

    def test_h1_rejects_other_model(self, base018):
        """Farklı best_iter (ör. başka koşunun dosyası): tahminler ayrışır."""
        model, X, y = base018
        model.best_iteration = 10
        with pytest.raises(RuntimeError, match="BASE-018"):
            self.ev.check_h1(model, X, y)
