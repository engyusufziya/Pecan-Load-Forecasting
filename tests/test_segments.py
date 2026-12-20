"""segments: ADR-013 §6 kırılımları (yerel saat, ay, solar; hane başına RMSE)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pecan_forecasting.segments import add_segments, household_table, segment_table


def _frame() -> pd.DataFrame:
    # 2018-11-01 05:00 UTC = 00:00 CDT; 2018-12-01 00:00 UTC = 18:00 CST (30 Kas)
    ts = pd.to_datetime(["2018-11-01 05:00", "2018-11-01 04:45", "2018-12-01 00:00", "2018-10-16 18:00"], utc=True)
    return pd.DataFrame({
        "dataid": [1, 1, 2, 2], "h": [1, 2, 1, 2], "target_utc": ts,
        "y": [1.0, 2.0, 3.0, 4.0], "m": [2.0, 2.0, 3.0, 2.0], "persistence": [0.0, 2.0, 3.0, 4.0],
    })


def test_add_segments_uses_austin_local_time():
    out = add_segments(_frame(), pd.Series({1: 1, 2: 0}))
    assert out["hour_band"].tolist() == ["00–06", "18–24", "18–24", "12–18"]
    # 2018-11-01 04:45 UTC = 31 Eki 23:45 CDT; 2018-12-01 00:00 UTC = 30 Kas 18:00 CST
    assert out["month"].tolist() == ["2018-11", "2018-10", "2018-11", "2018-10"]
    assert out["solar"].tolist() == ["solarlı", "solarlı", "solarsız", "solarsız"]


def test_month_label_follows_local_date_at_split_boundaries():
    # Test başı 16 Eki 00:00 UTC = 15 Eki 19:00 CDT; val başı 1 Eyl 00:00 UTC = 31 Ağu 19:00 CDT
    ts = pd.to_datetime(["2018-10-16 00:00", "2018-09-01 00:00", "2018-09-15 12:00"], utc=True)
    df = pd.DataFrame({"dataid": [1, 1, 1], "target_utc": ts})
    assert add_segments(df, pd.Series({1: 1}))["month"].tolist() == ["2018-10", "2018-08", "2018-09"]


def test_add_segments_missing_owner_raises():
    with pytest.raises(ValueError):
        add_segments(_frame(), pd.Series({1: 1}))


def test_segment_table_rmse_and_skill():
    df = add_segments(_frame(), pd.Series({1: 1, 2: 0}))
    t = segment_table(df, "solar", ["m"]).set_index(["value", "horizon"])
    # solarlı, havuz: m hataları [1, 0] → RMSE √0.5; persistence [−1, 0] → √0.5 → beceri 0
    row = t.loc[("solarlı", "pooled")]
    assert row["n"] == 2 and np.isclose(row["rmse"], np.sqrt(0.5)) and np.isclose(row["skill"], 0.0)
    assert np.isclose(t.loc[("solarsız", "2"), "mae"], 2.0)


def test_household_table_pooled_and_per_horizon():
    t = household_table(_frame(), ["m", "persistence"]).set_index(["dataid", "horizon"])
    assert np.isclose(t.loc[(1, "1"), "m"], 1.0)
    assert np.isclose(t.loc[(2, "pooled"), "m"], np.sqrt(2.0))
    assert len(t) == 2 * 3
