"""Veri yükleme ve zaman serisi bölme yardımcıları."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT   = Path(__file__).resolve().parents[2]
DATA_RAW       = PROJECT_ROOT / "data" / "raw"
DATA_PARQUET   = PROJECT_ROOT / "data" / "parquet"
DATA_SAMPLES   = PROJECT_ROOT / "data" / "samples"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# ADR-009 kronolojik split sınırları (UTC, dahil)
TRAIN_END = "2018-08-31 23:59:59"
VAL_END   = "2018-10-15 23:59:59"

# ─────────────────────────────────────────────────────────────────────────────
# Feature setleri  (15min_eda.parquet sütun adlarıyla eşleşmeli)
# ─────────────────────────────────────────────────────────────────────────────

# Ortak temel: lag/rolling EDA'da üretildi, TEKRAR hesaplanmıyor.
_CORE_FEATURES: list[str] = [
    # kimlik & segment (solar_owner yalnız train'den — ADR-011)
    "dataid_enc", "solar_owner",
    # zamansal bayraklar
    "is_weekend", "is_holiday",
    # döngüsel temporal (ham hour/dow/month kullanılmıyor)
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    # kategorik (one-hot veya CatBoost native)
    "season",
    # hava
    "temperature_2m", "CDD", "HDD",
    "temp_lag_4h", "temp_lag_24h", "CDD_roll_24h", "HDD_roll_24h", "is_extreme_hot",
    # 1dk volatilite (1 adım gecikmeli — ADR-011)
    "grid_1m_std_lag_1", "grid_1m_range_lag_1",
    # lag / rolling (EDA'dan gelir)
    "lag_1", "lag_4", "lag_96", "lag_192", "lag_672",
    "roll_mean_4", "roll_std_4", "roll_mean_96", "roll_std_96",
    "roll_mean_672", "roll_std_672",
    # cihaz türevleri (has_* ve kapasite yalnız train'den; kWh önceki günün toplamı — ADR-011)
    "has_air1", "has_furnace1", "has_dishwasher1", "has_refrigerator1",
    "air1_prev_day_kwh", "furnace1_prev_day_kwh", "refrigerator1_prev_day_kwh",
    "solar_capacity_proxy", "solar_normalized_lag_1", "solar_normalized_lag_96",
]

FEATURE_SETS: dict[str, list[str]] = {
    # B — Sıkı set (BİRİNCİL): hedefle aynı aralığın hiçbir ölçümü yok (ADR-011)
    "B_tight": _CORE_FEATURES,
    # A — Geniş set: anlık şebeke ölçümleri dahil (referans / sızıntı karşılaştırması).
    # `grid` burada yok: ADR-011'den beri hedefin kendisidir.
    "A_wide":  _CORE_FEATURES + ["grid_1m_mean", "solar"],
}

# ADR-011: net_load = grid (sayaçtaki işaretli net yük)
TARGET = "net_load"

# Hedefle aynı aralığı (ya da aynı günün geleceğini) taşıyan kolonlar; B_tight'a giremez (ADR-011).
FORBIDDEN_FEATURES: list[str] = [
    "grid", "solar", "grid_1m_mean", "grid_1m_min", "grid_1m_max",
    "grid_1m_std", "grid_1m_range", "n_minutes_observed",
    "appliance_share", "solar_normalized",
    "air1_daily_kwh", "furnace1_daily_kwh", "refrigerator1_daily_kwh",
]

# Asla feature olarak kullanılmayacak sütunlar (indeks / meta / yüksek-korelasyon zaten B'de hariç)
DROP_ALWAYS: list[str] = [
    "ts_utc", "local_15min",
    "grid_1m_min", "grid_1m_max",          # range zaten var
    "hour", "dayofweek", "month", "weekofyear",  # döngüsel sin/cos yeterli
    # ham cihaz sütunları (günlük kWh / has_* türevleri kullanılıyor)
    "air1", "furnace1", "dishwasher1", "clotheswasher1",
    "microwave1", "disposal1", "drye1", "kitchenapp1", "kitchenapp2", "oven1", "refrigerator1",
]


# ─────────────────────────────────────────────────────────────────────────────
# Yükleme
# ─────────────────────────────────────────────────────────────────────────────

def load_eda_dataset(
    path: Path | str | None = None,
    drop_flag2: bool = True,
) -> pd.DataFrame:
    """15min_eda.parquet yükler; isteğe bağlı data_quality_flag==2 satırları hariç tutar.

    Args:
        path:       Parquet dosyası yolu. None ise varsayılan konumu kullanır.
        drop_flag2: True (varsayılan) → büyük gap / düşük güven satırları düşürülür.

    Returns:
        ts_utc sütununa göre sıralı DataFrame.
    """
    if path is None:
        path = DATA_PARQUET / "15min_eda.parquet"
    df = pd.read_parquet(path)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df.sort_values("ts_utc").reset_index(drop=True)
    if drop_flag2 and "data_quality_flag" in df.columns:
        before = len(df)
        df = df[df["data_quality_flag"] != 2].reset_index(drop=True)
        print(f"[load_eda_dataset] data_quality_flag==2 düşürüldü: {before - len(df):,} satır")
    print(f"[load_eda_dataset] Yüklendi: {df.shape[0]:,} satır × {df.shape[1]} sütun")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Kronolojik bölme
# ─────────────────────────────────────────────────────────────────────────────

def chronological_split(
    df: pd.DataFrame,
    ts_col: str = "ts_utc",
    train_end: str = TRAIN_END,
    val_end:   str = VAL_END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Zaman sırasına uygun train / val / test bölmesi.

    Varsayılan kesimler (2018 yılı, 15dk frekanslı panel):
        train : 2018-01-01 → 2018-08-31  (~%70)
        val   : 2018-09-01 → 2018-10-15  (~%12)
        test  : 2018-10-16 → 2018-12-31  (~%18)

    25 hane paneli için kesim GLobal zaman çizelgesine göre yapılır:
    tüm haneler aynı tarihte kesilir; hane karışımı yoktur.

    Args:
        df:        Zaman sıralı DataFrame.
        ts_col:    UTC zaman damgası sütunu adı.
        train_end: Train bitiş tarihi (dahil).
        val_end:   Validation bitiş tarihi (dahil).

    Returns:
        (train_df, val_df, test_df)
    """
    ts = pd.to_datetime(df[ts_col], utc=True)
    t_end = pd.Timestamp(train_end, tz="UTC")
    v_end = pd.Timestamp(val_end,   tz="UTC")

    train = df[ts <= t_end].copy()
    val   = df[(ts > t_end) & (ts <= v_end)].copy()
    test  = df[ts > v_end].copy()

    print(
        f"[chronological_split] train={len(train):,}  val={len(val):,}  test={len(test):,}"
        f"  ({len(train)/len(df)*100:.1f}% / {len(val)/len(df)*100:.1f}% / {len(test)/len(df)*100:.1f}%)"
    )
    return train, val, test
