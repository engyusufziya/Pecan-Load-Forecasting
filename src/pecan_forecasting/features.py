"""Özellik mühendisliği ve dönüşümler.

Kapsam:
    - Zamansal ve döngüsel özellikler
    - Gecikme (lag) ve hareketli ortalama özellikleri
    - Dış hava verisi entegrasyonu (open-meteo API)
    - Kronolojik bölme (train/val/test)
    - Scaler fit & persist (sadece train seti üzerine)
    - Windowing → PyTorch tensör hazırlığı
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pecan_forecasting.data import TRAIN_END

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS  = PROJECT_ROOT / "checkpoints"
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

# Austin TX koordinatları (Open-Meteo Archive API)
AUSTIN_LAT = 30.2672
AUSTIN_LON = -97.7431
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


# ─────────────────────────────────────────────
# 1. Hedef değişken
# ─────────────────────────────────────────────

def compute_net_load(df: pd.DataFrame) -> pd.DataFrame:
    """net_load = grid (ADR-011).

    `grid` sayaçtaki işaretli net ölçümdür (tüketim − solar); solar ayrıca
    çıkarılmaz. Negatif değerler solar şebeke enjeksiyonunu gösterir; korunur.
    """
    df = df.copy()
    df["net_load"] = df["grid"]
    return df


# ─────────────────────────────────────────────
# 2. Zamansal ve döngüsel özellikler
# ─────────────────────────────────────────────

def add_temporal_features(
    df: pd.DataFrame,
    timestamp_col: str = "local_15min",
) -> pd.DataFrame:
    """Saat, gün, ay, döngüsel (sin/cos) ve tatil özellikleri ekler.

    Tatil takvimi: Texas (US/TX) tatilleri `is_holiday` bayrağı olarak eklenir.
    `holidays` paketi kurulu değilse `is_holiday` sütunu sıfırla doldurulur.
    """
    try:
        import holidays as hol  # type: ignore[import-untyped]
        tx_holidays: dict[datetime.date, str] = hol.country_holidays("US", subdiv="TX")
    except ImportError:
        tx_holidays = {}

    df = df.copy()
    ts: pd.Series = pd.to_datetime(df[timestamp_col], utc=True)

    df["hour"]       = ts.dt.hour
    df["dayofweek"]  = ts.dt.dayofweek
    df["month"]      = ts.dt.month
    # isocalendar() → DataFrame; .week → Series (aynı index, int'e cast edilir)
    df["weekofyear"] = ts.dt.isocalendar().week.astype(int).values

    # Döngüsel kodlama (sin/cos)
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # Tatil bayrağı: tz-aware normalize → date() → tatil sözlüğünde arama
    if tx_holidays:
        df["is_holiday"] = ts.dt.normalize().map(
            lambda d: int(d.date() in tx_holidays) if not pd.isnull(d) else 0
        ).astype(int)
    else:
        df["is_holiday"] = 0

    return df


# ─────────────────────────────────────────────
# 3. Gecikme ve hareketli ortalama özellikleri
# ─────────────────────────────────────────────

def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "net_load",
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
    group_col: str = "dataid",
) -> pd.DataFrame:
    """Hane bazlı lag ve rolling mean özellikleri ekler.

    Args:
        df: DataFrame (en az `group_col` ve `timestamp_col` sütunları olmalı).
        target_col: Gecikme uygulanacak sütun.
        lags: Gecikme adım listesi. Varsayılan: [96, 192, 672]
              (96 = 24 saat, 192 = 48 saat, 672 = 7 gün; 15 dakikalık frekans için).
        rolling_windows: Hareketli ortalama pencere listesi. Varsayılan: [96, 672].
        group_col: Haneler arası sızıntıyı önlemek için gruplama sütunu.
    """
    if lags is None:
        lags = [96, 192, 672]
    if rolling_windows is None:
        rolling_windows = [96, 672]

    df = df.copy().sort_values([group_col, "local_15min"]).reset_index(drop=True)

    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_col, observed=True)[target_col].shift(lag)

    for window in rolling_windows:
        # Varsayılan argüman ile lambda kapatma hatasını önle
        df[f"rolling_mean_{window}"] = (
            df.groupby(group_col, observed=True)[target_col]
            .transform(
                lambda x, w=window: x.shift(1).rolling(w, min_periods=w // 2).mean()
            )
        )

    return df


# ─────────────────────────────────────────────
# 3b. Sızıntısız türetilmiş özellikler (ADR-011, bölüm B)
# ─────────────────────────────────────────────

STEP = pd.Timedelta(minutes=15)
TOP_APPLIANCES = ["air1", "furnace1", "dishwasher1", "clotheswasher1", "refrigerator1", "microwave1"]
DAILY_KWH_APPLIANCES = ["air1", "furnace1", "refrigerator1"]
WEATHER_LAG_COLUMNS = ["temp_lag_4h", "temp_lag_24h", "CDD_roll_24h", "HDD_roll_24h"]


def _sorted_regular_panel(df: pd.DataFrame, group_col: str, ts_col: str) -> pd.DataFrame:
    """Paneli (hane, zaman) sırasına koyar; her hanede adım tam 15 dk değilse hata verir.

    Satır kaydırmanın gerçek zaman gecikmesine eşit olması bu koşula bağlıdır.
    """
    s = df.sort_values([group_col, ts_col])
    steps = s.groupby(group_col, observed=True)[ts_col].diff().dropna()
    if (steps != STEP).any():
        raise ValueError(f"Panel düzenli değil: '{ts_col}' adımı her hanede 15 dk olmalı.")
    return s


def add_group_lags(
    df: pd.DataFrame,
    cols: list[str],
    lags: list[int],
    group_col: str = "dataid",
    ts_col: str = "ts_utc",
) -> pd.DataFrame:
    """Hane bazlı gecikmeli kopyalar ekler: ``{col}_lag_{lag}`` (lag: 15 dk adım sayısı).

    Satır sırası ve index korunur.
    """
    out = df.copy()
    grouped = _sorted_regular_panel(out, group_col, ts_col).groupby(group_col, observed=True)
    for col in cols:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = grouped[col].shift(lag).astype("float32")
    return out


def fit_household_statics(
    train_df: pd.DataFrame,
    group_col: str = "dataid",
    solar_owner_min_kw: float = 0.05,
    presence_min_share: float = 0.05,
    capacity_quantile: float = 0.99,
) -> pd.DataFrame:
    """Hane bazlı statikleri hesaplar. Yalnız train dönemi satırlarıyla çağrılmalıdır.

    Returns:
        Index: hane. Sütunlar: ``solar_owner`` (ortalama solar ≥ eşik),
        ``solar_capacity_proxy`` (solar sahiplerinde solar p99, diğerlerinde 0),
        ``has_{cihaz}`` (cihaz ölçümünün dolu olduğu satır payı ≥ eşik).
    """
    grouped = train_df.groupby(group_col, observed=True)
    statics = pd.DataFrame(index=grouped.size().index)

    owner = grouped["solar"].mean() >= solar_owner_min_kw
    statics["solar_owner"] = owner.astype("int8")
    capacity = grouped["solar"].quantile(capacity_quantile)
    statics["solar_capacity_proxy"] = capacity.where(owner, 0.0).fillna(0.0).astype("float32")

    for appliance in TOP_APPLIANCES:
        if appliance in train_df.columns:
            share = grouped[appliance].agg(lambda x: x.notna().mean())
            statics[f"has_{appliance}"] = (share >= presence_min_share).astype("int8")
    return statics


def add_household_statics(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
    group_col: str = "dataid",
    ts_col: str = "ts_utc",
) -> pd.DataFrame:
    """Statikleri yalnız ``ts <= train_end`` satırlarından hesaplar, tüm satırlara yazar.

    Train döneminde hiç satırı olmayan hanelerde tüm statikler 0'dır.
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col], utc=True)
    statics = fit_household_statics(out[ts <= pd.Timestamp(train_end, tz="UTC")], group_col)
    for col in statics.columns:
        out[col] = out[group_col].map(statics[col]).fillna(0).astype(statics[col].dtype)
    return out


def add_solar_normalized_lags(
    df: pd.DataFrame,
    lags: list[int] | None = None,
    group_col: str = "dataid",
    ts_col: str = "ts_utc",
) -> pd.DataFrame:
    """``solar_normalized_lag_{lag}`` ekler: solar / kapasite, [0, 1], hane bazlı gecikmeli.

    ``solar_owner`` ve ``solar_capacity_proxy`` önceden eklenmiş olmalıdır
    (`add_household_statics`). O anki ``solar_normalized`` tabloya yazılmaz:
    hedefle aynı aralığın solar değeri sızıntıdır.
    """
    if lags is None:
        lags = [1, 96]
    out = df.copy()
    is_owner = (out["solar_owner"] == 1) & (out["solar_capacity_proxy"] > 0)
    out["solar_normalized"] = np.where(
        is_owner, (out["solar"] / out["solar_capacity_proxy"]).clip(0, 1), 0.0
    )
    out = add_group_lags(out, ["solar_normalized"], lags, group_col, ts_col)
    return out.drop(columns=["solar_normalized"])


def add_prev_day_kwh(
    df: pd.DataFrame,
    appliances: list[str] | None = None,
    group_col: str = "dataid",
    ts_col: str = "ts_utc",
) -> pd.DataFrame:
    """``{cihaz}_prev_day_kwh`` ekler: önceki UTC gününün toplam tüketimi (kWh).

    Aynı günün toplamı, günün henüz yaşanmamış saatlerini içerdiği için kullanılmaz.
    Önceki günü olmayan satırlar NaN kalır.
    """
    if appliances is None:
        appliances = DAILY_KWH_APPLIANCES
    out = df.copy()
    day = pd.to_datetime(out[ts_col], utc=True).dt.floor("D")
    prev_day_keys = pd.MultiIndex.from_arrays([out[group_col], day - pd.Timedelta(days=1)])
    for appliance in appliances:
        daily_kwh = out[appliance].groupby([out[group_col], day]).sum(min_count=1) * 0.25
        out[f"{appliance}_prev_day_kwh"] = daily_kwh.reindex(prev_day_keys).to_numpy(dtype="float32")
    return out


def build_weather_lag_table(weather_df: pd.DataFrame, base_temp: float = 18.3) -> pd.DataFrame:
    """Saatlik hava tablosunda gecikme ve 24 saatlik toplamları hesaplar.

    Hesap saatlik tabloda yapılır; 25 haneli panelde satır kaydırmak 4/24 saat
    geriye gitmez (ADR-011).

    Returns:
        Index: saat (UTC). ``temp_lag_4h`` / ``temp_lag_24h``: 4 ve 24 saat önceki
        sıcaklık. ``CDD_roll_24h`` / ``HDD_roll_24h``: o saatten önceki 24 saatin
        toplamı (derece-saat), o anki saat hariç.
    """
    hours = pd.to_datetime(weather_df["timestamp"], utc=True).dt.floor("h")
    temp = pd.Series(weather_df["temperature_2m"].to_numpy(dtype="float64"), index=hours)
    temp = temp[~temp.index.duplicated()].sort_index().asfreq("h")

    cdd = (temp - base_temp).clip(lower=0)
    hdd = (base_temp - temp).clip(lower=0)
    table = pd.DataFrame(
        {
            "temp_lag_4h": temp.shift(4),
            "temp_lag_24h": temp.shift(24),
            "CDD_roll_24h": cdd.shift(1).rolling(24, min_periods=12).sum(),
            "HDD_roll_24h": hdd.shift(1).rolling(24, min_periods=12).sum(),
        }
    )
    return table.astype("float32")


def add_weather_lag_features(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    ts_col: str = "ts_utc",
    base_temp: float = 18.3,
) -> pd.DataFrame:
    """`build_weather_lag_table` çıktısını 15 dk'lık panele saat bazında yazar."""
    out = df.copy()
    table = build_weather_lag_table(weather_df, base_temp)
    hour = pd.to_datetime(out[ts_col], utc=True).dt.floor("h")
    for col in WEATHER_LAG_COLUMNS:
        out[col] = hour.map(table[col]).to_numpy(dtype="float32")
    return out


def add_leakage_safe_features(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    train_end: str = TRAIN_END,
) -> pd.DataFrame:
    """ADR-011 bölüm B'deki tüm düzeltilmiş özellikleri tek çağrıda ekler."""
    out = add_household_statics(df, train_end)
    out = add_solar_normalized_lags(out)
    out = add_prev_day_kwh(out)
    out = add_group_lags(out, ["grid_1m_std", "grid_1m_range"], [1])
    return add_weather_lag_features(out, weather_df)


# ─────────────────────────────────────────────
# 4. Dış hava verisi (Open-Meteo CSV dışa aktarımı + Archive API)
# ─────────────────────────────────────────────


def load_weather_from_openmeteo_export_csv(path: Path | str) -> pd.DataFrame:
    """Open-Meteo web arayüzünden indirilen saatlik CSV'yi okur.

    Dosya tipik olarak 3 satır meta (koordinat, boş satır) + ``time`` başlıklı
    tablo içerir. Sadece ``temperature_2m`` varsa diğer saatlik kolonlar NaN ile
    eklenir (API çıktısı ile aynı şema).

    Args:
        path: ``open-meteo-*.csv`` gibi ham dosya yolu.

    Returns:
        Sütunlar: ``timestamp``, ``temperature_2m``, ``relative_humidity_2m``,
        ``shortwave_radiation``, ``wind_speed_10m`` (UTC ``timestamp``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Hava CSV bulunamadı: {path}")

    raw = pd.read_csv(path, skiprows=3)
    raw = raw.rename(columns=lambda c: str(c).strip())

    if "time" not in raw.columns:
        raise ValueError(f"Beklenen 'time' sütunu yok. Kolonlar: {list(raw.columns)}")

    temp_col = next(
        (c for c in raw.columns if c != "time" and "temperature" in c.lower()),
        None,
    )
    if temp_col is None:
        raise ValueError(f"Sıcaklık sütunu bulunamadı. Kolonlar: {list(raw.columns)}")

    weather_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["time"], utc=True),
            "temperature_2m": pd.to_numeric(raw[temp_col], errors="coerce"),
        }
    )

    for col in (
        "relative_humidity_2m",
        "shortwave_radiation",
        "wind_speed_10m",
    ):
        if col in raw.columns:
            weather_df[col] = pd.to_numeric(raw[col], errors="coerce")
        else:
            weather_df[col] = np.nan

    return weather_df


def merge_weather_hourly_ts_utc(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    *,
    base_temp: float = 18.3,
) -> pd.DataFrame:
    """``ts_utc`` (15 dk) ile saatlik hava tablosunu birleştirir; CDD/HDD ekler.

    Önceden var olan hava sütunları varsa kaldırılıp yeniden birleştirilir
    (notebook'u tekrar çalıştırma için).
    """
    out = df.copy()
    for c in (
        "temperature_2m",
        "relative_humidity_2m",
        "shortwave_radiation",
        "wind_speed_10m",
        "CDD",
        "HDD",
    ):
        if c in out.columns:
            out = out.drop(columns=[c])

    w = weather_df.copy()
    w["ts_hour"] = pd.to_datetime(w["timestamp"], utc=True).dt.floor("h")
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    out["ts_hour"] = out["ts_utc"].dt.floor("h")

    merge_cols: list[str] = ["ts_hour"]
    for c in (
        "temperature_2m",
        "relative_humidity_2m",
        "shortwave_radiation",
        "wind_speed_10m",
    ):
        if c in w.columns:
            merge_cols.append(c)

    out = out.merge(w[merge_cols], on="ts_hour", how="left").drop(columns=["ts_hour"])

    if "temperature_2m" not in out.columns:
        raise ValueError("weather_df içinde temperature_2m yok.")

    for c in ("relative_humidity_2m", "shortwave_radiation", "wind_speed_10m"):
        if c not in out.columns:
            out[c] = np.nan

    out["CDD"] = (out["temperature_2m"] - base_temp).clip(lower=0)
    out["HDD"] = (base_temp - out["temperature_2m"]).clip(lower=0)
    return out


def fetch_weather_austin(
    start_date: str,
    end_date: str,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Austin TX için saatlik hava verisi çeker (Open-Meteo Archive REST API).

    Ücretsiz uç nokta; API anahtarı gerekmez. İstek şu taban URL ile yapılır:
    ``https://archive-api.open-meteo.com/v1/archive`` — örnek dokümantasyondaki
    Berlin koordinatları yerine ``AUSTIN_LAT`` / ``AUSTIN_LON`` kullanılır.

    Args:
        start_date: "YYYY-MM-DD" formatında başlangıç tarihi.
        end_date:   "YYYY-MM-DD" formatında bitiş tarihi.
        save_path:  Varsa Parquet olarak kaydeder (ZSTD sıkıştırma).

    Returns:
        ``timestamp`` sütunu UTC olan saatlik hava verisi DataFrame'i.

    Gereksinim: ``requests``. İsteğe bağlı: ``requests-cache`` + ``retry-requests``
    (varsa otomatik önbellek ve yeniden deneme kullanılır).
    """
    import requests  # noqa: PLC0415

    hourly_vars = (
        "temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_10m"
    )
    params: dict[str, str] = {
        "latitude": str(AUSTIN_LAT),
        "longitude": str(AUSTIN_LON),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": "UTC",
    }

    session: Any = requests.Session()
    try:
        import requests_cache  # type: ignore[import-untyped]
        from retry_requests import retry  # type: ignore[import-untyped]

        cache_dir = PROJECT_ROOT / ".cache" / "open_meteo_weather"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = requests_cache.CachedSession(str(cache_dir), expire_after=86400 * 7)
        session = retry(cached, retries=5, backoff_factor=0.3)
    except ImportError:
        pass

    resp = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=120)
    resp.raise_for_status()
    payload = resp.json()

    if "reason" in payload or "error" in payload:
        msg = payload.get("reason") or payload.get("error") or str(payload)
        raise RuntimeError(f"Open-Meteo API hatası: {msg}")

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError(f"Beklenmeyen API yanıtı (hourly yok): keys={list(payload.keys())}")

    times = hourly["time"]
    weather_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "temperature_2m": hourly["temperature_2m"],
            "relative_humidity_2m": hourly["relative_humidity_2m"],
            "shortwave_radiation": hourly["shortwave_radiation"],
            "wind_speed_10m": hourly["wind_speed_10m"],
        }
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        weather_df.to_parquet(save_path, index=False, compression="zstd")

    return weather_df


def merge_weather(
    df: pd.DataFrame,
    weather_df: pd.DataFrame,
    ts_col: str = "local_15min",
) -> pd.DataFrame:
    """Veri setini saatlik hava verisiyle birleştirir.

    15 dakikalık zaman damgaları saate yuvarlanarak (floor) hava verisiyle
    LEFT JOIN yapılır. Eşleşmeyen satırlar NaN kalır.
    """
    df = df.copy()

    # pandas 3.0+: "H" alias deprecated → "h" kullan
    df["_ts_hour"] = pd.to_datetime(df[ts_col], utc=True).dt.floor("h")

    weather_merge = weather_df.copy()
    weather_merge = weather_merge.rename(columns={"timestamp": "_ts_hour"})
    weather_merge["_ts_hour"] = pd.to_datetime(weather_merge["_ts_hour"], utc=True)

    df = df.merge(weather_merge, on="_ts_hour", how="left")
    df = df.drop(columns=["_ts_hour"])
    return df


# ─────────────────────────────────────────────
# 5. Kronolojik bölme
# ─────────────────────────────────────────────
# Oran bazlı bölme kaldırıldı (bir zaman damgasını iki bölüme ayırabiliyordu; R1 denetimi,
# Tur 4). Tek yetkili split: `data.chronological_split` (ADR-009 tarih sınırları).


# ─────────────────────────────────────────────
# 6. Scaler fit & persist
# ─────────────────────────────────────────────

def fit_and_save_scaler(
    X_train: np.ndarray,
    scaler_type: str = "standard",
    save_name: str = "scaler_train.pkl",
) -> Any:
    """Scaler'ı sadece train seti üzerine fit eder ve kaydeder.

    Args:
        X_train:     Train özellik matrisi [n_samples, n_features].
        scaler_type: "standard" (StandardScaler) veya "minmax" (MinMaxScaler).
        save_name:   `checkpoints/` altında kayıt dosya ismi.

    Returns:
        Fit edilmiş scaler nesnesi.
    """
    from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: PLC0415

    if scaler_type not in {"standard", "minmax"}:
        raise ValueError(f"scaler_type 'standard' veya 'minmax' olmalı, alınan: {scaler_type!r}")

    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    scaler.fit(X_train)
    save_path = CHECKPOINTS / save_name
    joblib.dump(scaler, save_path)
    return scaler


def load_scaler(save_name: str = "scaler_train.pkl") -> Any:
    """Kaydedilmiş scaler'ı yükler."""
    path = CHECKPOINTS / save_name
    if not path.exists():
        raise FileNotFoundError(f"Scaler dosyası bulunamadı: {path}")
    return joblib.load(path)


# ─────────────────────────────────────────────
# 7. Windowing → [batch, lookback, features]
# ─────────────────────────────────────────────

def create_windows(
    values: np.ndarray,
    lookback: int = 96,
    horizon: int = 4,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zaman serisi pencerelerini oluşturur.

    Not: CNN-TFT eğitimi bunu değil `sequences.py`'yi kullanır (ADR-013 hizalaması,
    zaman boşluğu kontrolü, bellekte pencere üretmeden indeksleme).

    Args:
        values:   [time, features] şeklinde numpy dizisi.
                  Son sütunun hedef değişken olduğu varsayılır.
        lookback: Geri bakış penceresi (adım sayısı).
        horizon:  Tahmin ufku (adım sayısı).
        groups:   [time] uzunluğunda hane kimlikleri (ör. `dataid`). Verilirse
                  pencereler yalnız aynı hanenin ardışık satırlarından üretilir;
                  hane geçişini kapsayan pencere üretilmez. Çok haneli veride
                  zorunludur; None ise tüm satırlar tek seri sayılır.

    Returns:
        X: [n_windows, lookback, features]
        y: [n_windows, horizon]  — son sütun (hedef değişken) değerleri.

    Raises:
        ValueError: `groups` uzunluğu `values` ile uyuşmazsa ya da hiçbir
                    hane segmenti `lookback + horizon` adımı karşılamıyorsa.
    """
    if groups is None:
        groups = np.zeros(len(values), dtype=int)
    groups = np.asarray(groups)
    if len(groups) != len(values):
        raise ValueError(
            f"groups uzunluğu ({len(groups)}) values uzunluğuna ({len(values)}) eşit değil."
        )

    # Ardışık aynı-hane segmentleri: [starts[k], ends[k])
    bounds = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, len(values)]

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for start, end in zip(starts, ends):
        for i in range(start + lookback, end - horizon + 1):
            X_list.append(values[i - lookback : i])
            y_list.append(values[i : i + horizon, -1])  # Son sütun = hedef

    if not X_list:
        raise ValueError(
            f"Hiçbir hane segmenti lookback+horizon ({lookback + horizon}) adımı "
            f"karşılamıyor (en uzun segment: {int((ends - starts).max())})."
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
    )
