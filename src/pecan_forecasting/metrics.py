"""Tahmin metrikleri ve baseline modeller.

Metrikler:
    mae, rmse, mape, smape, wape, pinball_loss, interval_coverage, interval_width
    quantile_tail_table       — alt/üst kuyruk ihlalleri (ufuk başına + havuzlanmış)
    horizon_report            — ADR-013 §4 tablosu (ufuk başına + havuzlanmış)

Karşılaştırma testi (ADR-013 §5):
    diebold_mariano, grouped_dm (kayıp grup ortalamalı), holm_adjust

Baseline modeller:
    persistence_forecast      — ŷ(t) = y(t-1)
    seasonal_naive_forecast   — ŷ(t) = y(t - season_period)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Nokta tahmin metrikleri
# ─────────────────────────────────────────────

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error (%).

    Sıfıra yakın gerçek değerlerde kararsızlığı önlemek için `eps` kullanılır.
    """
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error (%).

    Pozitif ve negatif yönde simetrik hata ölçer.
    """
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + eps
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


# ─────────────────────────────────────────────
# Olasılıksal metrik
# ─────────────────────────────────────────────

def pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float = 0.5,
) -> float:
    """Pinball (Quantile) Loss.

    Args:
        y_true:   Gerçek değerler.
        y_pred:   Tahmin değerleri.
        quantile: Hedef quantile (0 < q < 1). q=0.5 → MAE/2.

    Returns:
        Ortalama pinball kaybı.
    """
    errors = y_true - y_pred
    return float(np.mean(np.where(errors >= 0, quantile * errors, (quantile - 1) * errors)))


def sort_quantiles(q_pred: np.ndarray) -> np.ndarray:
    """Kuantil tahminlerini son eksende artan sıraya dizer (çıkarım sonrası yeniden düzenleme).

    Model q10 ≤ q50 ≤ q90 sırasını garanti etmez; kesişen örneklerde kapsama ve
    aralık genişliği anlamsızlaşır. Sıralama, kuantil seviyeleri artan verildiğinde
    her örnekte toplam pinball kaybını artırmaz. Raporlanan metrikler sıralı
    tahminle, kesişme oranı ham tahminle hesaplanır.

    Args:
        q_pred: [..., n_quantiles], kuantil seviyeleri artan sırada.
    """
    return np.sort(q_pred, axis=-1)


def interval_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Gerçek değerin [lo, hi] aralığına düşme oranı (q10–q90 için nominal %80)."""
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def interval_width(lo: np.ndarray, hi: np.ndarray) -> float:
    """Ortalama aralık genişliği (hedef biriminde)."""
    return float(np.mean(hi - lo))


def quantile_tail_table(
    df: pd.DataFrame, lo_col: str = "cnn_q10", hi_col: str = "cnn_q90"
) -> pd.DataFrame:
    """Aralığın alt/üst kuyruk ihlalleri: ufuk başına (`h`) ve havuzlanmış (`pooled`).

    Kapsama tek başına kuyruk dengesini göstermez (R7 denetimi, Tur 4): nominal
    P(y < q10) = P(y > q90) = %10. Katı eşitsizlik; sınıra eşit değer aralıkta sayılır
    (`interval_coverage` ile tutarlı). Kesişen (lo > hi) satırda hata verir.

    Args:
        df: `h`, `y`, `lo_col`, `hi_col` kolonları.
    """
    vals = df[["y", lo_col, hi_col]].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("quantile_tail_table: sonlu olmayan değer")
    if (vals[:, 1] > vals[:, 2]).any():
        raise ValueError(f"quantile_tail_table: {lo_col} > {hi_col} olan satır var")
    below = df["y"] < df[lo_col]
    above = df["y"] > df[hi_col]
    groups = [(str(h), df["h"] == h) for h in sorted(df["h"].unique())]
    groups.append(("pooled", pd.Series(True, index=df.index)))
    rows = []
    for label, mask in groups:
        n = int(mask.sum())
        n_below, n_above = int(below[mask].sum()), int(above[mask].sum())
        rows.append({
            "horizon": label, "n": n,
            "n_below_q10": n_below, "n_above_q90": n_above,
            "below_q10_rate": n_below / n, "above_q90_rate": n_above / n,
        })
    return pd.DataFrame(rows)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: Σ|e| / Σ|y| (oran; sıfır geçişinde şişmez, ADR-013 §4)."""
    denom = float(np.sum(np.abs(y_true)))
    # Sıfır paydada inf/NaN uyarısı yerine açık NaN (R7 denetimi, Tur 4)
    return float(np.sum(np.abs(y_true - y_pred))) / denom if denom > 0 else np.nan


def _horizon_slices(horizon: int) -> list[tuple[str, slice]]:
    """Ufuk başına (h = 1…H) dilimler ve havuzlanmış (`pooled`) dilim."""
    return [(str(h + 1), slice(h, h + 1)) for h in range(horizon)] + [("pooled", slice(None))]


def point_horizon_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persist: np.ndarray,
) -> pd.DataFrame:
    """ADR-013 §4 nokta metrikleri: ufuk başına ve havuzlanmış satırlar.

    Kuantil çıktısı olmayan çok ufuklu baseline'lar bunu doğrudan kullanır;
    `horizon_report` aynı sütunları q50 ile üretir.

    Args:
        y_true:    [n, H] gerçek değer (kW).
        y_pred:    [n, H] nokta tahmini (kW).
        y_persist: [n] persistence tahmini y(t0); her ufukta aynıdır (ADR-013 §1).
    """
    persist = np.broadcast_to(y_persist[:, None], y_true.shape)

    def row(h, sl) -> dict:
        y, yh, yp = y_true[:, sl].ravel(), y_pred[:, sl].ravel(), persist[:, sl].ravel()
        rmse_m, rmse_p = rmse(y, yh), rmse(y, yp)
        return {
            "horizon": h,
            "n": len(y),
            "rmse": rmse_m,
            "mae": mae(y, yh),
            "wape": wape(y, yh),
            "rmse_persistence": rmse_p,
            "skill": 1 - rmse_m / rmse_p if rmse_p > 0 else np.nan,  # R7 denetimi, Tur 4
            "smape": smape(y, yh),             # yalnız Bitirme 1 sürekliliği; yorumlanmaz (§4)
            "mape_eps": mape_filtered(y, yh),
        }

    return pd.DataFrame([row(h, sl) for h, sl in _horizon_slices(y_true.shape[1])])


def horizon_report(
    y_true: np.ndarray,
    q_pred_raw: np.ndarray,
    y_persist: np.ndarray,
    quantiles: list[float],
) -> pd.DataFrame:
    """ADR-013 §4 metrikleri: ufuk başına (h = 1…H) ve havuzlanmış (`pooled`) satırlar.

    Nokta tahmini q50'dir. Kesişme oranı ham tahminden, öbür tüm metrikler
    `sort_quantiles` ile sıralanmış tahminden hesaplanır (ADR-013 notu, 2026-11-22).

    Args:
        y_true:     [n, H] gerçek değer (kW).
        q_pred_raw: [n, H, Q] ham kuantil tahmini (kW), seviyeler artan.
        y_persist:  [n] persistence tahmini y(t0); her ufukta aynıdır (ADR-013 §1).
        quantiles:  0.1, 0.5 ve 0.9'u içermeli.
    """
    i10, i50, i90 = (quantiles.index(q) for q in (0.1, 0.5, 0.9))
    q_sorted = sort_quantiles(q_pred_raw)
    crossed = (q_pred_raw[..., :-1] > q_pred_raw[..., 1:]).any(axis=-1)   # [n, H]
    point = point_horizon_report(y_true, q_sorted[..., i50], y_persist)

    def row(sl) -> dict:
        y, q = y_true[:, sl].ravel(), q_sorted[:, sl]
        q10, q50, q90 = (q[..., i].ravel() for i in (i10, i50, i90))
        return {
            "pinball_q10": pinball_loss(y, q10, 0.1),
            "pinball_q50": pinball_loss(y, q50, 0.5),
            "pinball_q90": pinball_loss(y, q90, 0.9),
            "coverage_80": interval_coverage(y, q10, q90),
            "width_80": interval_width(q10, q90),
            "crossing_rate_raw": float(crossed[:, sl].mean()),
        }

    prob = pd.DataFrame([row(sl) for _, sl in _horizon_slices(y_true.shape[1])])
    return pd.concat([point.drop(columns=["smape", "mape_eps"]), prob, point[["smape", "mape_eps"]]], axis=1)


def r2_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² (coefficient of determination).

    Yüksek lag korelasyonu nedeniyle şişkin görünebilir; yorumda dikkat.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def r2_block_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Blok bootstrap ile R² örneklemi (ADR-018): bloklar yerine konarak yeniden örneklenir.

    Blok (ör. gün) içindeki zamansal ve haneler arası bağımlılık korunur. Her yeniden
    örneklem, blok başına yeterli istatistiklerin (n, Σy, Σy², Σe²) çekiliş sayılarıyla
    ağırlıklı toplamından hesaplanır; aynı `seed` ve aynı bloklar iki model için aynı
    yeniden örneklemleri verir, böylece R² farkının dağılımı örneklemlerin farkıdır.

    Returns:
        [n_boot] R² değerleri.
    """
    _, idx = np.unique(blocks, return_inverse=True)
    n_b = idx.max() + 1
    e2 = (y_true - y_pred) ** 2
    stats = np.stack([np.bincount(idx, weights=w, minlength=n_b)
                      for w in (np.ones_like(y_true), y_true, y_true ** 2, e2)])   # [4, B]
    counts = np.random.default_rng(seed).multinomial(n_b, np.full(n_b, 1 / n_b), size=n_boot)
    n, sy, syy, see = (counts @ stats.T).T                                        # [4, n_boot]
    return 1 - see / (syy - sy ** 2 / n)


def mape_filtered(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 0.1,
) -> float:
    """MAPE yalnızca |y_true| > eps olan satırlar üzerinde (%).

    net_load sıfıra yakın / negatif olabildiği için tam setten hesaplanan
    MAPE yanıltıcıdır; bu fonksiyon yalnızca anlamlı değer aralığını kullanır.
    """
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / np.abs(y_true[mask]))) * 100)


def regression_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "",
    mape_eps: float = 0.1,
) -> dict:
    """Tüm benchmark metriklerini tek sözlükte döner.

    Kullanım:
        rpt = regression_report(y_test, y_hat, label="LightGBM_B")
        pd.DataFrame([rpt])

    Metrikler:
        rmse, mae, r2, mape_eps (|y|>eps kümesinde), smape.

    Not:
        R² lag güçlü feature'lar nedeniyle yüksek çıkabilir; sızıntı
        kontrolü için Senaryo B (grid/solar hariç) birincil karşılaştırmadır.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    return {
        "model":     label,
        "n_test":    int(mask.sum()),
        "rmse":      round(rmse(yt, yp), 6),
        "mae":       round(mae(yt, yp), 6),
        "r2":        round(r2_score_manual(yt, yp), 6),
        "mape_eps":  round(mape_filtered(yt, yp, eps=mape_eps), 4),
        "smape":     round(smape(yt, yp), 4),
    }


def make_time_series_splits(n_samples: int, n_splits: int = 5):
    """TimeSeriesSplit nesnesi döner (sklearn sarmalayıcısı).

    Kullanım:
        tscv = make_time_series_splits(len(X_train), n_splits=5)
        cross_val_score(model, X_train, y_train, cv=tscv, scoring="neg_root_mean_squared_error")
    """
    from sklearn.model_selection import TimeSeriesSplit
    return TimeSeriesSplit(n_splits=n_splits)


def all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "",
) -> dict[str, float]:
    """Tüm nokta metriklerini tek sözlükte döner."""
    return {
        "label": label,
        "MAE"  : mae(y_true, y_pred),
        "RMSE" : rmse(y_true, y_pred),
        "MAPE" : mape(y_true, y_pred),
        "SMAPE": smape(y_true, y_pred),
    }


# ─────────────────────────────────────────────
# Tahmin karşılaştırma testi
# ─────────────────────────────────────────────

def diebold_mariano(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    h: int = 1,
    power: int = 2,
) -> dict:
    """Diebold-Mariano testi (Harvey-Leybourne-Newbold küçük örneklem düzeltmeli).

    İki tahmin serisinin doğruluk farkının istatistiksel anlamlılığını ölçer.
    Kayıp farkı d_t = |e1_t|^power − |e2_t|^power üzerinden; varyans, ufuk h için
    h−1 gecikmeli otokovaryanslarla (HAC) hesaplanır (Diebold & Mariano, 1995;
    Harvey ve ark., 1997).

    Not: Seriler zaman sıralı kabul edilir. Panel (25 hane) veride test seti
    ts_utc sıralı stack'tir; h=1'de HAC yalnız gamma_0 kullandığından bu
    varsayım sonucu etkilemez.

    Args:
        y_true:   Gerçek değerler.
        y_pred_1: Birinci modelin tahminleri.
        y_pred_2: İkinci modelin tahminleri.
        h:        Tahmin ufku (varyans gecikme sayısı h-1). 1-adım için 1.
        power:    Kayıp üssü (2 → kare hata / RMSE, 1 → mutlak hata / MAE).

    Returns:
        dict: dm_stat (negatif → model 1 daha iyi), p_value (çift yönlü,
        t_{n-1}), mean_loss_diff, n.
    """
    from scipy import stats

    y_true = np.asarray(y_true, dtype=float)
    e1 = np.abs(y_true - np.asarray(y_pred_1, dtype=float)) ** power
    e2 = np.abs(y_true - np.asarray(y_pred_2, dtype=float)) ** power
    mask = ~(np.isnan(e1) | np.isnan(e2))
    d = (e1 - e2)[mask]
    n = int(d.size)
    d_bar = float(np.mean(d))

    d_c = d - d_bar
    gamma = [float(np.dot(d_c, d_c)) / n]
    for k in range(1, h):
        gamma.append(float(np.dot(d_c[k:], d_c[:-k])) / n)
    var_d = (gamma[0] + 2.0 * sum(gamma[1:])) / n

    if var_d < 0:
        # h > 1'de dikdörtgen çekirdek sabit olmayan seride de negatif varyans verebilir;
        # ±∞ ve p = 0 üretmek yerine durur (R2 denetimi, Tur 4).
        raise ValueError(f"DM: negatif HAC varyansı (var_d={var_d:.3e}, h={h}, n={n})")
    if var_d == 0:
        # Kayıp farkı sabit: fark yoksa anlamsız, varsa sonsuz kanıt.
        dm = 0.0 if d_bar == 0 else float(np.sign(d_bar) * np.inf)
        p = 1.0 if d_bar == 0 else 0.0
    else:
        dm = d_bar / np.sqrt(var_d)
        # HLN küçük örneklem düzeltmesi
        dm *= float(np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))
        p = float(2 * stats.t.sf(abs(dm), df=n - 1))

    return {
        "dm_stat": float(dm),
        "p_value": float(p),
        "mean_loss_diff": d_bar,
        "n": n,
    }


def grouped_dm(
    frame: pd.DataFrame,
    pred_1: str,
    pred_2: str,
    by: str,
    h: int = 1,
    power: int = 2,
) -> dict:
    """Kaybı `by` grubunda (zaman damgası ya da gün) ortalayıp DM testi uygular (ADR-013 §5).

    25 hane aynı zaman damgasını paylaşır ve hataları ilişkilidir; hane satırlarını bağımsız
    saymak örneklemi şişirir. Bu yüzden önce her grubun ortalama kaybı alınır. groupby anahtarı
    sıraladığı için seri zaman sıralıdır.

    `diebold_mariano` değişmeden kullanılır: kayıp farkını |y − ŷ|^power'dan kurduğu için
    y = 0, ŷ = grubun ortalama kaybı (≥ 0) ve power = 1 verilir; böylece d_t = L̄1_t − L̄2_t olur.

    Args:
        frame:  `y`, `pred_1`, `pred_2` ve `by` sütunlarını taşıyan uzun tablo (tek ufuk).
        pred_1: Birinci modelin tahmin sütunu (dm_stat < 0 → model 1 daha iyi).
        pred_2: İkinci modelin tahmin sütunu.
        by:     Grup sütunu (ör. `target_utc` ya da UTC günü).
        h:      DM ufku (varyans gecikme sayısı h − 1).
        power:  Kayıp üssü (2 → kare, 1 → mutlak).

    Returns:
        `diebold_mariano` sözlüğü; `n` grup sayısıdır.
    """
    losses = pd.DataFrame({
        "loss_1": np.abs(frame["y"] - frame[pred_1]) ** power,
        "loss_2": np.abs(frame["y"] - frame[pred_2]) ** power,
    })
    # Ortak maske: iki model de aynı hane satırları üzerinden ortalanır (R2 denetimi, Tur 4).
    common = np.isfinite(losses).all(axis=1)
    mean_loss = losses[common].groupby(frame.loc[common, by]).mean()
    return diebold_mariano(
        np.zeros(len(mean_loss)), mean_loss["loss_1"].to_numpy(), mean_loss["loss_2"].to_numpy(),
        h=h, power=1,
    )


def holm_adjust(p_values) -> np.ndarray:
    """Holm (1979) adım adım düzeltilmiş p değerleri (bir aile içindeki testler için).

    En küçük p, test sayısı m ile çarpılır; ikinci en küçük m − 1 ile, ve böyle sürer.
    Düzeltilmiş değerler sıralamada azalmaz ve 1'de kesilir. Düzeltilmiş p < α → ret.
    """
    p = np.asarray(p_values, dtype=float)
    if not np.all((p >= 0) & (p <= 1)):
        # NaN, max() içinde önceki değeri korur ve sessizce anlamlılık atar (R2 denetimi, Tur 4).
        raise ValueError(f"Holm: geçersiz p değeri (NaN ya da [0, 1] dışı): {p}")
    m = p.size
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


# ─────────────────────────────────────────────
# Baseline modeller
# ─────────────────────────────────────────────

def persistence_forecast(series: pd.Series) -> pd.Series:
    """Persistence baseline: ŷ(t) = y(t-1).

    En basit baseline. Gerçek değerin bir adım öncesini tahmin olarak kullanır.

    Args:
        series: Zaman damgasına göre indekslenmiş hedef serisi.

    Returns:
        Bir adım ötelenmiş tahmin serisi (ilk değer NaN).
    """
    return series.shift(1)


def seasonal_naive_forecast(
    series: pd.Series,
    season_period: int = 672,
) -> pd.Series:
    """Seasonal Naive baseline: ŷ(t) = y(t - season_period).

    Yük tahmininde en zorlu rakip baseline'dır (aynı saat, geçen hafta).

    Args:
        series:        Zaman damgasına göre indekslenmiş hedef serisi.
        season_period: Mevsim uzunluğu (adım sayısı).
                       15 dakikalık frekansta varsayılan = 672 (7 gün × 96 adım/gün).

    Returns:
        season_period adım ötelenmiş tahmin serisi.
    """
    return series.shift(season_period)


def evaluate_baselines(
    series: pd.Series,
    season_period: int = 672,
    split_index: int | None = None,
) -> pd.DataFrame:
    """Persistence ve Seasonal Naive baseline metriklerini hesaplar.

    Args:
        series:       Tam zaman serisi (train + test birleşik).
        season_period: Mevsim uzunluğu (Seasonal Naive için).
        split_index:  Testen başladığı indeks (None ise son %15 alınır).

    Returns:
        Her baseline için metrik satırları içeren DataFrame.
    """
    if split_index is None:
        split_index = int(len(series) * 0.85)

    y_test = series.iloc[split_index:].values

    # Persistence
    persist_pred = persistence_forecast(series).iloc[split_index:].values
    mask_p = ~np.isnan(persist_pred) & ~np.isnan(y_test)

    # Seasonal Naive
    snaive_pred = seasonal_naive_forecast(series, season_period).iloc[split_index:].values
    mask_s = ~np.isnan(snaive_pred) & ~np.isnan(y_test)

    rows = [
        all_metrics(y_test[mask_p], persist_pred[mask_p], label="Persistence"),
        all_metrics(y_test[mask_s], snaive_pred[mask_s], label="Seasonal Naive"),
    ]
    return pd.DataFrame(rows).set_index("label")
