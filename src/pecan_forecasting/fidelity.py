"""Sadakat sınaması (ADR-013 §7a): top-5 öznitelik permütasyonu ile rastgele 5'li permütasyon.

Ölçüt: modelin en önemli dediği 5 öznitelik permüte edildiğinde RMSE artışı, rastgele seçilen
5'li grupların (10 çekim) ortalama artışından büyük olmalıdır. Sıralama kaynağı (VSN, |SHAP|)
dışarıdan verilir; aynı kod iki kaynakla ayrı ayrı çağrılır.

Permütasyon panel çapındadır (kullanıcı kararı, 22 Kas): değerlendirilen pencerelerin kapsadığı
satırlar arasında, öznitelik başına bağımsız. Hane içi permütasyon hane sabiti öznitelikleri
(ör. `solar_capacity_proxy`, `dataid_enc`) hiç bozmazdı. Pencereler 2B tablodan kesildiği için
permütasyon pencere içindeki zaman düzenini de bozar; sınama "öznitelik bilgisini yok etmek"
anlamındadır.
"""

from __future__ import annotations

import numpy as np

from pecan_forecasting.metrics import rmse, sort_quantiles


def window_rows(anchors: np.ndarray, lookback: int) -> np.ndarray:
    """Pencerelerin girdi olarak okuduğu satırlar (a − lookback + 1 … a), sıralı ve tekil."""
    a = np.asarray(anchors)
    return np.unique((a[:, None] + np.arange(-lookback + 1, 1)).ravel())


def permute_columns(
    features: np.ndarray, rows: np.ndarray, cols, rng: np.random.Generator
) -> np.ndarray:
    """`cols` kolonlarını `rows` satırları arasında karıştırılmış bir kopya döndürür.

    Her kolon ayrı permütasyon alır; `rows` dışındaki satırlar ve öbür kolonlar değişmez.
    """
    out = features.copy()
    for c in cols:
        out[rows, c] = features[rng.permutation(rows), c]
    return out


def random_groups(n_features: int, k: int, n_draws: int, seed: int) -> list[np.ndarray]:
    """Tüm özniteliklerden (top-5 dahil) yerine koymadan k'lı gruplar, sıralı indeks."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n_features, size=k, replace=False)) for _ in range(n_draws)]


def q50_rmse(y: np.ndarray, q_raw: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    """Sıralı kuantillerin q50'si ile ufuk başına ve havuzlanmış RMSE (ADR-013 §4 ve not)."""
    q50 = sort_quantiles(q_raw)[..., list(quantiles).index(0.5)]
    out = {f"rmse_h{h + 1}": rmse(y[:, h], q50[:, h]) for h in range(y.shape[1])}
    out["rmse_pooled"] = rmse(y.ravel(), q50.ravel())
    return out


def fidelity_verdict(delta_top: float, delta_random: np.ndarray) -> dict[str, float]:
    """§7a ölçütü + betimsel: rastgele ortalama, std ve top-5'e eşit ya da üstü çekim sayısı."""
    delta_random = np.asarray(delta_random, dtype=float)
    return {
        "delta_top5": float(delta_top),
        "delta_random_mean": float(delta_random.mean()),
        "delta_random_std": float(delta_random.std(ddof=1)) if len(delta_random) > 1 else float("nan"),
        "n_random_ge_top5": int((delta_random >= delta_top).sum()),
        "passed": bool(delta_top > delta_random.mean()),
    }
