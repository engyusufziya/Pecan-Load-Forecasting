#!/usr/bin/env python3
"""Tezdeki PNG figürlerini kaynak veriden yeniden çizer (≥ 300 dpi; içerik aynı, yalnız çözünürlük).

Çizim kodu kaynağından birebir taşınmıştır; değiştirilen tek şey kayıt dpi'ıdır.

Kaynaklar:
    nb 03 hücre 4–19   15min_clean.parquet (örneklemler satır sırasına bağlı → 15min_eda değil)
    nb 03 hücre 31–32  15min_eda.parquet
    nb 04 hücre 14–27  model_benchmark.csv, checkpoints/lgb_B.pkl; RF checkpoint'i yok → seed 42 ile
                       yeniden eğitilir (≈ 4 dk), önemler reports/tables/rf_feature_importance.csv'ye yazılır
                       ve sonraki koşular oradan okur
    B3 ısı haritası    15min_eda.parquet
    XAI-001…005        vsn_importance, attention_profile/by_hour, shap_importance, fidelity CSV'leri
    XAI-006            --run-dir (DL-001 best.pt + shap_values_test.npz; explain_shap_local.py)

XAI kısmı ayrı süreçte koşar: torch ile LightGBM aynı süreçte segfault verir (macOS libomp
çakışması).

    python scripts/replot_figures.py --run-dir "<Drive>/pecan/runs/DL-001"
    python scripts/replot_figures.py --legacy-dpi --out <dizin> --run-dir ...   # eski dpi; piksel karşılaştırması
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pecan_forecasting.data import DATA_PARQUET, FEATURE_SETS, chronological_split, load_eda_dataset  # noqa: E402
from pecan_forecasting.features import TOP_APPLIANCES, add_household_statics  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
CHECKPOINTS = ROOT / "checkpoints"
RF_IMPORTANCE = TABLES / "rf_feature_importance.csv"
RANDOM_STATE = 42
MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
LEGACY_DPI = {"nb": 150, "xai": 200, "heatmap": 300}   # ilk üretimdeki dpi'lar
# XAI-001/003 koşu çıktısındaki alt başlıklar (pencere sayısı CSV'de yok)
VSN_SUBTITLE = "DL-001 best.pt, val, 107.533 pencere; çubuk = ortalama"
ATTN_SUBTITLE = "DL-001 best.pt, val, 107.533 pencere; baş ortalamalı"
SHAP_SUBTITLE = "DL-001 best.pt, test 2.000 pencere, arka plan train 200; q50 ufuk ortalaması"

warnings.filterwarnings("ignore")


def notebook_style(dpi: int) -> None:
    """nb 03/04 kurulum hücresiyle aynı tema."""
    sns.set_theme(style="whitegrid", palette="colorblind", font_scale=1.1)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": dpi, "figure.facecolor": "white"})


def save(out: Path, name: str) -> None:
    plt.savefig(out / name, bbox_inches="tight")
    plt.close("all")
    print("[figür]", out / name)


# ─────────────────────────────────────────────
# nb 03 — EDA (hücre 4–19: 15min_clean sırası)
# ─────────────────────────────────────────────

def eda_clean_figures(out: Path) -> None:
    df_raw = pd.read_parquet(DATA_PARQUET / "15min_clean.parquet")
    df_raw["ts_utc"] = pd.to_datetime(df_raw["ts_utc"], utc=True)

    # Hücre 4: kolon eksiklik bantları
    miss = (df_raw.isna().mean() * 100).round(4).sort_values(ascending=False)

    def miss_band(m):
        if m < 5:   return "<5% (tam dolu)"
        if m < 50:  return "5-50% (kısmi)"
        if m < 95:  return "50-95% (yoğun eksik)"
        return ">=95% (neredeyse boş)"

    miss_df = pd.DataFrame({"eksiklik_pct": miss, "bant": miss.map(miss_band)})
    band_order = ["<5% (tam dolu)", "5-50% (kısmi)", "50-95% (yoğun eksik)", ">=95% (neredeyse boş)"]
    colors = ["#2166ac", "#74add1", "#f4a582", "#d6604d"]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax, band, color in zip(axes, band_order, colors):
        subset = miss_df[miss_df["bant"] == band]["eksiklik_pct"].sort_values()
        if len(subset) == 0:
            ax.set_visible(False)
            continue
        ax.barh(subset.index, subset.values, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{band}\n(n={len(subset)})", fontweight="bold", fontsize=10)
        ax.set_xlabel("Eksiklik %")
        ax.tick_params(axis="y", labelsize=7)
    plt.suptitle("Kolon Eksiklik Analizi — 15min_clean.parquet (94 kolon)", fontweight="bold", y=1.01)
    plt.tight_layout()
    save(out, "missingness_bands.png")

    # Hücre 11: solar segment (statikler yalnız train döneminden, ADR-011)
    df = add_household_statics(df_raw)
    df_clean = df[df["data_quality_flag"] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    labels = {0: "Solar yok (6 hane)", 1: "Solar var (19 hane)"}
    groups = [df_clean[df_clean["solar_owner"] == v]["net_load"].dropna().sample(
                  min(20000, (df_clean["solar_owner"] == v).sum()), random_state=42)
              for v in [0, 1]]
    axes[0].boxplot(groups, labels=[labels[0], labels[1]], patch_artist=True,
                    boxprops=dict(facecolor="#74add1"), medianprops=dict(color="red", linewidth=2))
    axes[0].set_title("net_load Dağılımı — Solar Segment", fontweight="bold")
    axes[0].set_ylabel("net_load (kW)")
    for so, color, lbl in [(0, "#d6604d", "Solar yok"), (1, "#4393c3", "Solar var")]:
        sub = df_clean[df_clean["solar_owner"] == so].set_index("ts_utc")["net_load"].resample("W").mean()
        axes[1].plot(sub.index, sub.values, color=color, label=lbl, linewidth=1.5)
    axes[1].set_title("Haftalık Ort. net_load — Segment Karşılaştırması", fontweight="bold")
    axes[1].set_ylabel("Ort. net_load (kW)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[1].legend()
    plt.tight_layout()
    save(out, "solar_segment_compare.png")

    # Hücre 13: net_load dağılımı
    from scipy import stats as sc_stats

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].hist(df_clean["net_load"].clip(-8, 15), bins=100, color="#4393c3", edgecolor="white", linewidth=0.4)
    axes[0].axvline(0, color="red", linestyle="--", alpha=0.7, label="Sıfır")
    axes[0].set_title("net_load Dağılımı (tüm haneler)", fontweight="bold")
    axes[0].set_xlabel("net_load (kW)")
    axes[0].legend(fontsize=9)
    for so, color, lbl in [(0, "#d6604d", "Solar yok"), (1, "#4393c3", "Solar var")]:
        sub = df_clean[df_clean["solar_owner"] == so]["net_load"].clip(-8, 15)
        axes[1].hist(sub, bins=80, alpha=0.6, color=color, label=lbl, edgecolor="none")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("net_load — Solar Segment Kırılımı", fontweight="bold")
    axes[1].set_xlabel("net_load (kW)")
    axes[1].legend(fontsize=9)
    sc_stats.probplot(df_clean["net_load"].dropna().sample(5000, random_state=42), dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q Plot (net_load, 5000 örnek)", fontweight="bold")
    plt.tight_layout()
    save(out, "net_load_distribution.png")

    # Hücre 15: mevsimsel profiller (UTC saat)
    df_clean = df_clean.copy()
    df_clean["hour"] = df_clean["ts_utc"].dt.hour
    df_clean["month"] = df_clean["ts_utc"].dt.month
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    hm = df_clean.groupby("hour")["net_load"].quantile([0.25, 0.5, 0.75]).unstack()
    axes[0, 0].plot(hm.index, hm[0.5], color="#2166ac", linewidth=2, label="Medyan")
    axes[0, 0].fill_between(hm.index, hm[0.25], hm[0.75], alpha=0.3, color="#2166ac", label="IQR")
    axes[0, 0].set_title("Saatlik Profil (UTC)", fontweight="bold")
    axes[0, 0].set_xlabel("Saat (UTC)"); axes[0, 0].set_ylabel("net_load (kW)")
    axes[0, 0].legend(fontsize=9)
    mm = df_clean.groupby("month")["net_load"].mean()
    axes[0, 1].bar(range(1, 13), mm.values, color="#d6604d", edgecolor="white")
    axes[0, 1].set_xticks(range(1, 13)); axes[0, 1].set_xticklabels(MONTHS, fontsize=9)
    axes[0, 1].set_title("Aylık Ort. net_load", fontweight="bold")
    axes[0, 1].set_ylabel("kW")
    pivot = df_clean.pivot_table(values="net_load", index="hour", columns="month", aggfunc="mean")
    pivot.columns = MONTHS
    sns.heatmap(pivot, cmap="RdYlBu_r", annot=True, fmt=".2f",
                linewidths=0.2, ax=axes[1, 0], cbar_kws={"label": "Ort. kW"}, annot_kws={"size": 7})
    axes[1, 0].set_title("Isı Haritası: Saat × Ay", fontweight="bold")
    monthly = df_clean.groupby("month").agg(net_load_mean=("net_load", "mean"),
                                            CDD_mean=("CDD", "mean"), HDD_mean=("HDD", "mean"))
    ax2 = axes[1, 1]
    ax2b = ax2.twinx()
    ax2.bar(monthly.index, monthly["net_load_mean"], color="#74add1", alpha=0.8, label="net_load")
    ax2b.plot(monthly.index, monthly["CDD_mean"], "r-o", linewidth=1.8, markersize=5, label="CDD")
    ax2b.plot(monthly.index, monthly["HDD_mean"], "b--s", linewidth=1.8, markersize=5, label="HDD")
    ax2.set_xticks(range(1, 13)); ax2.set_xticklabels(MONTHS, fontsize=9)
    ax2.set_title("net_load vs CDD/HDD (aylık)", fontweight="bold")
    ax2.set_ylabel("Ort. net_load (kW)"); ax2b.set_ylabel("CDD / HDD (°C)")
    lines1, lb1 = ax2.get_legend_handles_labels()
    lines2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lb1 + lb2, fontsize=8, loc="upper left")
    plt.tight_layout()
    save(out, "seasonal_profiles.png")

    # Hücre 17: 1 dk volatilite
    df_vol = df_clean.dropna(subset=["grid_1m_std"])
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, col in enumerate(["grid_1m_std", "grid_1m_range"]):
        df_vol[col].clip(upper=df_vol[col].quantile(0.99)).hist(
            bins=80, ax=axes[0, i], color="#4393c3", edgecolor="white")
        axes[0, i].set_title(f"{col} Dağılımı", fontweight="bold"); axes[0, i].set_xlabel(col)
    df_vol["n_minutes_observed"].value_counts().sort_index().plot.bar(ax=axes[0, 2], color="#d6604d", edgecolor="white")
    axes[0, 2].set_title("n_minutes_observed Dağılımı", fontweight="bold")
    axes[0, 2].tick_params(axis="x", rotation=45)
    smp = df_vol.sample(min(10000, len(df_vol)), random_state=42)
    axes[1, 0].scatter(smp["grid_1m_std"], smp["net_load"], alpha=0.15, s=6, color="#4393c3")
    axes[1, 0].set_title("grid_1m_std vs net_load", fontweight="bold")
    axes[1, 0].set_xlabel("grid_1m_std"); axes[1, 0].set_ylabel("net_load (kW)")
    axes[1, 1].scatter(smp["grid_1m_range"], smp["net_load"], alpha=0.15, s=6, color="#d6604d")
    axes[1, 1].set_title("grid_1m_range vs net_load", fontweight="bold")
    axes[1, 1].set_xlabel("grid_1m_range")
    mv = df_vol.groupby("month")["grid_1m_std"].median()
    axes[1, 2].bar(range(1, 13), mv.values, color="#74add1", edgecolor="white")
    axes[1, 2].set_title("Aylık Medyan grid_1m_std", fontweight="bold")
    axes[1, 2].set_xticks(range(1, 13))
    axes[1, 2].set_xticklabels(["O", "Ş", "M", "N", "M", "H", "T", "A", "E", "E", "K", "A"], fontsize=9)
    plt.tight_layout()
    save(out, "volatility_analysis.png")

    # Hücre 19: ACF / PACF (en çok temiz gözlemli 3 hane)
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    top3 = df[df["data_quality_flag"] == 0].groupby("dataid")["net_load"].count().nlargest(3).index.tolist()
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    for row, did in enumerate(top3):
        ts = (df[(df["dataid"] == did) & (df["data_quality_flag"] == 0)]
              .set_index("ts_utc")["net_load"].sort_index().dropna())
        plot_acf(ts, lags=192, ax=axes[row, 0], alpha=0.05, title=f"ACF — dataid={did} ({len(ts):,} gözlem)")
        plot_pacf(ts, lags=96, ax=axes[row, 1], alpha=0.05, method="ywm", title=f"PACF — dataid={did}")
        for ax in [axes[row, 0], axes[row, 1]]:
            ax.axvline(96, color="red", linestyle="--", alpha=0.6, label="96 (1 gün)")
            ax.axvline(192, color="orange", linestyle="--", alpha=0.5, label="192 (2 gün)")
            ax.legend(fontsize=8)
    plt.tight_layout()
    save(out, "acf_pacf.png")


# ─────────────────────────────────────────────
# nb 03 hücre 31–32 ve B3 ısı haritası — 15min_eda
# ─────────────────────────────────────────────

def eda_table_figures(out: Path) -> None:
    df = pd.read_parquet(DATA_PARQUET / "15min_eda.parquet")

    # Hücre 31: cihaz payı
    fig, ax = plt.subplots(figsize=(10, 5))
    appl_monthly = df[df["data_quality_flag"] == 0].groupby(["month"])[TOP_APPLIANCES].mean() * 0.25
    appl_monthly.index = MONTHS
    appl_monthly.plot.bar(stacked=True, ax=ax, colormap="tab20", edgecolor="white", linewidth=0.3)
    ax.set_title("Top-5 Cihaz Aylık Ort. Tüketim (kW)", fontweight="bold")
    ax.set_xlabel("Ay"); ax.set_ylabel("kW (ort. 15dk)")
    ax.legend(loc="upper right", fontsize=9)
    plt.xticks(rotation=0)
    plt.tight_layout()
    save(out, "appliance_share.png")

    # Hücre 32: korelasyon matrisi
    corr_cols = [
        "net_load", "lag_1", "lag_4", "lag_96", "lag_192", "roll_mean_4", "roll_std_4", "roll_mean_96",
        "grid_1m_std_lag_1", "grid_1m_range_lag_1", "temperature_2m", "CDD", "HDD", "CDD_roll_24h",
        "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "solar_owner", "solar_normalized_lag_1",
    ]
    corr_mat = df[[c for c in corr_cols if c in df.columns]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(corr_mat, mask=mask, cmap="RdBu_r", center=0, annot=True, fmt=".2f", linewidths=0.3, ax=ax,
                vmin=-1, vmax=1, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
    ax.set_title("Çekirdek + Türetilmiş Feature Korelasyon Matrisi (15min_eda)", fontweight="bold")
    plt.tight_layout()
    save(out, "correlation_core.png")


def heatmap_figure(out: Path, dpi: int) -> None:
    """B3: saat (yerel) × ay ortalama net yük; matplotlib varsayılan teması."""
    d = pd.read_parquet(DATA_PARQUET / "15min_eda.parquet", columns=["ts_utc", "net_load"]).dropna()
    local = pd.to_datetime(d["ts_utc"], utc=True).dt.tz_convert("America/Chicago")
    pivot = d.groupby([local.dt.hour, local.dt.month])["net_load"].mean().unstack()
    pivot.columns = MONTHS
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(pivot, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=pivot.min().min(), vmax=pivot.max().max()),
                annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.2, ax=ax,
                cbar_kws={"label": "Ort. net yük (kW)"})
    ax.set_xlabel("Ay")
    ax.set_ylabel("Saat (yerel, America/Chicago)")
    ax.set_title("Saat × Ay ortalama net yük (net_load = grid)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out / "heatmap_hour_month.png", dpi=dpi, bbox_inches="tight")
    plt.close("all")
    print("[figür]", out / "heatmap_hour_month.png")


# ─────────────────────────────────────────────
# nb 04 — baseline
# ─────────────────────────────────────────────

def rf_importance(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
                  feat_cols: list[str]) -> pd.Series:
    """nb 04 hücre 14'ün RF'si; önemler CSV'de varsa yeniden eğitilmez."""
    if RF_IMPORTANCE.exists():
        return pd.read_csv(RF_IMPORTANCE, index_col="feature")["importance"].rename_axis(None)
    from sklearn.ensemble import RandomForestRegressor

    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=200, max_depth=20, min_samples_leaf=50, n_jobs=-1,
                               random_state=RANDOM_STATE).fit(X_train, y_train)
    rmse = float(np.sqrt(np.mean((rf.predict(X_test) - y_test) ** 2)))
    print(f"[RF] {time.time() - t0:.0f} sn | test RMSE {rmse:.6f} (model_benchmark.csv: 0.529663)")
    fi = pd.Series(rf.feature_importances_, index=pd.Index(feat_cols, name="feature"), name="importance")
    fi.sort_values(ascending=False).to_csv(RF_IMPORTANCE)
    return fi.rename_axis(None)   # adsız indeks: nb'deki gibi y ekseni etiketi yok


def baseline_figures(out: Path) -> None:
    from reproduce_baseline import prepare_features

    benchmark = pd.read_csv(TABLES / "model_benchmark.csv")
    df = load_eda_dataset(drop_flag2=True)
    train_df, _, test_df = chronological_split(df)
    X_train_B, y_train, feat_cols_B, imputer_B = prepare_features(train_df, FEATURE_SETS["B_tight"])
    X_test_B, y_test, _, _ = prepare_features(test_df, FEATURE_SETS["B_tight"], fit_imputer=imputer_B)

    # Hücre 14
    fi_rf = rf_importance(X_train_B, y_train, X_test_B, y_test, feat_cols_B).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    fi_rf.head(15).plot.barh(ax=ax, color="#4393c3")
    ax.invert_yaxis()
    ax.set_title("Random Forest — Top-15 Feature Importance (Senaryo B)", fontweight="bold")
    plt.tight_layout()
    save(out, "rf_feature_importance.png")

    # Hücre 25
    bench_b = benchmark[benchmark["feature_set"] == "B_tight"].sort_values("rmse")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, color in zip(axes, ["rmse", "mae", "r2"], ["#d6604d", "#4393c3", "#74add1"]):
        bench_b.set_index("model")[metric].plot.barh(ax=ax, color=color, edgecolor="white")
        ax.invert_yaxis()
        ax.set_title(metric.upper(), fontweight="bold")
        ax.set_xlabel(metric)
    plt.suptitle("Model Karşılaştırması — Senaryo B (Feature Seti)", fontweight="bold", y=1.02)
    plt.tight_layout()
    save(out, "model_benchmark_B.png")

    # Hücre 26
    avb = benchmark[benchmark["model"].str.split("_").str[0].isin(["Ridge", "LightGBM", "CatBoost"])].copy()
    avb["base_model"] = avb["model"].str.rsplit("_", n=1).str[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot = avb.pivot_table(index="base_model", columns="feature_set", values="rmse", aggfunc="first")
    pivot.plot.bar(ax=ax, color=["#d6604d", "#4393c3"], edgecolor="white")
    ax.set_title("RMSE: Senaryo A (geniş) vs B (sıkı)\nA ile B arasındaki fark sızıntı büyüklüğünü gösterir",
                 fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("RMSE")
    ax.legend(["A_wide (grid_1m_mean+solar dahil)", "B_tight (birincil)"])
    plt.xticks(rotation=0)
    plt.tight_layout()
    save(out, "scenario_A_vs_B.png")

    # Hücre 27: en iyi B modeli (LightGBM_B) tahmin vs gerçek
    best = bench_b.iloc[0]["model"]
    if best != "LightGBM_B":
        raise ValueError(f"En iyi B modeli {best}; bu betik yalnız lgb_B.pkl checkpoint'ini çizer.")
    lgb_model = joblib.load(CHECKPOINTS / "lgb_B.pkl")
    y_best = lgb_model.predict(X_test_B, num_iteration=lgb_model.best_iteration)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(y_test[:2000], color="#2166ac", linewidth=0.7, label="Gerçek")
    ax.plot(y_best[:2000], color="#d6604d", linewidth=0.7, alpha=0.8, label=f"Tahmin ({best})")
    ax.set_title(f"Test Seti — İlk 2000 Gözlem | {best}", fontweight="bold")
    ax.set_xlabel("Adım (15dk)"); ax.set_ylabel("net_load (kW)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    save(out, "best_model_pred_vs_true.png")


# ─────────────────────────────────────────────
# XAI — kayıtlı tablolardan (yeniden hesaplama yok)
# ─────────────────────────────────────────────

def xai_figures(out: Path, dpi: int, run_dir: Path | None) -> None:
    import pecan_forecasting.explainability as xai   # torch yükler; LightGBM hesabından ayrı süreçte

    xai.FIG_DPI, xai.FIGURES_DIR = dpi, out
    vsn = pd.read_csv(TABLES / "vsn_importance.csv")
    xai.plot_vsn_importance(dict(zip(vsn["feature"], vsn["weight_mean"])),
                            spread=dict(zip(vsn["feature"], zip(vsn["p10"], vsn["p90"]))), subtitle=VSN_SUBTITLE)

    prof = pd.read_csv(TABLES / "attention_profile.csv")
    by_hour = pd.read_csv(TABLES / "attention_by_hour.csv", index_col="local_hour").to_numpy()
    xai.plot_attention_profile(prof["mean"].to_numpy(), prof["p10"].to_numpy(), prof["p90"].to_numpy(), by_hour,
                               subtitle=ATTN_SUBTITLE)

    shap = pd.read_csv(TABLES / "shap_importance.csv")
    xai.plot_vsn_importance(
        dict(zip(shap["feature"], shap["mean_abs_shap_kw"])),
        subtitle=SHAP_SUBTITLE,
        filename="shap_importance.png",
        title="CNN-TFT — ortalama |SHAP| (GradientExplainer)",
        xlabel="Ortalama |SHAP| (kW; pencere başına 96 adımın toplam atfı)",
        uniform_line=False,
    )
    plt.close("all")

    from fidelity import plot as plot_fidelity_csv

    for source in ["vsn", "shap"]:
        plot_fidelity_csv(TABLES / "fidelity.csv", source, "test")
    plt.close("all")

    if run_dir is None:
        print("[atlandı] shap_local_*.png: --run-dir verilmedi")
        return
    import explain_shap_local

    explain_shap_local.main(["--run-dir", str(run_dir)])
    plt.close("all")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=None, help="DL-001 koşu dizini (lokal SHAP figürleri için).")
    p.add_argument("--out", type=Path, default=FIGURES)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--legacy-dpi", action="store_true", help="İlk üretimdeki dpi'lar (piksel karşılaştırması için).")
    p.add_argument("--part", default="all", choices=["all", "tables", "xai"], help=argparse.SUPPRESS)
    args = p.parse_args()
    dpi = LEGACY_DPI if args.legacy_dpi else dict.fromkeys(LEGACY_DPI, args.dpi)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.part == "xai":
        xai_figures(args.out, dpi["xai"], args.run_dir)
        return
    with plt.rc_context():
        notebook_style(dpi["nb"])
        eda_clean_figures(args.out)
        eda_table_figures(args.out)
        baseline_figures(args.out)
    heatmap_figure(args.out, dpi["heatmap"])
    if args.part == "all":
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--part", "xai"], check=True)
    print(f"[bitti] {time.time() - t0:.0f} sn → {args.out}")


if __name__ == "__main__":
    main()
