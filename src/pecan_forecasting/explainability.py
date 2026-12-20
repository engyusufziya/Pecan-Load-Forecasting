"""Model açıklanabilirliği (XAI).

ADR-005 sırasına göre:
    1. TFT native VSN Variable Importance   — ücretsiz, güvenilir
    2. Attention weight heatmap             — zaman adımı bazlı yorum
    3. SHAP GradientExplainer               — global feature importance
    4. SHAP Waterfall / Force plots         — lokal tez figürleri

Kullanım:
    model = CNNTFTHybrid(...)
    # ... eğitim ...

    # 1. VSN importance (son anahtar `cnn_local`: CNN özelliğinin payı)
    imp = vsn_variable_importance(model, feature_names, x_sample)

    # 2. Attention heatmap
    fig = plot_attention_heatmap(model, x_sample, feature_names)

    # 3-4. SHAP (Colab ortamında, shap kurulu ise)
    explainer, shap_vals = compute_shap_values(model, X_background, X_test)
    plot_shap_summary(shap_vals, feature_names)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

if TYPE_CHECKING:
    from pecan_forecasting.models.hybrid import CNNTFTHybrid

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DPI       = 300   # tez baskı şartı; scripts/replot_figures.py doğrulamada geçici olarak değiştirir


# ─────────────────────────────────────────────
# 1. TFT Native VSN Variable Importance
# ─────────────────────────────────────────────

def vsn_variable_importance(
    model: "CNNTFTHybrid",
    feature_names: list[str],
    x_sample: torch.Tensor,
    device: str = "cpu",
) -> dict[str, float]:
    """VSN softmax ağırlıklarından değişken önem skorlarını çıkarır.

    Ağırlıklar [batch, seq, n_vars] şeklindedir; önem, batch ve zaman adımları üzerinden ortalamadır.
    Hibritte n_vars = n_features + 1 ve son sütun CNN özelliğidir (ADR-004 notu); payı
    `cnn_local` adıyla raporlanır.

    Args:
        model:         Eğitilmiş CNNTFTHybrid modeli.
        feature_names: Özellik isim listesi (n_features uzunluğunda).
        x_sample:      Örnek girdi tensörü [batch, lookback, n_features].
        device:        Hesaplama cihazı.

    Returns:
        Özellik ismi (+ `cnn_local`) → ortalama önem skoru sözlüğü (toplamı 1.0; her satır softmax).
    """
    model.eval()
    x_sample = x_sample.to(device)

    # VSN ağırlıklarını forward hook ile çek
    vsn_weights: list[torch.Tensor] = []

    def hook(module, inp, out):
        if isinstance(out, tuple):
            _, weights = out
            vsn_weights.append(weights.detach().cpu())

    handle = model.tft.vsn.register_forward_hook(hook)

    with torch.no_grad():
        model(x_sample)

    handle.remove()

    if not vsn_weights:
        raise RuntimeError("VSN forward hook boş döndü; model mimarisi kontrol edilmeli.")

    weights = vsn_weights[0]                                        # [batch, seq, n_vars]
    weights_mean = weights.reshape(-1, weights.shape[-1]).mean(dim=0)  # [n_vars]

    names = list(feature_names)
    if len(weights_mean) == len(names) + 1:
        names.append("cnn_local")
    if len(weights_mean) != len(names):
        raise ValueError(f"VSN {len(weights_mean)} değişken veriyor, {len(names)} isim verildi.")

    return dict(zip(names, weights_mean.numpy().tolist()))


def vsn_feature_ranks(vsn: pd.DataFrame) -> pd.DataFrame:
    """VSN tablosundan yalnız öznitelikler arası sıra (`cnn_local` hariç, 1…F).

    Sıra dosyadaki satır düzeninden değil kayıtlı `rank` kolonundan gelir (R3/R8 denetimi,
    Tur 4); tablo karıştırılmış okunsa da sonuç aynıdır.

    Returns:
        `feature`, `vsn_rank` kolonları; `vsn_rank` artan sırada.
    """
    feat = vsn[vsn["kind"] == "feature"].sort_values("rank", kind="stable", ignore_index=True)
    return pd.DataFrame({"feature": feat["feature"], "vsn_rank": np.arange(1, len(feat) + 1)})


# VSN figürü renkleri: dataviz referans paleti, açık yüzey (validate_palette.js: tüm denetimler geçti)
FEATURE_COLOR = "#2a78d6"   # öznitelik çubukları (kategorik slot 1)
CNN_COLOR     = "#eb6834"   # cnn_local vurgusu (kategorik slot 2)
INK_PRIMARY   = "#0b0b0b"   # öznitelik adları, değer etiketleri
INK_SECONDARY = "#52514e"   # eksen yazısı, p10–p90 ve eşit pay çizgileri
GRID_COLOR    = "#e1e0d9"
AXIS_COLOR    = "#c3c2b7"


def _comma(value: float, digits: int) -> str:
    """Türkçe ondalık virgül (tez metniyle aynı yazım)."""
    return f"{value:.{digits}f}".replace(".", ",")


def plot_vsn_importance(
    importance: dict[str, float],
    spread: dict[str, tuple[float, float]] | None = None,
    subtitle: str | None = None,
    n_label: int = 5,
    save: bool = True,
    filename: str = "vsn_importance.png",
    title: str = "CNN-TFT — VSN değişken önemi",
    xlabel: str = "Ortalama VSN ağırlığı (pencere ve zaman adımı ortalaması)",
    uniform_line: bool = True,
) -> plt.Figure:
    """VSN değişken önemlerini sıralı yatay çubuklarla çizer; en önemli en üstte.

    `cnn_local` (CNN dalının payı) ayrı renktedir. Kesikli çizgi eşit paydır (1 / n_vars): ağırlık
    bunun üstündeyse değişken ortalamadan fazla seçilmiştir. `spread` verilirse her çubuğa
    pencereler arası p10–p90 çizilir. Değer etiketi en önemli `n_label` özniteliğe (ADR-013 §7a
    top-5) ve `cnn_local`'a yazılır; diğer değerler eksenden ve CSV'den okunur.
    """
    names = sorted(importance, key=lambda n: importance[n])   # barh alttan çizer → en önemli üstte
    scores = np.array([importance[n] for n in names])
    is_cnn = np.array([n == "cnn_local" for n in names])
    y = np.arange(len(names))
    uniform = 1 / len(names)

    fig, ax = plt.subplots(figsize=(7, max(4, len(names) * 0.2)))
    ax.barh(y, scores, height=0.6, color=[CNN_COLOR if c else FEATURE_COLOR for c in is_cnn], zorder=2)
    ends = scores
    if spread is not None:
        lo = np.array([spread[n][0] for n in names])
        hi = np.array([spread[n][1] for n in names])
        ax.hlines(y, lo, hi, color=INK_SECONDARY, linewidth=1, zorder=3)
        ends = np.maximum(scores, hi)
    if uniform_line:   # eşit pay yalnız toplamı 1 olan ağırlıklarda anlamlı (VSN)
        ax.axvline(uniform, color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=3)

    top = [i for i in np.argsort(-scores) if not is_cnn[i]][:n_label]
    pad = 0.01 * ends.max()
    for i in [*top, *np.flatnonzero(is_cnn)]:
        ax.text(ends[i] + pad, y[i], _comma(scores[i], 3), va="center", fontsize=7, color=INK_PRIMARY)

    ax.set_yticks(y, names)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlim(0, ends.max() * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
    ax.tick_params(axis="y", length=0, labelsize=7, labelcolor=INK_PRIMARY)
    ax.tick_params(axis="x", length=0, labelsize=7, labelcolor=INK_SECONDARY)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
    ax.set_xlabel(xlabel, fontsize=8, color=INK_SECONDARY)
    ax.set_title(
        title + (f"\n{subtitle}" if subtitle else ""),
        loc="left", fontsize=9, color=INK_PRIMARY,
    )

    handles = [Patch(color=FEATURE_COLOR, label="Öznitelik")]
    if is_cnn.any():
        handles.append(Patch(color=CNN_COLOR, label="CNN dalı (cnn_local)"))
    if uniform_line:
        handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=1, linestyle="--",
                              label=f"Eşit pay 1/{len(names)} ≈ {_comma(uniform, 4)}"))
    if spread is not None:
        handles.insert(2, Line2D([], [], color=INK_SECONDARY, linewidth=1, label="p10–p90 (pencereler arası)"))
    if len(handles) > 1:   # tek seride lejant yok; başlık seriyi adlandırır
        ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI)
    return fig


# ─────────────────────────────────────────────
# 2. Attention Weight Heatmap
# ─────────────────────────────────────────────

def plot_attention_heatmap(
    model: "CNNTFTHybrid",
    x_sample: torch.Tensor,
    feature_names: list[str] | None = None,
    device: str = "cpu",
    save: bool = True,
    filename: str = "attention_heatmap.png",
) -> plt.Figure:
    """Son forward geçişinin attention ağırlıklarını heatmap olarak çizer.

    Args:
        model:    Eğitilmiş model (forward çağrısı yapılmış olmalı veya burada yapılır).
        x_sample: [1, lookback, n_features] şeklinde tek örnek tensörü.
        device:   Hesaplama cihazı.

    Returns:
        Matplotlib Figure.
    """
    model.eval()
    x_sample = x_sample.to(device)
    with torch.no_grad():
        model(x_sample)

    attn = model.attn_weights  # [1, n_heads, seq, seq] veya [1, seq, seq]
    if attn is None:
        raise RuntimeError("Attention ağırlıkları bulunamadı. Önce model.forward() çalıştırın.")

    if attn.dim() == 4:
        attn = attn.mean(dim=1)  # Baş ortalaması → [1, seq, seq]

    attn_np = attn.squeeze(0).cpu().numpy()  # [seq, seq]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn_np, cmap="viridis", aspect="auto")
    ax.set_title("Multi-Head Attention Ağırlıkları\n(Satır: sorgu adımı, Sütun: anahtar adımı)")
    ax.set_xlabel("Anahtar (Key) Zaman Adımı")
    ax.set_ylabel("Sorgu (Query) Zaman Adımı")
    fig.colorbar(im, ax=ax, label="Ağırlık")
    fig.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI)
    return fig


@torch.no_grad()
def last_query_attention(model: "CNNTFTHybrid", x: torch.Tensor, device: str = "cpu") -> np.ndarray:
    """Son zaman adımı sorgusunun anahtarlar üzerindeki attention ağırlığı, [batch, lookback].

    Tahmin yalnız son adımın çıkışından üretilir (`tft.py`: `dec_out[:, -1]`); diğer sorgu
    satırları tahmine attention üzerinden girmez. `nn.MultiheadAttention` ağırlıkları baş
    ortalamalı döndürür ([batch, seq, seq]); 4B gelirse burada ortalanır. Sütun j, pencerenin
    j'inci satırıdır; çapa satırı (t0 + 1) son sütundur.
    """
    model.eval()
    model(x.to(device))
    attn = model.attn_weights
    if attn is None:
        raise RuntimeError("Attention ağırlıkları bulunamadı.")
    if attn.dim() == 4:
        attn = attn.mean(dim=1)
    return attn[:, -1, :].cpu().numpy()


SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # mavi 100→700


def plot_attention_profile(
    mean: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    by_hour: np.ndarray,
    subtitle: str = "",
    save: bool = True,
    filename: str = "attention_profile.png",
) -> plt.Figure:
    """(a) Geri adıma göre ortalama ağırlık + p10–p90; (b) yerel saat × geri adım ısı haritası.

    Girdiler pencere sırasıyla değil geri adım sırasıyla verilir: indeks k = çapadan k adım geri
    (k = 0 çapa satırı). `by_hour` [24, lookback].
    """
    from matplotlib.colors import LinearSegmentedColormap

    lookback = len(mean)
    k = np.arange(lookback)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 7.5), gridspec_kw={"height_ratios": [1, 1.25]}, constrained_layout=True
    )
    ax1.fill_between(k, p10, p90, color=SEQ_RAMP[0], linewidth=0, label="p10–p90 (pencereler arası)")
    ax1.plot(k, mean, color=FEATURE_COLOR, linewidth=2, label="ortalama")
    ax1.axhline(1 / lookback, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), label=f"eşit pay 1/{lookback}")
    ax1.set_xlim(0, lookback - 1)
    ax1.set_ylim(bottom=0)
    ax1.set_ylabel("Attention ağırlığı", color=INK_SECONDARY)
    ax1.set_title("(a) Son sorgunun ağırlığı, geri adıma göre", loc="left", fontsize=11)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    im = ax2.imshow(by_hour, aspect="auto", cmap=cmap, origin="lower",
                    extent=(-0.5, lookback - 0.5, -0.5, 23.5), interpolation="nearest")
    ax2.set_yticks(range(0, 24, 3))
    ax2.set_ylabel("Çapa saati (Austin yerel)", color=INK_SECONDARY)
    ax2.set_title("(b) Saate göre ortalama ağırlık", loc="left", fontsize=11)
    fig.colorbar(im, ax=ax2, label="Attention ağırlığı", shrink=0.9)

    for ax in (ax1, ax2):
        ax.set_xticks(range(0, lookback, 8))
        ax.set_xlabel("Çapadan geri adım (15 dk; 0 = çapa satırı t0+1, 95 = ≈ 1 gün önce)", color=INK_SECONDARY)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS_COLOR)
    ax1.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax1.set_axisbelow(True)
    if subtitle:
        fig.suptitle(subtitle, x=0.01, ha="left", fontsize=9, color=INK_SECONDARY)
    if save:
        fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI)
    return fig


# ─────────────────────────────────────────────
# 3-4. SHAP Entegrasyonu
# ─────────────────────────────────────────────

POS_COLOR = "#e34948"   # tahmini artıran atıf (ıraksak çiftin kırmızı ucu)
NEG_COLOR = FEATURE_COLOR   # tahmini azaltan atıf (mavi uç)


def plot_local_attribution(
    contrib: dict[str, float],
    base: float,
    pred: float,
    title: str,
    n_top: int = 10,
    save: bool = True,
    filename: str = "shap_local.png",
) -> plt.Figure:
    """Tek pencerenin öznitelik atıfları (kW): en büyük |katkı| `n_top` + "diğer N" satırı.

    Çubuk işareti tahmine yönü verir; renk yönü, etiket işareti ikinci kodlamadır.
    Toplam: base + Σ katkı ≈ pred (beklenen gradyanların yaklaşık tamlığı).
    """
    items = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top, rest = items[:n_top], items[n_top:]
    labels = [k for k, _ in top] + ([f"diğer {len(rest)} öznitelik"] if rest else [])
    vals = np.array([v for _, v in top] + ([sum(v for _, v in rest)] if rest else []))
    y = np.arange(len(vals))[::-1]

    fig, ax = plt.subplots(figsize=(7, 0.32 * len(vals) + 1.4))
    ax.barh(y, vals, height=0.6, color=[POS_COLOR if v > 0 else NEG_COLOR for v in vals], zorder=2)
    span = np.abs(vals).max()
    for yi, v in zip(y, vals):
        ax.text(v + (0.02 if v >= 0 else -0.02) * span, yi, ("+" if v >= 0 else "−") + _comma(abs(v), 3),
                va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK_PRIMARY)
    ax.axvline(0, color=AXIS_COLOR, linewidth=1, zorder=1)
    ax.set_yticks(y, labels)
    ax.set_xlim(-span * 1.3, span * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
    ax.tick_params(axis="y", length=0, labelsize=7, labelcolor=INK_PRIMARY)
    ax.tick_params(axis="x", length=0, labelsize=7, labelcolor=INK_SECONDARY)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.set_xlabel("SHAP katkısı (kW; 96 adımın toplamı)", fontsize=8, color=INK_SECONDARY)
    # Tek pencerede beklenen gradyan toplamı tahminden örnekleme gürültüsü kadar sapar: ikisi ayrı yazılır
    ax.set_title(f"{title}\nbeklenen değer {_comma(base, 3)} + Σ katkı {_comma(vals.sum(), 3)} = "
                 f"{_comma(base + vals.sum(), 3)} kW; model tahmini {_comma(pred, 3)} kW",
                 loc="left", fontsize=8, color=INK_PRIMARY)
    ax.legend(handles=[Patch(color=POS_COLOR, label="tahmini artırır"),
                       Patch(color=NEG_COLOR, label="tahmini azaltır")],
              loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI)
    return fig


def plot_fidelity(
    table,
    source_label: str,
    subtitle: str = "",
    save: bool = True,
    filename: str = "fidelity.png",
) -> plt.Figure:
    """§7a sınaması: satır başına (havuz, h=1) rastgele 5'li ΔRMSE noktaları, ortalamaları ve top-5.

    `table` fidelity.csv'nin tek kaynaklı dilimidir (`kind`, `delta_pooled`, `delta_h1`).
    """
    rows = [("delta_pooled", "Havuz (h=1–4)"), ("delta_h1", "h=1")]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, (col, label) in enumerate(rows):
        y = len(rows) - 1 - i
        rnd = table.loc[table["kind"] == "random", col].to_numpy()
        top = float(table.loc[table["kind"] == "top5", col].iloc[0])
        ax.scatter(rnd, np.full(len(rnd), y), s=40, color=FEATURE_COLOR, edgecolor="white", linewidth=1,
                   zorder=3, label="Rastgele 5'li (10 çekim)" if i == 0 else None)
        ax.vlines(rnd.mean(), y - 0.25, y + 0.25, color=INK_SECONDARY, linewidth=1.5, linestyle="--",
                  zorder=2, label="Rastgele ortalama" if i == 0 else None)
        ax.scatter([top], [y], s=90, marker="D", color=CNN_COLOR, edgecolor="white", linewidth=1,
                   zorder=4, label=f"Top-5 ({source_label})" if i == 0 else None)
        ax.text(top, y + 0.3, _comma(top, 3), ha="center", fontsize=7, color=INK_PRIMARY)
        ax.text(rnd.mean(), y - 0.42, _comma(rnd.mean(), 3), ha="center", fontsize=7, color=INK_SECONDARY)
    ax.set_yticks(range(len(rows)), [label for _, label in rows][::-1])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(left=min(0.0, ax.get_xlim()[0]))
    ax.axvline(0, color=AXIS_COLOR, linewidth=1, zorder=1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
    ax.set_xlabel("RMSE artışı (kW; permütasyonlu − temel, sıralı q50)", fontsize=8, color=INK_SECONDARY)
    ax.tick_params(axis="y", length=0, labelsize=8, labelcolor=INK_PRIMARY)
    ax.tick_params(axis="x", length=0, labelsize=7, labelcolor=INK_SECONDARY)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.set_title(f"Sadakat sınaması (ADR-013 §7a) — {source_label} sıralaması"
                 + (f"\n{subtitle}" if subtitle else ""), loc="left", fontsize=9, color=INK_PRIMARY)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.32), ncol=3, frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / filename, dpi=FIG_DPI, bbox_inches="tight")
    return fig


SHAP_OUTPUTS = ["h1", "pooled"]   # q50'nin h=1 değeri ve dört ufkun ortalaması


class _Q50Outputs(torch.nn.Module):
    """[batch, H, Q] → [batch, 2]: q50 h=1 ve q50 ufuk ortalaması (SHAP'in açıkladığı çıkışlar)."""

    def __init__(self, model: torch.nn.Module, quantile_idx: int) -> None:
        super().__init__()
        self.model, self.q = model, quantile_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q50 = self.model(x)[..., self.q]
        return torch.stack([q50[:, 0], q50.mean(dim=1)], dim=1)


def compute_shap_values(
    model: "CNNTFTHybrid",
    X_background: torch.Tensor,
    X_test: torch.Tensor,
    device: str = "cpu",
    quantile_idx: int = 1,
    nsamples: int = 200,
    seed: int = 42,
) -> tuple:
    """SHAP GradientExplainer (beklenen gradyanlar) ile ölçekli q50 çıkışlarının atfı.

    Çıkışlar `SHAP_OUTPUTS` sırasıyla: h=1 ve dört ufkun ortalaması. Gradyan CNN dalının içinden
    de geçer; bu yüzden `cnn_local` ayrı bir değişken değildir, payı girdilere dağılır.

    Returns:
        (explainer, values) — values [n_test, lookback, n_features, 2], hedef ölçeğinde (z).
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP kurulu değil: pip install shap") from exc

    model.eval()
    wrapped = _Q50Outputs(model.to(device), quantile_idx).eval()
    explainer = shap.GradientExplainer(wrapped, X_background.to(device))
    values = explainer.shap_values(X_test.to(device), nsamples=nsamples, rseed=seed)
    if isinstance(values, list):   # eski sürümler çıkış başına liste döndürür
        values = np.stack(values, axis=-1)
    return explainer, np.asarray(values)


def shap_feature_importance(values: np.ndarray) -> np.ndarray:
    """Öznitelik başına ortalama |SHAP|: önce zaman adımları toplanır, sonra mutlak değer.

    Beklenen gradyan atfı toplanabilir olduğu için bir özniteliğin 96 adımlık toplamı o
    özniteliğin pencere düzeyindeki katkısıdır. values [n, seq, F, ...] → [F, ...].
    """
    return np.abs(values.sum(axis=1)).mean(axis=0)


def plot_shap_summary(
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    save: bool = True,
    filename: str = "shap_summary.png",
) -> None:
    """SHAP Summary (Beeswarm) plot — global feature importance."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP kurulu değil: pip install shap") from exc

    # shap_values: [n_test, lookback, n_features] → son zaman adımı alınır
    sv = shap_values[:, -1, :] if shap_values.ndim == 3 else shap_values

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        sv,
        X_test[:, -1, :] if X_test.ndim == 3 else X_test,
        feature_names=feature_names,
        show=False,
    )
    if save:
        plt.savefig(FIGURES_DIR / filename, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def plot_shap_waterfall(
    explainer,
    X_single: np.ndarray,
    feature_names: list[str],
    sample_idx: int = 0,
    save: bool = True,
    filename: str | None = None,
) -> None:
    """Tek bir tahmin için SHAP Waterfall plot (lokal açıklama)."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP kurulu değil: pip install shap") from exc

    sv = explainer(X_single)
    fname = filename or f"shap_waterfall_sample{sample_idx}.png"
    shap.waterfall_plot(sv[sample_idx], show=False)
    plt.savefig(FIGURES_DIR / fname, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
