"""explainability.vsn_variable_importance: ağırlık [batch, seq, n_vars] → değişken başına tek skor.

Düzeltilen hata (2026-11-22): `.mean(dim=0)` yalnız batch üzerinden ortalıyordu ([seq, n_vars]);
`[:n_features]` zaman adımlarını kesiyordu ve CNN sütunu (son değişken) düşüyordu.
Figür (XAI-001): `cnn_local` ayrı renkte, eşit pay çizgisi 1 / n_vars'ta.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # testte pencere açılmaz

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import same_color  # noqa: E402

from pecan_forecasting.explainability import (  # noqa: E402
    CNN_COLOR,
    compute_shap_values,
    last_query_attention,
    shap_feature_importance,
    plot_attention_profile,
    plot_fidelity,
    plot_vsn_importance,
    vsn_feature_ranks,
    vsn_variable_importance,
)
from pecan_forecasting.models.hybrid import CNNTFTHybrid  # noqa: E402
from pecan_forecasting.trainer import set_seed  # noqa: E402

LOOKBACK = 96
N_FEATURES = 8
NAMES = [f"f{i}" for i in range(N_FEATURES)]


@pytest.fixture
def model() -> CNNTFTHybrid:
    set_seed(42)
    return CNNTFTHybrid(
        n_features=N_FEATURES, cnn_channels=[8, 16], cnn_out_dim=16, d_model=16,
        n_heads=2, n_lstm_layers=1, lookback=LOOKBACK, horizon=4,
    )


def test_one_score_per_feature_plus_cnn(model):
    imp = vsn_variable_importance(model, NAMES, torch.randn(3, LOOKBACK, N_FEATURES))
    assert list(imp) == NAMES + ["cnn_local"]
    assert all(isinstance(v, float) for v in imp.values())
    assert sum(imp.values()) == pytest.approx(1.0, abs=1e-5)   # her satır softmax


def test_scores_average_over_batch_and_time(model):
    imp = vsn_variable_importance(model, NAMES, torch.randn(3, LOOKBACK, N_FEATURES))
    expected = model.vsn_weights.mean(dim=(0, 1))   # aynı forward geçişinin ağırlıkları
    torch.testing.assert_close(torch.tensor(list(imp.values())), expected)


def test_wrong_number_of_names_raises(model):
    with pytest.raises(ValueError, match="değişken"):
        vsn_variable_importance(model, NAMES[:-2], torch.randn(2, LOOKBACK, N_FEATURES))


def test_plot_marks_cnn_and_uniform_share():
    imp = {"f0": 0.5, "f1": 0.3, "cnn_local": 0.2}
    spread = {k: (0.5 * v, 1.5 * v) for k, v in imp.items()}
    fig = plot_vsn_importance(imp, spread=spread, save=False)
    ax = fig.axes[0]
    cnn_bar = next(p for p in ax.patches if p.get_width() == pytest.approx(0.2))
    assert same_color(cnn_bar.get_facecolor(), CNN_COLOR)
    assert any(np.allclose(line.get_xdata(), 1 / 3) for line in ax.lines)   # eşit pay 1/n_vars
    plt.close(fig)


def test_last_query_attention_is_last_row_and_sums_to_one(model):
    x = torch.randn(3, LOOKBACK, N_FEATURES)
    w = last_query_attention(model, x)
    assert w.shape == (3, LOOKBACK)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)
    full = model.attn_weights   # aynı forward geçişi; baş ortalamalı [B, seq, seq]
    np.testing.assert_allclose(w, full[:, -1, :].numpy())


def test_plot_attention_profile_shapes_and_uniform_line():
    lookback = 8
    mean = np.full(lookback, 1 / lookback)
    fig = plot_attention_profile(mean, mean * 0.5, mean * 1.5, np.ones((24, lookback)) / lookback, save=False)
    ax1, ax2 = fig.axes[:2]
    assert any(np.allclose(line.get_ydata(), 1 / lookback) for line in ax1.lines)
    assert ax2.images[0].get_array().shape == (24, lookback)
    plt.close(fig)


def test_compute_shap_values_shape_and_completeness(model):
    torch.manual_seed(0)
    bg, x = torch.randn(16, LOOKBACK, N_FEATURES), torch.randn(3, LOOKBACK, N_FEATURES)
    _, values = compute_shap_values(model, bg, x, nsamples=400)
    assert values.shape == (3, LOOKBACK, N_FEATURES, 2)
    # Beklenen gradyanlar yaklaşık tamdır: Σ SHAP ≈ f(x) − E[f(bg)] (örnekleme gürültüsüyle)
    with torch.no_grad():
        q50 = lambda t: model(t)[..., 1]  # noqa: E731
        f_x = torch.stack([q50(x)[:, 0], q50(x).mean(1)], 1).numpy()
        f_bg = torch.stack([q50(bg)[:, 0], q50(bg).mean(1)], 1).numpy().mean(0)
    total = values.sum(axis=(1, 2))
    assert np.corrcoef(total.ravel(), (f_x - f_bg).ravel())[0, 1] > 0.9


def test_plot_fidelity_marks_top5_and_random_mean():
    import pandas as pd

    table = pd.DataFrame({
        "kind": ["baseline", "top5"] + ["random"] * 3,
        "delta_pooled": [0.0, 1.0, 0.1, 0.2, 0.3],
        "delta_h1": [0.0, 1.5, 0.0, 0.1, 0.5],
    })
    fig = plot_fidelity(table, "VSN", save=False)
    ax = fig.axes[0]
    xs = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections if hasattr(c, "get_offsets")])
    assert {1.0, 1.5} <= set(np.round(xs, 6))
    texts = {t.get_text() for t in ax.texts}
    assert {"0,200", "0,200", "1,000"} <= texts   # havuz rastgele ortalaması ve top-5
    plt.close(fig)


def test_plot_local_attribution_folds_rest_and_colors_by_sign():
    from pecan_forecasting.explainability import NEG_COLOR, POS_COLOR, plot_local_attribution

    contrib = {"a": 0.5, "b": -0.3, "c": 0.01, "d": -0.02}
    fig = plot_local_attribution(contrib, base=1.0, pred=1.2, title="t", n_top=2, save=False)
    ax = fig.axes[0]
    widths = sorted(round(p.get_width(), 6) for p in ax.patches[:3])
    assert widths == [-0.3, -0.01, 0.5]   # "diğer 2" = 0.01 − 0.02
    red = [p for p in ax.patches[:3] if same_color(p.get_facecolor(), POS_COLOR)]
    assert len(red) == 1 and same_color(ax.patches[1].get_facecolor(), NEG_COLOR)
    assert "diğer 2 öznitelik" in [t.get_text() for t in ax.get_yticklabels()]
    plt.close(fig)


def test_shap_feature_importance_sums_time_before_abs():
    v = np.zeros((2, 3, 2, 1))
    v[0, :, 0, 0] = [1.0, -1.0, 0.5]   # zaman toplamı 0.5
    v[1, :, 0, 0] = [-2.0, 0.0, 0.0]   # zaman toplamı −2
    v[:, 0, 1, 0] = 1.0
    imp = shap_feature_importance(v)
    assert imp.shape == (2, 1)
    np.testing.assert_allclose(imp[:, 0], [1.25, 1.0])


def test_vsn_feature_ranks_follow_rank_column_not_row_order():
    """R3/R8 (Tur 4): karıştırılmış VSN tablosu aynı sırayı verir; `cnn_local` dışarıda, 1…F."""
    vsn = pd.DataFrame({
        "feature": ["lag_1", "grid_1m_range_lag_1", "cnn_local", "solar_normalized_lag_1"],
        "weight_mean": [0.24, 0.09, 0.05, 0.04],
        "rank": [1, 2, 3, 4],
        "kind": ["feature", "feature", "cnn", "feature"],
    })
    expected = pd.DataFrame({
        "feature": ["lag_1", "grid_1m_range_lag_1", "solar_normalized_lag_1"],
        "vsn_rank": [1, 2, 3],
    })
    shuffled = vsn.sample(frac=1, random_state=3).reset_index(drop=True)
    assert shuffled["feature"].tolist() != vsn["feature"].tolist()
    pd.testing.assert_frame_equal(vsn_feature_ranks(vsn), expected)
    pd.testing.assert_frame_equal(vsn_feature_ranks(shuffled), expected)
