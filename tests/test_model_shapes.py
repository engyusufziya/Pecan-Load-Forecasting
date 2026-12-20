"""Model shape testleri — sentetik tensörle forward/backward (her model değişikliğinde zorunlu şekil doğrulaması).

Korunan sözleşmeler:
    1. Girdi `create_windows` çıktısıyla uyumlu: [batch, lookback, features], lookback=96, horizon=4 (ADR-013)
    2. Her bileşenin çıktı şekli docstring'deki sözleşmeye uyar
    3. batch=1 kenar durumu çalışır, çıktıda NaN yok, backward gradyan üretir
    4. quantile_loss skaler ve ≥ 0
    5. VSN ağırlıkları [batch, seq, n_vars] ve softmax; hibritte n_vars = n_features + 1 (ADR-004 notu)

Düzeltilen hata (2026-11-21): TFT, VSN'e `input_proj` sonrası karışmış [*, d_model] vektörü
`n_vars=n_features` ile dilimliyordu (RuntimeError). Artık her özniteliğin ayrı gömmesi var.
"""

from __future__ import annotations

import pytest
import torch

from pecan_forecasting.models.cnn import Conv1dBlock, LocalCNNExtractor
from pecan_forecasting.models.hybrid import CNNTFTHybrid, quantile_loss
from pecan_forecasting.models.tft import (
    GLU,
    GatedResidualNetwork,
    TemporalFusionTransformer,
    VariableSelectionNetwork,
)
from pecan_forecasting.trainer import set_seed

LOOKBACK = 96
HORIZON = 4
QUANTILES = [0.1, 0.5, 0.9]
N_FEATURES = 8


@pytest.fixture(autouse=True)
def _seed() -> None:
    set_seed(42)


def _window(batch: int, n_features: int = N_FEATURES) -> torch.Tensor:
    return torch.randn(batch, LOOKBACK, n_features)


def _assert_finite_and_backprop(model: torch.nn.Module, out: torch.Tensor) -> None:
    assert not torch.isnan(out).any()
    out.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


# ─────────────────────────────────────────────
# CNN
# ─────────────────────────────────────────────

class TestConv1dBlock:
    @pytest.mark.parametrize("pool, expected_len", [(True, LOOKBACK // 2), (False, LOOKBACK)])
    def test_output_shape(self, pool, expected_len):
        block = Conv1dBlock(N_FEATURES, 16, pool=pool)
        out = block(torch.randn(2, N_FEATURES, LOOKBACK))  # channels-first
        assert out.shape == (2, 16, expected_len)

    def test_batch_one_finite_and_backprop(self):
        block = Conv1dBlock(N_FEATURES, 16)
        _assert_finite_and_backprop(block, block(torch.randn(1, N_FEATURES, LOOKBACK)))


class TestLocalCNNExtractor:
    @pytest.mark.parametrize("batch", [1, 4])
    def test_output_shape(self, batch):
        cnn = LocalCNNExtractor(n_features=N_FEATURES, out_dim=32)
        assert cnn(_window(batch)).shape == (batch, 32)

    def test_custom_channels(self):
        cnn = LocalCNNExtractor(n_features=N_FEATURES, cnn_channels=[8, 16], out_dim=12)
        assert cnn(_window(2)).shape == (2, 12)

    def test_finite_nonnegative_and_backprop(self):
        cnn = LocalCNNExtractor(n_features=N_FEATURES, out_dim=32)
        out = cnn(_window(2))
        assert (out >= 0).all()  # son katman ReLU
        _assert_finite_and_backprop(cnn, out)


# ─────────────────────────────────────────────
# TFT bileşenleri
# ─────────────────────────────────────────────

class TestGLU:
    @pytest.mark.parametrize("shape", [(3, 16), (2, LOOKBACK, 16)])
    def test_preserves_shape(self, shape):
        assert GLU(16)(torch.randn(*shape)).shape == shape


class TestGatedResidualNetwork:
    @pytest.mark.parametrize("in_dim, out_dim", [(16, 16), (16, 8)])
    def test_output_shape(self, in_dim, out_dim):
        grn = GatedResidualNetwork(in_dim, 32, out_dim)
        assert grn(torch.randn(2, LOOKBACK, in_dim)).shape == (2, LOOKBACK, out_dim)

    def test_context_changes_output(self):
        grn = GatedResidualNetwork(16, 32, 16, context_dim=4).eval()
        x = torch.randn(3, 16)
        with_ctx = grn(x, torch.randn(3, 4))
        assert with_ctx.shape == (3, 16)
        assert not torch.allclose(with_ctx, grn(x))

    def test_batch_one_finite_and_backprop(self):
        grn = GatedResidualNetwork(16, 32, 8)
        _assert_finite_and_backprop(grn, grn(torch.randn(1, 16)))


class TestVariableSelectionNetwork:
    INPUT_DIM, N_VARS, HIDDEN = 4, 3, 16

    def _vsn(self, context_dim: int | None = None) -> VariableSelectionNetwork:
        return VariableSelectionNetwork(self.INPUT_DIM, self.N_VARS, self.HIDDEN, context_dim=context_dim)

    @pytest.mark.parametrize("lead", [(5,), (2, LOOKBACK)])
    def test_output_and_weight_shapes(self, lead):
        combined, weights = self._vsn()(torch.randn(*lead, self.INPUT_DIM * self.N_VARS))
        assert combined.shape == (*lead, self.HIDDEN)
        assert weights.shape == (*lead, self.N_VARS)

    def test_weights_are_softmax(self):
        _, weights = self._vsn()(torch.randn(5, self.INPUT_DIM * self.N_VARS))
        assert (weights >= 0).all()
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(5))

    def test_with_context(self):
        combined, weights = self._vsn(context_dim=6)(
            torch.randn(5, self.INPUT_DIM * self.N_VARS), torch.randn(5, 6)
        )
        assert combined.shape == (5, self.HIDDEN)
        assert weights.shape == (5, self.N_VARS)

    def test_batch_one_finite_and_backprop(self):
        vsn = self._vsn()
        combined, _ = vsn(torch.randn(1, self.INPUT_DIM * self.N_VARS))
        _assert_finite_and_backprop(vsn, combined)


# ─────────────────────────────────────────────
# TFT ana model
# ─────────────────────────────────────────────

def _tft(n_features: int) -> TemporalFusionTransformer:
    return TemporalFusionTransformer(
        n_features=n_features, d_model=16, n_heads=2, n_lstm_layers=1,
        lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES,
    )


class TestTemporalFusionTransformer:
    @pytest.mark.parametrize("batch", [1, 3])
    def test_single_feature_output_shape(self, batch):
        out = _tft(1)(_window(batch, n_features=1))
        assert out.shape == (batch, HORIZON, len(QUANTILES))

    def test_single_feature_attention_weights_recorded(self):
        model = _tft(1)
        model(_window(2, n_features=1))
        assert model._attn_weights.shape == (2, LOOKBACK, LOOKBACK)  # başlar üzerinden ortalama

    def test_single_feature_finite_and_backprop(self):
        model = _tft(1)
        _assert_finite_and_backprop(model, model(_window(2, n_features=1)))

    @pytest.mark.parametrize("batch", [1, 3])
    def test_multi_feature_output_shape(self, batch):
        out = _tft(N_FEATURES)(_window(batch))
        assert out.shape == (batch, HORIZON, len(QUANTILES))

    def test_vsn_weights_one_per_feature(self):
        model = _tft(N_FEATURES)
        model(_window(2))
        assert model._vsn_weights.shape == (2, LOOKBACK, N_FEATURES)
        torch.testing.assert_close(model._vsn_weights.sum(dim=-1), torch.ones(2, LOOKBACK))


# ─────────────────────────────────────────────
# Hibrit model + kayıp
# ─────────────────────────────────────────────

def _hybrid() -> CNNTFTHybrid:
    return CNNTFTHybrid(
        n_features=N_FEATURES, cnn_channels=[8, 16], cnn_out_dim=16, d_model=16,
        n_heads=2, n_lstm_layers=1, lookback=LOOKBACK, horizon=HORIZON, quantiles=QUANTILES,
    )


class TestCNNTFTHybrid:
    def test_cnn_branch_shape(self):
        model = _hybrid()
        assert model.cnn_proj(model.cnn(_window(2))).shape == (2, 16)  # [batch, d_model]

    @pytest.mark.parametrize("batch", [1, 3])
    def test_output_shape(self, batch):
        assert _hybrid()(_window(batch)).shape == (batch, HORIZON, len(QUANTILES))

    def test_finite_backprop_and_attention(self):
        model = _hybrid()
        out = model(_window(2))
        assert model.attn_weights.shape == (2, LOOKBACK, LOOKBACK)
        _assert_finite_and_backprop(model, out)

    def test_vsn_weights_features_plus_cnn(self):
        model = _hybrid()
        model(_window(2))
        assert model.vsn_weights.shape == (2, LOOKBACK, N_FEATURES + 1)  # son sütun CNN
        torch.testing.assert_close(model.vsn_weights.sum(dim=-1), torch.ones(2, LOOKBACK))


class TestQuantileLoss:
    def test_scalar_and_nonnegative(self):
        loss = quantile_loss(torch.randn(3, HORIZON, len(QUANTILES)), torch.randn(3, HORIZON), QUANTILES)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_zero_when_all_quantiles_exact(self):
        y = torch.randn(3, HORIZON)
        y_pred = y.unsqueeze(-1).expand(-1, -1, len(QUANTILES))
        assert quantile_loss(y_pred, y, QUANTILES).item() == 0.0

    def test_known_pinball_value(self):
        # y=1, tahmin=0 → hata=+1 → kayıp q; ortalama (0.1+0.5+0.9)/3 = 0.5
        loss = quantile_loss(torch.zeros(1, HORIZON, 3), torch.ones(1, HORIZON), QUANTILES)
        assert loss.item() == pytest.approx(0.5)

    def test_backprop_to_predictions(self):
        y_pred = torch.randn(2, HORIZON, len(QUANTILES), requires_grad=True)
        quantile_loss(y_pred, torch.randn(2, HORIZON), QUANTILES).backward()
        assert y_pred.grad is not None and y_pred.grad.abs().sum() > 0
