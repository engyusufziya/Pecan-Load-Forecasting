"""Hibrit CNN-TFT mimarisi.

Akış:
    1. Girdi [batch, lookback, n_features]
    2. LocalCNNExtractor → yerel özellikler [batch, cnn_out_dim]
    3. nn.Linear projeksiyon → [batch, d_model] (boyut uyuşmazlığı çözümü)
    4. CNN özelliği zamana yayılıp VSN'e tek ek değişken olarak girer (n_vars = n_features + 1)
    5. Quantile çıktı [batch, horizon, n_quantiles]

ADR-004: CNN→TFT entegrasyon kararı (tez, Bölüm 7).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pecan_forecasting.models.cnn import LocalCNNExtractor
from pecan_forecasting.models.tft import TemporalFusionTransformer


class CNNTFTHybrid(nn.Module):
    """Hibrit CNN-TFT yük tahmini modeli.

    Args:
        n_features:    Girdi özellik sayısı.
        cnn_channels:  CNN blok kanal listesi.
        cnn_out_dim:   CNN çıktı boyutu (projeksiyon öncesi).
        d_model:       TFT dahili temsil boyutu.
        n_heads:       Multi-head attention baş sayısı.
        n_lstm_layers: TFT encoder LSTM katman sayısı.
        lookback:      Geri bakış penceresi.
        horizon:       Tahmin ufku.
        quantiles:     Quantile listesi [q10, q50, q90].
        dropout:       Dropout oranı (CNN ve TFT için aynı).
        kernel_size:   CNN konvolüsyon çekirdeği.
    """

    def __init__(
        self,
        n_features: int,
        cnn_channels: list[int] | None = None,
        cnn_out_dim: int = 128,
        d_model: int = 64,
        n_heads: int = 4,
        n_lstm_layers: int = 2,
        lookback: int = 96,
        horizon: int = 4,
        quantiles: list[float] | None = None,
        dropout: float = 0.1,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        if cnn_channels is None:
            cnn_channels = [64, 128, 64]

        self.cnn = LocalCNNExtractor(
            n_features=n_features,
            cnn_channels=cnn_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            out_dim=cnn_out_dim,
        )

        # ADR-004: Boyut uyuşmazlığını çözen projeksiyon katmanı
        self.cnn_proj = nn.Linear(cnn_out_dim, d_model)

        self.tft = TemporalFusionTransformer(
            n_features=n_features,
            d_model=d_model,
            n_heads=n_heads,
            n_lstm_layers=n_lstm_layers,
            lookback=lookback,
            horizon=horizon,
            quantiles=quantiles,
            dropout=dropout,
            n_extra_vars=1,  # CNN özelliği tek VSN değişkeni
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, lookback, n_features]

        Returns:
            out: [batch, horizon, n_quantiles]
        """
        batch, seq, _ = x.shape

        # CNN: yerel özellikler [batch, d_model]
        cnn_feat = self.cnn_proj(self.cnn(x))  # [batch, d_model]

        # CNN özelliğini zaman boyutuna yayarak VSN'e tek ek değişken olarak ver
        cnn_expanded = cnn_feat.unsqueeze(1).expand(-1, seq, -1)  # [batch, seq, d_model]

        return self.tft(x, extra=cnn_expanded)

    @property
    def attn_weights(self) -> torch.Tensor | None:
        """Son forward geçişinin attention ağırlıkları (XAI için)."""
        return self.tft._attn_weights

    @property
    def vsn_weights(self) -> torch.Tensor | None:
        """Son forward geçişinin VSN ağırlıkları [batch, seq, n_features + 1]; son sütun CNN (XAI için)."""
        return self.tft._vsn_weights


def quantile_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    quantiles: list[float] | None = None,
) -> torch.Tensor:
    """Çok-quantile pinball kaybı.

    Args:
        y_pred:    [batch, horizon, n_quantiles]
        y_true:    [batch, horizon]
        quantiles: Quantile listesi (y_pred'in son boyutuyla eşleşmeli).

    Returns:
        Skaler ortalama kayıp.
    """
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]

    y_true_exp = y_true.unsqueeze(-1)  # [batch, horizon, 1]
    errors = y_true_exp - y_pred        # [batch, horizon, n_quantiles]

    q = torch.tensor(quantiles, dtype=y_pred.dtype, device=y_pred.device)
    loss = torch.where(errors >= 0, q * errors, (q - 1) * errors)
    return loss.mean()
