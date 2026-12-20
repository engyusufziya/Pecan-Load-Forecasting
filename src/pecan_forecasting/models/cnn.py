"""1D CNN tabanlı yerel özellik çıkarıcı.

Mimari:
    Conv1dBlock: Conv1d → BatchNorm1d → ReLU → (opsiyonel) MaxPool1d
    LocalCNNExtractor: N adet Conv1dBlock → Adaptive Average Pooling → Flatten

Çıktı boyutu: [batch, cnn_out_dim]
Bu boyut `hybrid.py` içindeki projeksiyon katmanı aracılığıyla d_model'e eşlenir.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Conv1dBlock(nn.Module):
    """Tek bir 1D konvolüsyon bloğu: Conv → BN → ReLU → (MaxPool)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        pool: bool = True,
        pool_size: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        ]
        if pool:
            layers.append(nn.MaxPool1d(pool_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LocalCNNExtractor(nn.Module):
    """Yerel dalgalanmaları (ani enerji artışları) yakalayan 1D CNN.

    Args:
        n_features:   Girdi özellik sayısı (kanal sayısı).
        cnn_channels: Her Conv1dBlock için kanal sayısı listesi.
                      Örn: [64, 128, 64] → 3 blok.
        kernel_size:  Konvolüsyon çekirdek boyutu.
        dropout:      Dropout oranı.
        out_dim:      Flatten sonrası projeksiyon boyutu (AdaptiveAvgPool ile sabit tutulur).
    """

    def __init__(
        self,
        n_features: int,
        cnn_channels: list[int] | None = None,
        kernel_size: int = 5,
        dropout: float = 0.1,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [64, 128, 64]

        blocks: list[nn.Module] = []
        in_ch = n_features
        for i, out_ch in enumerate(cnn_channels):
            pool = i < len(cnn_channels) - 1  # Son blokta pool yok
            blocks.append(
                Conv1dBlock(
                    in_ch, out_ch,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    pool=pool,
                    dropout=dropout,
                )
            )
            in_ch = out_ch

        self.conv_blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)  # [batch, channels, 1]
        self.flatten = nn.Flatten()           # [batch, channels]
        self.proj = nn.Linear(cnn_channels[-1], out_dim)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, lookback, n_features]

        Returns:
            cnn_feat: [batch, out_dim]
        """
        # Conv1d beklentisi: [batch, channels, seq_len]
        x = x.permute(0, 2, 1)
        x = self.conv_blocks(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.act(self.proj(x))
