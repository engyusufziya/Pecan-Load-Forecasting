"""Eğitim yardımcıları testleri — cihaz seçimi ve seed.

Korunan sözleşmeler:
    1. Cihaz önceliği cuda → mps → cpu
    2. Açıkça istenen cihaz yoksa sessizce başka cihaza düşülmez
    3. Seçilen cihazda forward pass çalışır
    4. set_seed aynı seed ile aynı sayıları üretir
"""

from __future__ import annotations

import pytest
import torch

from pecan_forecasting.trainer import get_device, set_seed


def _fake_availability(monkeypatch, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


class TestGetDevice:
    @pytest.mark.parametrize(
        "cuda, mps, expected",
        [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
    )
    def test_priority_cuda_then_mps_then_cpu(self, monkeypatch, cuda, mps, expected):
        _fake_availability(monkeypatch, cuda, mps)
        assert get_device().type == expected

    def test_explicit_cpu_is_honoured(self, monkeypatch):
        _fake_availability(monkeypatch, cuda=True, mps=True)
        assert get_device("cpu").type == "cpu"

    def test_unavailable_preference_raises(self, monkeypatch):
        _fake_availability(monkeypatch, cuda=False, mps=False)
        with pytest.raises(RuntimeError):
            get_device("mps")

    def test_unknown_preference_rejected(self):
        with pytest.raises(ValueError):
            get_device("gpu")

    def test_forward_pass_on_selected_device(self):
        device = get_device()
        layer = torch.nn.Linear(8, 4).to(device)
        out = layer(torch.randn(16, 8, device=device))
        assert out.shape == (16, 4)
        assert out.device.type == device.type


class TestSetSeed:
    def test_same_seed_same_numbers(self):
        set_seed(42)
        first = torch.randn(5)
        set_seed(42)
        assert torch.equal(first, torch.randn(5))
