# Reproducibility Paketi

> **Rol (2026-07-04):** Bu dosya yalnızca **seed, ortam ve adlandırma kurallarını** tutar.
> Koşu kayıtları (run-level metrikler, config, süre) tek kaynakta: **`experiments/experiment_log.md`** (SSoT).

---

## Sabit Seed Değerleri

| Kütüphane | Seed | Kod konumu |
|-----------|------|-----------|
| Python `random` | 42 | `trainer.py::set_seed()` |
| NumPy | 42 | `trainer.py::set_seed()` |
| PyTorch CPU | 42 | `trainer.py::set_seed()` |
| PyTorch CUDA | 42 | `trainer.py::set_seed()` |
| CuDNN deterministic | True | `trainer.py::set_seed()` |

---

## Koşu Kaydı

Koşu kayıtları buradan taşındı → **`experiments/experiment_log.md`** (tek yetkili kaynak). W&B run ID'leri de deney logunun ilgili satırına işlenir.

---

## Model Dosyaları ve Adlandırma

**CNN-TFT (DL-001, donduruldu).** Her koşu kendi klasörüne yazar: `runs/<RUN_ID>/` (Drive; `scripts/train_hybrid.py --out-dir`). Dosya adları sabittir, epoch ya da metrik adda taşınmaz; bunlar checkpoint içinde ve deney kaydındadır.

| Dosya | İçerik |
|-------|--------|
| `best.pt` | Val kaybı en iyi epoch (DL-001: 0 tabanlı epoch 5); `model_state`, `epoch`, `val`, `config` |
| `last.pt` | Sürdürme için son durum (`--resume`) |
| `preprocess.joblib` | `imputer`, `feature_scaler`, `target_scaler`, `feature_names` (45, B_tight); yalnız train'e fit (ADR-009) |
| `metrics_<UTC zaman damgası>.json` | Epoch geçmişi ve val metrikleri |

Dondurulan SHA256 değerleri (`scripts/fidelity.py::FROZEN_SHA256`; tam kayıt `experiment_log.md` DL-001 notu):

```
2578b074df2ff8c32bc16ca352bd1bb2a5bda16f02e0d28b1057367fd0491296  best.pt
3211bc30e055015bf682678fcf8c2bf63ce70841068ee32a1a3eaeaacc2805d7  preprocess.joblib
```

`scripts/explain_attention.py`, `explain_shap.py`, `explain_shap_local.py` ve `fidelity.py` bu değerleri kendisi denetler. `evaluate_hybrid.py` ve `explain_vsn.py` denetlemez; EVAL-003 ve XAI-001 öncesinde değerler `shasum -a 256 -c` ile elle doğrulandı.

**Baseline'lar (`checkpoints/`):** `lgb_B.pkl`, `xgb_B.ubj`, `catboost_B.cbm` (BASE-018/019), `lgb_direct_h{1..4}.pkl` (BASE-024). `scaler_train.pkl` ve `scaler_net_load.pkl` Bitirme 1 baseline akışına aittir (`features.py::fit_and_save_scaler`); CNN-TFT bunları kullanmaz.

---

## Ortam

`pip freeze` dökümü alınmadı; gerçekleşen sürümler deney kaydının ortam sütunundadır. Paket listeleri: `requirements_colab.txt`, `requirements_local.txt`.

| Kullanım | Ortam |
|----------|-------|
| DL-001 eğitimi | Colab T4, Python 3.13.16, torch 2.14.1+cu130, scikit-learn 1.6.1 |
| Yerel çıkarım, XAI, değerlendirme | Apple M4 CPU, Python 3.13.10, torch 2.11.0, scikit-learn 1.8.0, shap 0.48.0 |

`preprocess.joblib` 1.6.1 ile kaydedilip 1.8.0 ile açılıyor (`InconsistentVersionWarning`). Dönüşümün aynı kaldığı, ham q50 RMSE'nin eğitim val'iyle birebir eşleşmesiyle doğrulandı (EVAL-001).

---

## Yeniden Üretim Komutları (yalnız çıkarım; yeniden eğitim yok)

`<DL-001>` = Drive `runs/DL-001/` klasörünün yerel kopyası. `evaluate_hybrid.py` ve `evaluate_baselines.py` test bölümü için `--confirm-test` ister (ADR-013 §8).

```bash
python scripts/evaluate_hybrid.py --run-dir <DL-001> --split test --confirm-test        # EVAL-003
python scripts/explain_vsn.py --run-dir <DL-001>                                          # XAI-001
python scripts/fidelity.py --run-dir <DL-001> --ranking reports/tables/vsn_importance.csv --source vsn    # XAI-002
python scripts/fidelity.py --run-dir <DL-001> --ranking reports/tables/shap_importance.csv --source shap  # XAI-005
python scripts/quantile_tails.py                                                          # EVAL-008 kuyruk tablosu
```
