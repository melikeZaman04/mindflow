# 🎯 NLP Model Optimizasyon Planı

## Mevcut Durum

### Veri Setleri
| Dataset | Örnek | Açıklama |
|---------|-------|----------|
| Clinical DSM-5 | 792 | DSM-5 bazlı gerçekçi örnekler |
| Synthetic | 1000 | Dengeli sentetik veri |
| **TOPLAM** | ~1792 | Eğitim verisi |

### Sınıf Dağılımı
```
depresyon:  389 (21.7%)
anksiyete:  375 (20.9%)
stres:      351 (19.6%)
normal:     347 (19.4%)
bipolar:    330 (18.4%)
```

---

## 📋 Optimizasyon Aşamaları

### AŞAMA 1: Mevcut Veriden Maksimum Performans
> **Hedef:** Veri artırmadan önce mevcut veriden en iyi sonucu al

#### 1.1 Baseline Model
```bash
python optimize_model_v1.py --experiment baseline
```
- DistilBERTurk base model
- Default hyperparameters
- Early stopping

#### 1.2 Loss Function Deneyleri
```bash
python optimize_model_v1.py --experiment focal
python optimize_model_v1.py --experiment weighted
```
- **Focal Loss (γ=2.0):** Zor örneklere odaklan
- **Class Weights:** Dengesiz sınıfları telafi et

#### 1.3 K-Fold Cross Validation
```bash
python optimize_model_v1.py --experiment kfold
```
- 5-Fold CV ile güvenilir metrik
- Varyans hesaplama

#### 1.4 Hyperparameter Arama
```bash
python optimize_model_v1.py --experiment hpsearch
```
- Learning Rate: [1e-5, 2e-5, 3e-5, 5e-5]
- Batch Size: [8, 16]
- Warmup: [0, 0.1, 0.2]

#### Beklenen Sonuçlar (Aşama 1)
| Deney | Accuracy | Macro F1 |
|-------|----------|----------|
| Baseline | ~75% | ~72% |
| Focal Loss | ~77% | ~75% |
| Weighted | ~76% | ~74% |
| K-Fold (avg) | ~75±3% | ~73±3% |

---

### AŞAMA 2: Veri Artırma (Data Augmentation)
> **Tetikleyici:** Aşama 1'de Macro F1 < 80% ve iyileşme durdu

#### 2.1 EDA (Easy Data Augmentation)
```bash
python augment_data.py --method eda --factor 2
```
- Synonym Replacement
- Random Insertion/Swap/Deletion

#### 2.2 Template-Based Augmentation
```bash
python augment_data.py --method template --factor 2
```
- Mood-specific templates
- Bağlam koruyarak çeşitlendirme

#### 2.3 Dengeli Artırma
```bash
python augment_data.py --method all --factor 3 --balance
```
- Tüm yöntemler
- Sınıf dengeleme
- Hedef: ~3000-5000 örnek

#### Beklenen Sonuçlar (Aşama 2)
| Veri Boyutu | Accuracy | Macro F1 |
|-------------|----------|----------|
| 1800 (orijinal) | ~75% | ~73% |
| 3600 (2x) | ~78% | ~76% |
| 5400 (3x) | ~80% | ~78% |

---

### AŞAMA 3: Model Mimarisi Değişiklikleri
> **Tetikleyici:** Aşama 2'de tavan yapıldı

#### 3.1 Daha Büyük Model
```python
BASE_MODEL = "dbmdz/bert-base-turkish-cased"  # 110M vs 66M
```

#### 3.2 Ensemble Yöntemi
- 3-5 farklı seed ile eğit
- Soft voting ile birleştir

#### 3.3 Hibrit Yaklaşım Geliştirme
- BERT + Keyword scoring (mevcut)
- Rule-based post-processing
- Threshold optimization

---

### AŞAMA 4: İleri Seviye Teknikler
> **Tetikleyici:** %85+ F1'e ulaşılamadı

#### 4.1 Back Translation
- Türkçe → İngilizce → Türkçe
- Google Translate API kullanarak

#### 4.2 Contrastive Learning
- Aynı sınıftan örnekleri yakınlaştır
- Farklı sınıfları uzaklaştır

#### 4.3 Knowledge Distillation
- Büyük model → Küçük model

---

## 📊 Çalıştırma Sırası

```bash
# 1. Temel deneyler
cd mood_journal
python optimize_model_v1.py --experiment all

# 2. Sonuçları değerlendir
# Eğer F1 < 78% ise veri artırmaya geç

# 3. Veri artırma
python augment_data.py --method all --factor 2 --balance

# 4. Artırılmış veri ile yeniden eğit
# (optimize_model_v1.py'ı augmented veriyi kullanacak şekilde güncelle)
```

---

## 🎯 Hedef Metrikler

| Aşama | Min Accuracy | Min Macro F1 | Durum |
|-------|--------------|--------------|-------|
| Baseline | 70% | 65% | ✅ Tamamlanmalı |
| Aşama 1 Sonu | 75% | 73% | Mevcut veriden max |
| Aşama 2 Sonu | 80% | 78% | Veri artırma ile |
| Aşama 3 Sonu | 85% | 82% | Model değişikliği |
| Final | 88%+ | 85%+ | Proje hedefi |

---

## 📝 Notlar

1. **Önce mevcut veriyi sömür:** Her aşamada plateau'ya ulaşmadan bir sonrakine geçme.

2. **Cross-validation kullan:** Tek split yanıltıcı olabilir, 5-fold CV daha güvenilir.

3. **Per-class performansa bak:** Macro F1 düşükse belirli sınıflar sorunlu demektir.

4. **Overfitting'e dikkat:** Train/val gap çok açılırsa regularization artır.

5. **Veri kalitesi > Veri miktarı:** Augmented veri gürültülü olabilir, dikkatli ol.

---

## 🔄 Güncelleme Geçmişi

- **2024-12-25:** İlk plan oluşturuldu
- Aşama 1 scriptleri hazır: `optimize_model_v1.py`
- Aşama 2 scriptleri hazır: `augment_data.py`
