# Depresyon Severity Modeli - Detaylı Plan

## 1. VERİ ANALİZİ

### Reddit DepSeverity Dataset
| Severity | Sayı | Oran |
|----------|------|------|
| minimum | 2587 | 72.8% |
| mild | 290 | 8.2% |
| moderate | 394 | 11.1% |
| severe | 282 | 7.9% |
| **TOPLAM** | **3553** | 100% |

**Not:** Veri çok dengesiz - minimum çok fazla. Stratified sampling veya class weights gerekli.

### Severity Mapping
| Reddit Label | Kod | Türkçe | DSM-5 Karşılığı |
|--------------|-----|--------|-----------------|
| minimum | 0 | Minimal | Subklinik, belirgin semptom yok |
| mild | 1 | Hafif | Belirtiler var ama işlevsellik korunuyor |
| moderate | 2 | Orta | Belirgin semptomlar, işlevsellikte düşüş |
| severe | 3 | Ağır | Ciddi semptomlar, yüksek risk |

## 2. MODEL STRATEJİSİ

### Seçenek Analizi

| Yaklaşım | Avantaj | Dezavantaj | Öneri |
|----------|---------|------------|-------|
| **A: Türkçe-only** | Dil uyumu | Veri az (192) | ❌ |
| **B: Cross-lingual** | Çok veri | Zero-shot riski | ⚠️ |
| **C: Hibrit** | En iyi dengelemesi | Karmaşık | ✅ |

### Önerilen Hibrit Yaklaşım

```
┌────────────────────────────────────────────────────────────────┐
│                     AŞAMA 1: İNGİLİZCE SEVERITY                │
├────────────────────────────────────────────────────────────────┤
│  Reddit 3553 örnek → XLM-RoBERTa-base → 4-class severity       │
│  Train: 2842 | Val: 356 | Test: 355                            │
│  Beklenen: ~75-80% accuracy                                    │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│              AŞAMA 2: TÜRKÇE AUTO-LABELING                     │
├────────────────────────────────────────────────────────────────┤
│  Türkçe 192 depresyon örneği → XLM-R model → severity tahmin   │
│  Confidence > 0.7 olanları otomatik etiketle                   │
│  Düşük confidence → manuel review                              │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│              AŞAMA 3: TÜRKÇE FINE-TUNING                       │
├────────────────────────────────────────────────────────────────┤
│  Etiketlenmiş Türkçe veri + Reddit veri (mixed)               │
│  XLM-R → Türkçe depresyon severity                            │
│  Hedef: Türkçe'de 70-80% accuracy                             │
└────────────────────────────────────────────────────────────────┘
```

## 3. TEKNİK DETAYLAR

### Model Seçimi
- **XLM-RoBERTa-base** (xlm-roberta-base)
  - 100+ dil desteği (Türkçe dahil)
  - 270M parametre
  - Cross-lingual transfer için optimize

### Alternatif: mBERT
- **bert-base-multilingual-cased**
  - 104 dil
  - 177M parametre
  - Daha hafif ama XLM-R'dan zayıf

### Training Config
```python
{
    "model": "xlm-roberta-base",
    "max_length": 256,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "epochs": 5,
    "class_weights": [0.5, 2.0, 1.5, 2.0],  # minimum'u düşür
    "warmup_ratio": 0.1
}
```

## 4. İMPLEMENTASYON PLANI

### Aşama 1: Reddit Severity Model (2-3 saat)
```python
# Veri hazırlığı
- Stratified train/val/test split (80/10/10)
- Class weights hesapla
- DataLoader oluştur

# Model eğitimi
- XLM-RoBERTa-base yükle
- 4-class classification head ekle
- 5 epoch eğit
- Best model kaydet
```

### Aşama 2: Türkçe Auto-labeling (30 dk)
```python
# Her Türkçe depresyon örneği için
- XLM-R ile severity tahmin et
- Confidence ve prediction kaydet
- Yüksek güvenli olanları kabul et
- Düşük güvenli olanları işaretle
```

### Aşama 3: Türkçe Fine-tuning (1 saat)
```python
# Mixed dataset oluştur
- Reddit subset (her sınıftan 200)
- Türkçe etiketlenmiş örnekler
- Fine-tune et
```

## 5. BEKLENEN SONUÇLAR

| Metrik | Aşama 1 (EN) | Aşama 3 (TR) |
|--------|--------------|--------------|
| Accuracy | 75-80% | 70-78% |
| Macro F1 | 60-70% | 55-65% |
| Severe Recall | 70-80% | 65-75% |

### Sınıf Bazlı Beklentiler
| Severity | Precision | Recall | Yorum |
|----------|-----------|--------|-------|
| minimum | Yüksek | Çok yüksek | Veri çok |
| mild | Orta | Düşük | Sınır belirsiz |
| moderate | Orta | Orta | Makul |
| severe | Yüksek | Orta-Yüksek | Kritik, dikkat! |

## 6. RİSK VE MİTİGASYON

| Risk | Olasılık | Mitigation |
|------|----------|------------|
| Cross-lingual transfer zayıf | Orta | Türkçe fine-tune |
| Minimum sınıfı dominant | Yüksek | Undersampling/class weights |
| mild vs moderate karışıklığı | Yüksek | Ordinal loss deneyi |
| Türkçe veri yetersiz | Düşük | Reddit ile augment |

## 7. AKADEMİK KATKI (2209-B)

> "Depresyon şiddeti tahmini için İngilizce Reddit verisi (n=3553) üzerinde 
> eğitilen XLM-RoBERTa modeli, Türkçe'ye cross-lingual transfer ile uyarlanmıştır.
> Bu yaklaşım, düşük kaynaklı dillerde mental sağlık NLP uygulamaları için 
> etkili bir yöntem sunmaktadır."

## 8. SONRAKI ADIM

**Hemen başlayalım mı?**
1. Reddit veri ile XLM-RoBERTa severity modeli eğitimi
2. Türkçe depresyon örneklerini otomatik etiketleme
3. Hibrit fine-tuning

**Tahmini süre:** 4-5 saat (GPU ile)
