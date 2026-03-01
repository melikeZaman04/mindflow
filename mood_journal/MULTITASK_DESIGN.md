# Multi-Task Depresyon Şiddeti Modeli: Tasarım Dokümanı

## 1. PROJE ÖZETI

### Mevcut Durum
- **Model:** 5-sınıf mood classifier (anksiyete, bipolar, depresyon, normal, stres)
- **Performans:** %96.3 Macro F1 (test seti)
- **Zayıflık:** "Depresyon var" diyor ama "ne kadar ağır?" bilgisi yok

### Yeni Hedef
- **Primary Task:** 5-sınıf duygu/durum sınıflandırma (mevcut)
- **Secondary Task:** Depresyon şiddeti tahmini (0-3 severity)
- **Mimari:** Multi-task learning (shared encoder + dual heads)

---

## 2. VERİ TASARIMI
### 2.1 CSV Şeması (Güncellenmiş)
```csv
text,label,severity,source,borderline,borderline_note
"Hiçbir şey yapmak istemiyorum...",depresyon,2,clinical,False,
"Bazen moralim bozuluyor ama işe gidiyorum",depresyon,1,clinical,True,depresyon-normal sınırı
"Kalbim çarpıyor, nefes alamıyorum",anksiyete,,clinical,False,
"İşim çok yoğun, mola verince toparlıyorum",stres,,clinical,True,stres-normal sınırı
```

### 2.2 Severity Tanımları (DSM-5 Uyumlu)

| Seviye | Kod | Tanım | Örnek İfadeler |
|--------|-----|-------|----------------|
| **Minimal** | 0 | Zaman zaman üzgünlük, işlev kaybı yok, rutin normal | "Bazen üzülüyorum ama geçiyor", "Modum düşük ama işlerimi hallediyorum" |
| **Hafif** | 1 | Üzgünlük sık, çalışma/okul devam, sosyal ilişkiler var | "Son günlerde isteksizim ama işe gidiyorum", "Motivasyonum düştü" |
| **Orta** | 2 | Çoğu gün belirtiler var, uyku/iştah bozuk, performans düşük | "Uyuyamıyorum, işe odaklanamıyorum", "Hiçbir şey zevk vermiyor" |
| **Ağır** | 3 | Günlerin tamamında çöküş, temel ihtiyaçlar zor, intihar düşüncesi | "Yaşamak istemiyorum", "Yataktan çıkamıyorum", "Her şey anlamsız" |

### 2.3 Mevcut Depresyon Örneklerinin Analizi

| Kaynak | Sayı | Tahmini Severity Dağılımı |
|--------|------|---------------------------|
| dsm5_base | 50 | Ağırlıklı 2-3 (klinik tanım) |
| dsm5_augmented | 50 | 1-3 arası (varyasyon) |
| dsm5_combined | 40 | 2-3 (uzun, detaylı) |
| journal_template | 30 | 1-2 (günlük stili) |
| boundary | 15 | 1-2 (sınır vakalar) |
| borderline_cases | 3 | 1-2 (gri bölge) |
| long_complex | 4 | 2-3 (karmaşık) |

**Toplam:** 192 depresyon örneği → Hepsine severity atanacak

---

## 3. MODEL MİMARİSİ

### 3.1 Multi-Task Architecture

```
                    ┌─────────────────────────────────────────────────┐
                    │                   INPUT TEXT                     │
                    └─────────────────────────────────────────────────┘
                                         │
                                         ▼
                    ┌─────────────────────────────────────────────────┐
                    │           SHARED ENCODER (DistilBERTurk)         │
                    │              ~66M parameters                     │
                    │         [CLS] → 768-dim embedding               │
                    └─────────────────────────────────────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         │                               │
                         ▼                               ▼
              ┌─────────────────────┐       ┌─────────────────────────┐
              │   HEAD A: Primary    │       │   HEAD B: Severity       │
              │   (5-class mood)     │       │   (4-class, depresyon)   │
              ├─────────────────────┤       ├─────────────────────────┤
              │ Dropout(0.3)         │       │ Dropout(0.3)             │
              │ Linear(768→256)      │       │ Linear(768→128)          │
              │ ReLU                 │       │ ReLU                     │
              │ Linear(256→5)        │       │ Linear(128→4)            │
              │ Softmax              │       │ Softmax                  │
              └─────────────────────┘       └─────────────────────────┘
                         │                               │
                         ▼                               ▼
              ┌─────────────────────┐       ┌─────────────────────────┐
              │ L_class (CE Loss)    │       │ L_sev (CE Loss)          │
              │ All samples          │       │ Only depresyon samples   │
              └─────────────────────┘       └─────────────────────────┘
                         │                               │
                         └───────────────┬───────────────┘
                                         ▼
                    ┌─────────────────────────────────────────────────┐
                    │       L_total = L_class + λ * L_sev              │
                    │                 (λ = 0.3-0.5)                    │
                    └─────────────────────────────────────────────────┘
```

### 3.2 Loss Fonksiyonu

```python
def compute_loss(logits_class, logits_sev, labels, severity_labels, lambda_sev=0.4):
    # Primary loss (tüm örnekler)
    loss_class = CrossEntropyLoss()(logits_class, labels)
    
    # Severity loss (sadece depresyon + severity var)
    mask = (labels == DEPRESYON_IDX) & (severity_labels != -1)
    if mask.sum() > 0:
        loss_sev = CrossEntropyLoss()(logits_sev[mask], severity_labels[mask])
    else:
        loss_sev = 0.0
    
    return loss_class + lambda_sev * loss_sev
```

### 3.3 Inference Akışı

```python
def predict(text):
    # Forward pass
    outputs = model(text)
    
    # Primary prediction
    primary_probs = softmax(outputs.logits_class)
    primary_label = LABELS[primary_probs.argmax()]
    
    result = {
        "primary_label": primary_label,
        "primary_confidence": primary_probs.max(),
        "all_probs": dict(zip(LABELS, primary_probs))
    }
    
    # Severity prediction (sadece depresyon ise)
    if primary_label == "depresyon":
        sev_probs = softmax(outputs.logits_severity)
        sev_level = SEVERITY_LABELS[sev_probs.argmax()]
        result["severity"] = sev_level
        result["severity_confidence"] = sev_probs.max()
        result["severity_probs"] = dict(zip(SEVERITY_LABELS, sev_probs))
    
    return result
```

---

## 4. BEKLENEN SONUÇLAR VE RİSK ANALİZİ

### 4.1 Performans Tahminleri

| Metrik | Mevcut | Beklenen (Multi-task) | Yorum |
|--------|--------|----------------------|-------|
| **Primary F1** | 96.3% | 94-97% | Hafif değişim olabilir |
| **Severity Accuracy** | N/A | 70-80% | İlk iterasyon için makul |
| **Severity F1** | N/A | 65-75% | Ordinal yapı nedeniyle zorlu |

### 4.2 Risk Faktörleri

| Risk | Olasılık | Etki | Mitigation |
|------|----------|------|------------|
| **Severity etiketleme hatası** | Orta | Yüksek | Kural tabanlı + manuel review |
| **Veri dengesizliği (severity)** | Yüksek | Orta | Class weights, oversampling |
| **Primary task degradation** | Düşük | Yüksek | λ parametresi tune |
| **Ordinal bilgi kaybı** | Orta | Düşük | İleride ordinal loss |

### 4.3 Gri Vakalarda Beklenen İyileşme

| Senaryo | Mevcut Çıktı | Yeni Çıktı |
|---------|--------------|------------|
| "Bazen üzülüyorum ama işe gidiyorum" | depresyon (%85) | depresyon (%85), severity=hafif (%70) |
| "Hayatın anlamını sorguluyorum" | depresyon (%95) | depresyon (%95), severity=orta (%65) |
| "Yaşamak istemiyorum" | depresyon (%99) | depresyon (%99), severity=ağır (%90) |

---

## 5. PROJE KATKISI (2209-B)

### 5.1 Akademik Değer

**Yöntem bölümü için:**
> "Model, birincil görev olarak beş sınıflı klinik durumu; ikincil görev olarak depresyon 
> şiddet düzeyini (minimal, hafif, orta, ağır) tahmin eden çok görevli (multi-task) bir 
> yapıda tasarlanmıştır. Bu yaklaşım, DSM-5 tanı kriterlerine uyumlu severity sınıflandırması
> ile zenginleştirilmiştir."

**Sonuçlar bölümü için:**
> "Klasik sınıflandırma metriklerine ek olarak, depresyon grubunda şiddet dağılımları ve 
> modelin sınır vakalardaki davranışı incelenmiştir. Model, depresif belirtilerin şiddetini 
> %XX doğrulukla tahmin etmiştir."

**Sınırlılıklar:**
> "Şiddet etiketleri kısıtlı sayıda depresyon örneğinde tanımlandığı ve subjektif 
> değerlendirmelere dayandığı için, severity çıktıları risk göstergesi olarak yorumlanmalı,
> tanısal kesinlik iddiasında bulunmamalıdır."

### 5.2 Uygulama Senaryoları

| Severity | Önerilen Aksiyon | Renk Kodu |
|----------|------------------|-----------|
| Minimal (0) | İzlem, öz-bakım önerileri | 🟢 Yeşil |
| Hafif (1) | Psikoeğitim, yaşam tarzı önerileri | 🟡 Sarı |
| Orta (2) | Profesyonel değerlendirme önerisi | 🟠 Turuncu |
| Ağır (3) | Acil profesyonel yardım yönlendirmesi | 🔴 Kırmızı |

---

## 6. İMPLEMENTASYON PLANI

### Aşama 1: Veri Hazırlığı (1-2 saat)
- [ ] Mevcut depresyon örneklerini severity ile etiketle
- [ ] Otomatik kural tabanlı ilk etiketleme
- [ ] Manuel review ve düzeltme
- [ ] CSV şemasını güncelle

### Aşama 2: Model Geliştirme (2-3 saat)
- [ ] MultiTaskMoodClassifier class'ı oluştur
- [ ] Custom Dataset ve DataLoader güncelle
- [ ] Loss fonksiyonu implement et
- [ ] Training loop güncelle

### Aşama 3: Eğitim (4-6 saat GPU)
- [ ] Hyperparameter tuning (λ, learning rate)
- [ ] Cross-validation
- [ ] Best model selection

### Aşama 4: Evaluation (1 saat)
- [ ] Primary task metrics
- [ ] Severity task metrics
- [ ] Confusion matrix analizi
- [ ] Gri vaka davranışı testi

---

## 7. KARAR MATRİSİ

| Faktör | Puan (1-5) | Ağırlık | Skor |
|--------|------------|---------|------|
| **Akademik katkı** | 5 | 0.25 | 1.25 |
| **Klinik değer** | 5 | 0.25 | 1.25 |
| **Implementasyon zorluğu** | 3 | 0.20 | 0.60 |
| **Veri gereksinimleri** | 3 | 0.15 | 0.45 |
| **Risk düzeyi** | 4 | 0.15 | 0.60 |
| **TOPLAM** | | | **4.15/5** |

### ✅ KARAR: UYGULANMALI

**Gerekçe:**
1. Projeyi "basit sınıflandırma"dan "risk değerlendirme" ligine taşıyor
2. Akademik yenilik ve katkı yüksek
3. Klinik kullanım senaryolarını zenginleştiriyor
4. Teknik olarak yapılabilir (mevcut altyapı yeterli)
5. Mevcut performansı koruyarak ek değer katıyor

---

## 8. SONRAKI ADIMLAR

Onay verilirse:
1. **Hemen başla:** Otomatik severity etiketleme scripti
2. **Sonra:** MultiTaskMoodClassifier implementasyonu
3. **Eğitim:** Yeni pipeline ile training
4. **Test:** Hem primary hem severity performansı
