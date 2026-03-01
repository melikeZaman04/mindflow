# 📊 Veri Stratejisi Analizi ve Karşılaştırma

## Önerilen Strateji (Doğru ✅)

```
┌─────────────────────────────────────────────────────────────────────┐
│                    VERİ KULLANIM STRATEJİSİ                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  AŞAMA 1: Pre-training (Türkçe Dil Anlayışı)                       │
│  ─────────────────────────────────────────────                     │
│  📦 Kaggle Sentiment (49K)                                         │
│     ├── 3 sınıf: positive, negative, notr                          │
│     ├── Amaç: Türkçe dil ve duygu kalıplarını öğren                │
│     └── ❌ Klinik etiketlerle KARIŞTIRMA!                           │
│                                                                     │
│                         ↓                                           │
│                                                                     │
│  AŞAMA 2: Main Training (5-Class Mood)                             │
│  ─────────────────────────────────────                             │
│  📦 Synthetic (1000) + Clinical Train (520)                        │
│     ├── 5 sınıf: depresyon, anksiyete, stres, bipolar, normal      │
│     ├── Amaç: Mood sınıflandırma öğren                             │
│     └── Validation: Clinical Val (120)                              │
│                                                                     │
│                         ↓                                           │
│                                                                     │
│  AŞAMA 3: Fine-tuning (Gerçek Dağılıma Adaptasyon)                 │
│  ─────────────────────────────────────────────────                 │
│  📦 SADECE Clinical Train (520)                                    │
│     ├── Düşük learning rate (1e-5)                                 │
│     ├── Amaç: Gerçek veri dağılımına uyum sağla                    │
│     └── Validation: Clinical Val (120)                              │
│                                                                     │
│                         ↓                                           │
│                                                                     │
│  AŞAMA 4: Final Evaluation (RAPORLANACAK!)                         │
│  ─────────────────────────────────────────                         │
│  📦 SADECE Clinical Test (152)                                     │
│     ├── ⚠️ BU VERİ ASLA EĞİTİMDE KULLANILMADI!                      │
│     └── 🎯 Bu metrikler TÜBİTAK raporunda yer alır!                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Clinical Veri Bölümü (792 örnek)

```
Clinical Dataset (792)
        │
        ├── 20% TEST (158) ─────────────────────────────────┐
        │   ⚠️ ASLA EĞİTİMDE KULLANILMAZ!                   │
        │   Sadece Stage 4'te değerlendirme için           │
        │                                                   │
        └── 80% Train+Val (634)                             │
                │                                           │
                ├── ~15% VAL (119) ────────────────────────┐│
                │   Stage 2 ve 3'te validation için        ││
                │                                          ││
                └── ~65% TRAIN (515) ─────────────────┐    ││
                    Stage 2: Synthetic ile birlikte    │    ││
                    Stage 3: Tek başına fine-tune      │    ││
                                                       ▼    ▼▼
                                               [Eğitim][Val][Test]
```

## Eski vs Yeni Karşılaştırma

| Özellik | Eski (train_hybrid_mood_pipeline.py) | Yeni (train_correct_pipeline.py) |
|---------|--------------------------------------|----------------------------------|
| Kaggle kullanımı | Pre-training ✅ | Pre-training ✅ |
| Clinical split | %85 train / %15 val | %65 train / %15 val / %20 TEST |
| Test seti | YOK ❌ | %20 ayrılmış ✅ |
| Synthetic kullanımı | Ya-da mantığı | Birlikte kullanım ✅ |
| Fine-tuning | Yok | Stage 3'te clinical-only ✅ |
| Raporlama | Val seti üzerinden | TEST seti üzerinden ✅ |

## Neden Bu Strateji?

### 1. **Data Leakage Önleme**
Test verisi ASLA eğitim sürecinde görülmez. Bu, gerçek dünya performansının doğru ölçülmesini sağlar.

### 2. **Transfer Learning Hiyerarşisi**
```
Genel Dil → Duygu Anlama → Mood Sınıflandırma → Domain Adaptasyonu
  (Base)     (Stage 1)        (Stage 2)           (Stage 3)
```

### 3. **Curriculum Learning**
- Önce kolay ve bol veri (Kaggle 49K)
- Sonra domain-specific orta veri (Syn+Clin ~1500)
- En son gerçek dağılım (Clinical ~500)

### 4. **Synthetic Veri Amacı**
- Eğitim verisini artırır
- Nadir sınıfları dengeler (özellikle bipolar)
- AMA final değerlendirmede kullanılmaz!

## Çalıştırma

```bash
# Tam pipeline
python train_correct_pipeline.py --stage all

# Veya adım adım
python train_correct_pipeline.py --stage 1   # Sentiment pre-training
python train_correct_pipeline.py --stage 2   # Combined training
python train_correct_pipeline.py --stage 3   # Clinical fine-tune
python train_correct_pipeline.py --stage 4   # Final evaluation
```

## Beklenen Çıktı Modelleri

```
models/
├── pipeline-sentiment/       # Stage 1 çıktısı
├── pipeline-mood-combined/   # Stage 2 çıktısı
└── pipeline-mood-final/      # Stage 3 çıktısı (KULLANILACAK!)
    └── evaluation_results.json  # Final metrikler
```

## Önemli Notlar

1. **TÜBİTAK Raporu için:** Stage 4 metrikleri kullanılır
2. **Model Dağıtımı için:** `pipeline-mood-final/` modeli kullanılır
3. **Karşılaştırma için:** Her stage'in val sonuçları kaydedilir

---

## Sonuç

Önerdiğiniz strateji **tamamen doğru** ve akademik standartlara uygun. Mevcut implementasyonda eksik olan kısımları tamamlayan yeni `train_correct_pipeline.py` scripti oluşturuldu.

Temel düzeltmeler:
1. ✅ Clinical veride ayrı TEST seti (%20)
2. ✅ Synthetic + Clinical birlikte kullanım
3. ✅ Clinical-only fine-tuning aşaması
4. ✅ Final değerlendirme SADECE test setinde
