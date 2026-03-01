# MindFlow - Türkçe Ruh Sağlığı Günlüğü 🧠

> **TÜBİTAK 2209-B** destekli bilimsel araştırma projesi

MindFlow, kullanıcıların günlük duygusal durumlarını yazılı olarak kaydedip, yapay zeka destekli NLP (Doğal Dil İşleme) modeli ile otomatik olarak analiz eden bir web uygulamasıdır.

## 📋 Proje Özeti

| Özellik | Detay |
|---------|-------|
| **Model** | DistilBERTurk (`dbmdz/distilbert-base-turkish-cased`) |
| **Doğruluk** | %89.06 Accuracy, %89.13 Macro F1 |
| **Sınıf Sayısı** | 5 (Anksiyete, Bipolar, Depresyon, Normal, Stres) |
| **Veri Seti** | ~1,850 örnek (850 klinik + 1,000 sentetik + bipolar takviye) |
| **Web Framework** | Django 5.2 |
| **Dil** | Türkçe |

## 🗂️ Proje Yapısı

```
2209-B/
├── django_frontend/          # Django web uygulaması
│   ├── journal/              # Ana uygulama (views, models, NLP servisi)
│   ├── templates/            # HTML şablonları
│   ├── static/               # CSS, JS, görseller
│   └── mood_journal_web/     # Django proje ayarları
│
├── mood_journal/             # ML eğitim pipeline'ı
│   ├── data/                 # Eğitim veri setleri (CSV)
│   ├── train_conditionB_final.py   # Ana eğitim scripti
│   ├── train_multitask_severity.py # Çok görevli model (deneysel)
│   └── ...                   # Analiz, veri artırma, değerlendirme scriptleri
│
├── models/                   # Eğitilmiş model dosyaları
│   └── conditionB_final/     # Üretim modeli (DistilBERTurk, 5 sınıf)
│
├── results/                  # Değerlendirme sonuçları
├── ACADEMIC_REPORT.md        # Akademik rapor
├── ACADEMIC_REPORT_SUPPLEMENTS.md
├── IMPROVEMENT_STRATEGY.md   # İyileştirme stratejisi
└── requirements.txt          # → mood_journal/requirements.txt
```

## 🚀 Kurulum

### Gereksinimler
- Python 3.10+
- pip

### 1. Depoyu klonlayın
```bash
git clone https://github.com/KULLANICI_ADI/mindflow.git
cd mindflow
```

### 2. Sanal ortam oluşturun
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Bağımlılıkları yükleyin
```bash
pip install -r mood_journal/requirements.txt
```

### 4. Model dosyalarını indirin
Model dosyaları (~260 MB) Git deposunda yer almaz. Aşağıdaki yöntemlerden biriyle edinin:

- **Seçenek A:** [Hugging Face Hub'dan indirin](https://huggingface.co/) → `models/conditionB_final/` klasörüne yerleştirin
- **Seçenek B:** Modeli kendiniz eğitin:
  ```bash
  cd mood_journal
  python train_conditionB_final.py
  ```

### 5. Django veritabanını hazırlayın
```bash
cd django_frontend
python manage.py migrate
```

### 6. Sunucuyu başlatın
```bash
python manage.py runserver
```

Tarayıcıda açın: **http://localhost:8000**

## 🎯 Kullanım

1. **Ana Sayfa** - Proje hakkında bilgi
2. **Günlük Yaz** - Duygularınızı yazın, AI ile analiz edin
3. **Analiz** - Son 30 günlük ruh sağlığı özeti ve istatistikler
4. **Kaynaklar** - Ruh sağlığı yardım kaynakları ve acil hatlar

## 🧪 Model Performansı

Condition B Final modeli (DistilBERTurk, 128 test örneği):

| Sınıf | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Anksiyete | 0.86 | 0.93 | 0.89 |
| Bipolar | 0.94 | 0.85 | 0.89 |
| Depresyon | 0.80 | 0.83 | 0.81 |
| Normal | 0.91 | 1.00 | 0.95 |
| Stres | 1.00 | 0.83 | 0.90 |
| **Genel** | **0.89** | **0.89** | **0.89** |

## 📚 Duygu Sınıfları

| ID | Etiket | Açıklama |
|----|--------|----------|
| 0 | Anksiyete | Kaygı ve endişe belirtileri |
| 1 | Bipolar | Duygudurum dalgalanması |
| 2 | Depresyon | Depresif duygu durumu |
| 3 | Normal | Dengeli duygusal durum |
| 4 | Stres | Stres ve tükenmişlik |

## ⚠️ Önemli Uyarı

Bu uygulama **araştırma amaçlı** geliştirilmiştir ve profesyonel bir tanı aracı değildir. Ruh sağlığı konusunda endişeleriniz varsa lütfen bir uzmana başvurun.

- **ALO 182** - Psikolojik Destek Hattı
- **112** - Acil Yardım

## 📄 Lisans

Bu proje TÜBİTAK 2209-B kapsamında geliştirilmiştir.
