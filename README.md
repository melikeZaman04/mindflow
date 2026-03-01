<div align="center">

# 🧠 MindFlow

### Turkish Mental Health Journal with AI-Powered NLP Analysis

*Yapay Zeka Destekli Türkçe Ruh Sağlığı Günlüğü*

**v1.0.0 | 2025 | TÜBİTAK 2209-B**

---

<!-- Proje Durumu -->
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.2-092E20?style=flat-square&logo=django&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.37-FFD21E?style=flat-square)
![Status](https://img.shields.io/badge/status-research-green?style=flat-square)
![License](https://img.shields.io/badge/license-academic-lightgrey?style=flat-square)

<!-- Model Performansı -->
![Accuracy](https://img.shields.io/badge/accuracy-89.06%25-brightgreen?style=flat-square&logo=target&logoColor=white)
![Macro F1](https://img.shields.io/badge/macro_F1-89.13%25-brightgreen?style=flat-square)
![Classes](https://img.shields.io/badge/classes-5-blue?style=flat-square)
![Dataset](https://img.shields.io/badge/dataset-1850_samples-orange?style=flat-square)

<!-- NLP & Model -->
![Model](https://img.shields.io/badge/model-DistilBERTurk-purple?style=flat-square&logo=huggingface&logoColor=white)
![Language](https://img.shields.io/badge/language-Turkish_🇹🇷-red?style=flat-square)
![Task](https://img.shields.io/badge/task-text_classification-blueviolet?style=flat-square)
![Base](https://img.shields.io/badge/base-dbmdz%2Fdistilbert--base--turkish--cased-yellow?style=flat-square)

<!-- Teknoloji Stack -->
![Frontend](https://img.shields.io/badge/frontend-HTML%2FCSS%2FJS-E34F26?style=flat-square&logo=html5&logoColor=white)
![Backend](https://img.shields.io/badge/backend-Django-092E20?style=flat-square&logo=django&logoColor=white)
![DB](https://img.shields.io/badge/database-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![ML](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)

<!-- Platform -->
![OS Windows](https://img.shields.io/badge/OS-Windows-0078D6?style=flat-square&logo=windows&logoColor=white)
![OS Linux](https://img.shields.io/badge/OS-Linux-FCC624?style=flat-square&logo=linux&logoColor=black)
![OS macOS](https://img.shields.io/badge/OS-macOS-000000?style=flat-square&logo=apple&logoColor=white)

</div>

---

## 📋 Proje Özeti

**MindFlow**, kullanıcıların günlük duygusal durumlarını yazılı olarak kaydedip, yapay zeka destekli NLP modeli ile otomatik olarak analiz eden bir web uygulamasıdır. TÜBİTAK 2209-B kapsamında geliştirilmiş bilimsel bir araştırma projesidir.

<div align="center">

| 🎯 Özellik | 📊 Detay |
|:---:|:---:|
| **Model** | `dbmdz/distilbert-base-turkish-cased` (fine-tuned) |
| **Doğruluk** | **%89.06** Accuracy · **%89.13** Macro F1 |
| **Sınıflar** | Anksiyete · Bipolar · Depresyon · Normal · Stres |
| **Veri Seti** | 850 klinik + 1,000 sentetik + bipolar takviye |
| **Web** | Django 5.2 + Glassmorphism UI |
| **Dil** | 🇹🇷 Türkçe NLP |

</div>

---

## 🏗️ Mimari

```
┌─────────────────────────────────────────────────────────────────┐
│                        MindFlow v1.0                            │
├─────────────────────────┬───────────────────────────────────────┤
│   🧪 ML Pipeline        │       🌐 Web Application              │
│   mood_journal/          │       django_frontend/                │
├─────────────────────────┼───────────────────────────────────────┤
│                         │                                       │
│  ┌─────────────────┐    │   ┌──────────────┐                    │
│  │  Training Data   │    │   │  Django 5.2   │                    │
│  │  ├─ clinical.csv │    │   │  ├─ Views     │                    │
│  │  ├─ synthetic.csv│    │   │  ├─ Models    │◄── SQLite DB      │
│  │  └─ bipolar.csv  │    │   │  └─ URLs      │                    │
│  └────────┬─────────┘    │   └──────┬───────┘                    │
│           │              │          │                            │
│           ▼              │          ▼                            │
│  ┌─────────────────┐    │   ┌──────────────┐                    │
│  │  DistilBERTurk   │    │   │  NLP Service  │                    │
│  │  Fine-tuning     │────┼──▶│  (Inference)  │                    │
│  │  + Evaluation    │    │   │  analyze_text()│                    │
│  └────────┬─────────┘    │   └──────┬───────┘                    │
│           │              │          │                            │
│           ▼              │          ▼                            │
│  ┌─────────────────┐    │   ┌──────────────┐                    │
│  │  Saved Model     │    │   │  Templates    │                    │
│  │  conditionB_final│    │   │  ├─ home      │                    │
│  │  (5-class)       │    │   │  ├─ journal   │                    │
│  └──────────────────┘    │   │  ├─ analytics │                    │
│                         │   │  └─ resources  │                    │
│                         │   └──────────────┘                    │
├─────────────────────────┴───────────────────────────────────────┤
│  📊 Results: Accuracy 89.06% · Macro F1 89.13% · 128 test      │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🗂️ Proje Yapısı

```
mindflow/
│
├── 🌐 django_frontend/              # Web Uygulaması
│   ├── journal/                     # Ana Django uygulaması
│   │   ├── models.py                #   Veritabanı modelleri
│   │   ├── views.py                 #   Sayfa & API görünümleri
│   │   ├── nlp_service.py           #   NLP model servisi
│   │   └── urls.py                  #   URL yapılandırması
│   ├── templates/                   # HTML şablonları
│   │   ├── home.html                #   Ana sayfa
│   │   ├── journal.html             #   Günlük yazma
│   │   ├── analytics.html           #   Analiz paneli
│   │   └── resources.html           #   Yardım kaynakları
│   ├── static/                      # Statik dosyalar
│   │   ├── css/                     #   Glassmorphism UI stilleri
│   │   ├── js/                      #   Frontend JavaScript
│   │   └── images/                  #   Görseller
│   └── mood_journal_web/            # Django proje ayarları
│
├── 🧪 mood_journal/                 # ML Eğitim Pipeline
│   ├── data/                        # Eğitim veri setleri (CSV)
│   ├── train_conditionB_final.py    # ⭐ Ana eğitim scripti
│   ├── train_multitask_severity.py  # Çok görevli model (deneysel)
│   ├── analyze_*.py                 # Veri analiz scriptleri
│   ├── error_analysis.py            # Hata analizi
│   ├── data_ablation_study.py       # Ablation çalışması
│   └── requirements.txt             # Python bağımlılıkları
│
├── 🤖 models/                       # Eğitilmiş Model Dosyaları
│   ├── conditionB_final/            #   ⭐ Üretim modeli (5 sınıf)
│   └── multitask-severity-3class/   #   Deneysel severity modeli
│
├── 📊 results/                      # Değerlendirme sonuçları
│   ├── conditionB_final_report.txt  #   Model performans raporu
│   └── epoch_history.json           #   Eğitim geçmişi
│
├── 📝 ACADEMIC_REPORT.md            # Akademik araştırma raporu
├── 📝 ACADEMIC_REPORT_SUPPLEMENTS.md
├── 📝 IMPROVEMENT_STRATEGY.md       # İyileştirme stratejisi
└── 📝 README.md                     # ← Buradasınız
```

---

## 🚀 Kurulum

### Gereksinimler

| Bileşen | Versiyon |
|---------|----------|
| Python | 3.10+ |
| pip | latest |
| Git | latest |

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

# Linux / macOS
source venv/bin/activate
```

### 3. Bağımlılıkları yükleyin
```bash
pip install -r mood_journal/requirements.txt
```

### 4. Model dosyalarını edinin

> ⚠️ Model dosyaları (~260 MB) Git deposunda yer almaz.

| Yöntem | Açıklama |
|--------|----------|
| **A) İndir** | [Hugging Face Hub](https://huggingface.co/) → `models/conditionB_final/` klasörüne yerleştirin |
| **B) Eğit** | `cd mood_journal && python train_conditionB_final.py` |

### 5. Django veritabanını hazırlayın
```bash
cd django_frontend
python manage.py migrate
```

### 6. Sunucuyu başlatın
```bash
python manage.py runserver
```

🌐 Tarayıcıda açın: **http://localhost:8000**

---

## 🎯 Kullanım

| Sayfa | Açıklama | Endpoint |
|-------|----------|----------|
| 🏠 **Ana Sayfa** | Proje tanıtımı ve özellikler | `/` |
| ✍️ **Günlük Yaz** | Duygularınızı yazın, AI ile analiz edin | `/journal/` |
| 📊 **Analiz** | 30 günlük ruh sağlığı özeti ve istatistikler | `/analytics/` |
| 🆘 **Kaynaklar** | Profesyonel yardım kaynakları ve acil hatlar | `/resources/` |

### API Endpoints

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| `POST` | `/api/analyze/` | Metin analizi (NLP) |
| `GET/POST` | `/api/journals/` | Günlük listeleme / kaydetme |
| `GET` | `/api/summary/` | İstatistik özeti |
| `GET` | `/api/model-info/` | Model bilgileri |

---

## 🧪 Model Performansı

### Condition B Final — DistilBERTurk (128 test örneği)

<div align="center">

| Sınıf | Precision | Recall | F1-Score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 😰 Anksiyete | 0.86 | 0.93 | **0.89** | 27 |
| 🎭 Bipolar | 0.94 | 0.85 | **0.89** | 20 |
| 😢 Depresyon | 0.80 | 0.83 | **0.81** | 29 |
| 😊 Normal | 0.91 | 1.00 | **0.95** | 29 |
| 😫 Stres | 1.00 | 0.83 | **0.90** | 23 |
| | | | | |
| **Macro Avg** | **0.90** | **0.89** | **0.89** | **128** |

</div>

### Eğitim Detayları

| Parametre | Değer |
|-----------|-------|
| Base Model | `dbmdz/distilbert-base-turkish-cased` |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Max Length | 128 tokens |
| Epochs | best checkpoint |
| Optimizer | AdamW |
| Scheduler | Linear warmup |

---

## 📚 Duygu Sınıfları

<div align="center">

| ID | Emoji | Etiket | Açıklama |
|:--:|:-----:|--------|----------|
| 0 | 😰 | **Anksiyete** | Kaygı, endişe, panik belirtileri |
| 1 | 🎭 | **Bipolar** | Duygudurum dalgalanması, manik-depresif |
| 2 | 😢 | **Depresyon** | Depresif duygu durumu, umutsuzluk |
| 3 | 😊 | **Normal** | Dengeli, sağlıklı duygusal durum |
| 4 | 😫 | **Stres** | Stres, tükenmişlik, baskı |

</div>

---

## 🔬 Akademik Altyapı

Bu proje kapsamında aşağıdaki bilimsel çalışmalar yapılmıştır:

- ✅ **Veri Toplama**: Klinik metin örnekleri + sentetik veri artırma
- ✅ **Model Eğitimi**: DistilBERTurk fine-tuning, hiperparametre optimizasyonu
- ✅ **Ablation Study**: Veri bileşenlerinin model performansına etkisi
- ✅ **Error Analysis**: Sistematik hata analizi ve sınıf karışıklıkları
- ✅ **Multi-task Learning**: Depresyon şiddet tahmini (deneysel)
- ✅ **Web Entegrasyonu**: Django tabanlı gerçek zamanlı NLP servisi

> 📄 Detaylı akademik rapor için: [`ACADEMIC_REPORT.md`](ACADEMIC_REPORT.md)

---

## ⚠️ Önemli Uyarı

> **Bu uygulama araştırma amaçlı geliştirilmiştir ve profesyonel bir tanı aracı DEĞİLDİR.**
> Ruh sağlığı konusunda endişeleriniz varsa lütfen bir uzmana başvurun.

| Hat | Numara | Açıklama |
|-----|--------|----------|
| 📞 **ALO 182** | `182` | Psikolojik Destek Hattı |
| 🚑 **Acil Yardım** | `112` | Acil durum hattı |

---

## 📄 Lisans

Bu proje **TÜBİTAK 2209-B** Üniversite Öğrencileri Araştırma Projeleri Destek Programı kapsamında geliştirilmiştir.

---

<div align="center">

**MindFlow** · Yapay Zeka ile Ruh Sağlığı Takibi · 🇹🇷

*TÜBİTAK 2209-B Destekli Araştırma Projesi*

</div>
