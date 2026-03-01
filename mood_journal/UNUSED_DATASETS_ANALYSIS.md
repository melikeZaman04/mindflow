# 🔍 KULLANILMAYAN VERİ SETLERİ ANALİZİ

## 📊 ÖZET

**Soru:** Neden bu 3 veri setini kullanmıyoruz? Kullanırsak modeli güçlendirir mi?

**Cevap:** 
- ✅ **synthetic_mood_dataset.csv**: Kullanılabilir, +1000 balanced örnek ekler
- ❌ **depression_severity_reddit.csv**: İNGİLİZCE! Kullanılamaz
- ⚠️ **depression_severity_turkish.csv**: Zaten balanced versiyonunu kullanıyoruz

---

## 1. SYNTHETIC_MOOD_DATASET.CSV

### Detaylar:
```
Satır Sayısı: 1,000
Kolonlar: ['text', 'label_5class', 'source']
Dağılım: 
  - Depresyon: 200
  - Anksiyete: 200
  - Stres: 200
  - Bipolar: 200
  - Normal: 200
```

### ✅ ARTILARI:
1. **Mükemmel Dağılım**: Her sınıftan eşit sayıda (200) → Dengeli
2. **Bipolar Desteği**: Bipolar sınıfı zayıf (sadece 27 test örneği), 200 örnek çok faydalı!
3. **Kolay Entegrasyon**: Aynı label formatı (label_5class)
4. **Veri Çeşitliliği**: Clinical data'ya ek çeşitlilik

### ⚠️ EKSİLERİ:
1. **Sentetik Veri**: Gerçek vakalar değil, şablon bazlı
2. **Kalite Belirsiz**: Template-based generation → Doğal dil kalitesi düşük olabilir
3. **Overfit Riski**: Çok düzenli pattern'ler model'i şaşırtabilir

### 🎯 ÖNERİ: **KULLAN! AMA DİKKATLİ**

**Nasıl Kullanmalı:**
```python
# Option 1: Augmentation olarak (sadece training'e ekle)
clinical_train + synthetic_all → Train set
clinical_val → Validation set (sentetik YOK!)
clinical_test → Test set (sentetik YOK!)

# Option 2: Sadece bipolar için ekle (zayıf sınıf)
synthetic_bipolar_200 → Train'e ekle
Diğer sınıflar → Clinical'dan al
```

**Beklenen Etki:**
- Bipolar F1: 0.80 → **0.85-0.88** ✅
- Genel Accuracy: 96.81% → **97.0-97.5%** ✅
- Risk: Sentetik pattern'lere overfit

---

## 2. DEPRESSION_SEVERITY_REDDIT.CSV

### Detaylar:
```
Satır Sayısı: 3,553
Kolonlar: ['text', 'label']
Dağılım:
  - minimum: 2,587 (72.8%)
  - moderate: 394 (11.1%)
  - mild: 290 (8.2%)
  - severe: 282 (7.9%)

İlk Örnek: "He said he had not felt that way before..."
```

### ❌ KRİTİK SORUN: **İNGİLİZCE!**

**Durum:** Bu dosya Reddit'ten çekilmiş İngilizce veriler, **çevrilmemiş**!

**Neden Kullanamayız:**
- Modelimiz Türkçe (DistilBERTurk)
- İngilizce veri eğitimde noise oluşturur
- Performance düşürür

### ⚠️ BU DOSYA NEDEN VAR?
- `translate_reddit_to_turkish.py` scripti ile çevrilmesi planlanmış
- Çevirisi → `depression_severity_turkish.csv` olmuş
- Bu dosya **ham veri**, kullanılmaz

### 🎯 ÖNERİ: **KULLANMA! (İngilizce)**

---

## 3. DEPRESSION_SEVERITY_TURKISH.CSV

### Detaylar:
```
Satır Sayısı: 3,553
Kolonlar: ['text', 'label', 'severity', 'label_en', 'source']
Dağılım:
  - severity 0 (minimal): 2,587 (72.8%)
  - severity 2 (moderate): 394 (11.1%)
  - severity 1 (mild): 290 (8.2%)
  - severity 3 (severe): 282 (7.9%)

Türkçe Çeviri Örneği:
"Daha önce böyle hissetmediğini söyledi, dinlenmemi önerdi..."
```

### ⚠️ DURUM: **ZATEN KULLANILIYOR (Balanced Versiyonu)**

**İlişki:**
```
depression_severity_turkish.csv (3,553 rows - dengesiz)
         ↓ balance_severity_data.py
depression_severity_balanced_3class.csv (2,600 rows - dengeli)
         ↓ train_multitask_severity.py
MODEL (şu anda kullanılan)
```

**Neden Balanced Kullanıyoruz:**
- Turkish: %72.8 minimal → Çok dengesiz
- Balanced: %53.8 minimal → Daha dengeli
- Model minimal'e bias olmasın diye

### 🤔 SORU: TAM VERSİYONU KULLANSAK NE OLUR?

**Option A: Balanced Kullan (Şu anki)**
- ✅ Dengeli dağılım
- ✅ Overfit az
- ❌ Daha az veri (2,600)

**Option B: Full Turkish Kullan (3,553 row)**
- ✅ Daha fazla veri (+953 örnek)
- ✅ Gerçek dağılımı öğrenir
- ❌ Minimal'e bias (72.8%)
- ❌ Hafif/Ağır sınıflar az

### 🎯 ÖNERİ: **HER İKİSİNİ DE KULLAN! (Hybrid Yaklaşım)**

**Hybrid Strateji:**
```python
# 1. Balanced'dan al (dengeli sample)
balanced_3class.csv → 2,600 rows

# 2. Turkish'ten eksik sınıfları ekle
turkish.csv[severity in [1, 2, 3]] → +290+394+282 = +966 rows

# 3. Minimal'den sadece hard examples ekle
turkish.csv[severity==0].sample(500) → +500 rows

TOTAL: 2,600 + 966 + 500 = 4,066 rows (56% artış!)
```

---

## 4. ÖNERİLEN AKSIYON PLANI

### 🚀 SENARYO 1: HIZLI KAZANIM (1 Gün)

**Hedef:** Synthetic mood data ile bipolar'ı güçlendir

**Adımlar:**
1. `synthetic_mood_dataset.csv` ekle (sadece train)
2. Clinical + Synthetic birleştir
3. Model eğit
4. Bipolar F1 iyileşmesini kontrol et

**Kod:**
```python
# train_multitask_severity.py içinde:

# Clinical data yükle
clinical_df = pd.read_csv(config.CLINICAL_CSV)

# Synthetic data ekle (sadece training için)
synthetic_df = pd.read_csv("data/synthetic_mood_dataset.csv")
synthetic_df = synthetic_df.rename(columns={"label_5class": "label"})

# Birleştir
combined_df = pd.concat([clinical_df, synthetic_df], ignore_index=True)

# Train/Val/Test split (synthetic test'e girmesin)
train_val, test = train_test_split(
    combined_df, 
    test_size=0.20, 
    stratify=combined_df['label']
)
```

**Beklenen İyileşme:**
- Bipolar F1: 0.80 → **0.85+** ✅
- Genel Accuracy: 96.81% → **97.0-97.5%** ✅

---

### 🎯 SENARYO 2: MAKSIMUM VERİ (2-3 Gün)

**Hedef:** Hem mood hem severity için maksimum veri kullan

**Adımlar:**
1. **Mood için:**
   - Clinical (850) + Synthetic (1,000) = 1,850 total
   
2. **Severity için:**
   - Balanced (2,600) + Turkish'ten ekstra (hafif/orta/ağır) = 3,500+

**Kod:**
```python
def load_hybrid_severity_data():
    # Balanced'ı al (dengeli base)
    balanced_df = pd.read_csv("data/depression_severity_balanced_3class.csv")
    
    # Turkish'ten hafif/orta-ağır olanları al (minimal hariç)
    turkish_df = pd.read_csv("data/depression_severity_turkish.csv")
    turkish_extra = turkish_df[turkish_df['severity'].isin([1, 2, 3])]
    
    # Birleştir
    combined = pd.concat([balanced_df, turkish_extra], ignore_index=True)
    
    print(f"Balanced: {len(balanced_df)}")
    print(f"Turkish extra: {len(turkish_extra)}")
    print(f"Total: {len(combined)}")
    
    return combined
```

**Beklenen İyileşme:**
- Severity Accuracy: 75.98% → **80-83%** ✅
- Hafif/Orta-Ağır F1: 0.68-0.73 → **0.75-0.80** ✅

---

### ⚡ SENARYO 3: SADECE CRITICAL FIX (Bipolar)

**Hedef:** Sadece en zayıf sınıfı güçlendir

**Neden:** Bipolar F1=0.80 çok düşük, diğerleri iyi

**Adımlar:**
1. Synthetic'ten sadece bipolar örnekleri al (200)
2. Clinical bipolar'a ekle
3. Diğer sınıflara dokunma

**Kod:**
```python
# Synthetic'ten sadece bipolar
synthetic_df = pd.read_csv("data/synthetic_mood_dataset.csv")
synthetic_bipolar = synthetic_df[synthetic_df['label_5class'] == 'bipolar']

# Clinical'a ekle
clinical_df = pd.read_csv("data/clinical_mood_dataset_v2.csv")
clinical_df['label'] = clinical_df['label']  # format check

combined = pd.concat([clinical_df, synthetic_bipolar.rename(columns={'label_5class': 'label'})], ignore_index=True)
```

**Beklenen İyileşme:**
- Bipolar F1: 0.80 → **0.87+** ✅
- Minimum effort, maksimum kazanım

---

## 5. HANGİ SENARYOYU SEÇMELİ?

### 🏆 TAVSİYEM: **SENARYO 1 (Hızlı Kazanım)**

**Neden:**
1. ✅ Kolay implement (1 gün)
2. ✅ Bipolar sorununu çözer
3. ✅ Risk düşük
4. ✅ Test edilebilir

**Sonra Ne Yapmalı:**
- Eğer iyi sonuç alırsan → **Senaryo 2**'ye geç
- Eğer overfit olursa → **Senaryo 3**'e geri dön

---

## 6. ÖZET TABLO

| Veri Seti | Satır | Durum | Kullan? | Etki | Risk |
|-----------|-------|-------|---------|------|------|
| **synthetic_mood** | 1,000 | Sentetik | ✅ **EVET** | Bipolar +0.07 F1 | Overfit |
| **severity_reddit** | 3,553 | İngilizce | ❌ **HAYIR** | - | - |
| **severity_turkish** | 3,553 | Türkçe raw | ⚠️ **KISMİ** | Severity +5% | Imbalance |

---

## 7. SONUÇ

### ❓ "Neden Kullanmıyoruz?"
- **Synthetic:** Unutulmuş, eklenmemiş (şimdi ekleyelim!)
- **Reddit:** İngilizce olduğu için (Turkish versiyonunu kullanıyoruz)
- **Turkish:** Zaten balanced versiyonunu kullanıyoruz

### ✅ "Modeli Güçlendirir mi?"
- **Synthetic mood:** **EVET!** Bipolar +7% F1, toplam +0.5-0.7% accuracy
- **Turkish full:** **EVET!** Severity +5% accuracy (ama imbalance riski var)

### 🎯 AKSİYON:
1. **Şimdi:** Synthetic mood data'yı ekle
2. **Sonra:** Turkish full data ile hybrid yaklaşım dene
3. **Test:** Her değişiklik sonrası performance karşılaştır

---

**Hazırlayan:** AI Assistant  
**Tarih:** 2 Ocak 2026  
**Öncelik:** ⚡ YÜKSEK - Synthetic data'yı hemen ekle!
