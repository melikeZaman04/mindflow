"""Gerçek veri setlerinin kullanım analizi."""
import pandas as pd
import os

print("=" * 80)
print("📦 VERİ SETLERİ KULLANIM ANALİZİ")
print("=" * 80)

files = {
    "KULLANILIYOR": {
        "clinical_mood_dataset_v2.csv": "Multitask modelinde ana mood verisi (850 örnek)",
        "synthetic_mood_dataset.csv": "Multitask modelinde augmentation (1000 örnek)",
        "depression_severity_balanced_3class.csv": "Multitask modelinde severity data (2600 örnek)",
    },
    "KULLANILMIYOR": {
        "clinical_mood_dataset.csv": "V3 - Aynı V1 ile (792 örnek)",
        "clinical_mood_dataset_backup.csv": "V1 - Orijinal DSM-5 (792 örnek)",
        "depression_severity_balanced.csv": "4-class severity (kullanılmadı)",
        "depression_severity_reddit.csv": "Reddit severity data (işlenmemiş)",
        "depression_severity_turkish.csv": "Turkish severity data (işlenmemiş)",
        "kaggle_turkish_sentiment/labeled.csv": "Kaggle 49K sentiment (domain mismatch)",
    }
}

for status, file_dict in files.items():
    print(f"\n{'=' * 80}")
    print(f"{'✅' if status == 'KULLANILIYOR' else '❌'} {status}")
    print("=" * 80)
    
    for filename, description in file_dict.items():
        filepath = f"data/{filename}"
        
        print(f"\n📄 {filename}")
        print(f"   💬 {description}")
        
        if not os.path.exists(filepath):
            print(f"   ⚠️  Dosya bulunamadı!")
            continue
        
        try:
            df = pd.read_csv(filepath)
            print(f"   📊 Boyut: {len(df)} satır x {len(df.columns)} kolon")
            print(f"   📏 Ortalama: {df['text'].str.len().mean():.0f} karakter")
            
            # Label kolonu varsa
            label_col = None
            for col in ['label', 'label_5class', 'severity_label']:
                if col in df.columns:
                    label_col = col
                    break
            
            if label_col:
                print(f"   🏷️  Sınıflar ({label_col}):")
                dist = df[label_col].value_counts()
                for label, count in dist.items():
                    print(f"      {str(label):15s}: {count:5d} ({count/len(df)*100:5.1f}%)")
            
            # İlk örnek
            if 'text' in df.columns:
                sample = df['text'].iloc[0]
                sample = sample[:70] + '...' if len(sample) > 70 else sample
                print(f"   📝 Örnek: {sample}")
                
        except Exception as e:
            print(f"   ❌ Okuma hatası: {e}")

print(f"\n{'=' * 80}")
print("📊 MULTITASK MODELİNDE KULLANILAN VERİ KOMBİNASYONU")
print("=" * 80)
print("""
Mevcut train_multitask_severity.py kullanımı:

1️⃣  clinical_mood_dataset_v2.csv (850 örnek)
    → Mood classification için ana veri
    → 5 sınıf: depresyon, anksiyete, stres, bipolar, normal
    
2️⃣  synthetic_mood_dataset.csv (1000 örnek)
    → Mood augmentation
    → Template-based synthetic data
    
3️⃣  depression_severity_balanced_3class.csv (2600 örnek)
    → Severity classification (3 sınıf: minimal, hafif, orta_agir)
    → Sadece depresyon örnekleri için
    
TOPLAM: 4450 örnek
- Mood için: 850 + 1000 = 1850 örnek
- Severity için: 2600 örnek

SONUÇ:
- Mood F1: 0.8487 ✅ İYİ
- Severity F1: 0.4165 ❌ KÖTÜ (hafif sınıfı tahmin edilmiyor)
""")

print("=" * 80)
print("💡 KULLANILMAYAN AMA POTANSİYEL FAYDALI VERİLER")
print("=" * 80)
print("""
1. clinical_mood_dataset_backup.csv (V1 - 792 örnek)
   → DSM-5 based, yüksek kalite
   → V2'de ek 58 örnek var
   → Fayda: ✅ Kullanılabilir (deduplicate edilmeli)

2. clinical_mood_dataset.csv (V3 - 792 örnek) 
   → V1 ile aynı (boundary examples eklenmiş ama dosya aynı)
   → Fayda: ❓ V1 ile aynı görünüyor

3. kaggle_turkish_sentiment/labeled.csv (49K)
   → Sentiment classification (positive/negative)
   → Domain mismatch (e-commerce reviews vs psychological text)
   → Fayda: ⚠️ Dikkatli kullan, belki transfer learning için

4. depression_severity_reddit.csv + turkish.csv
   → İşlenmemiş severity data
   → Fayda: ❌ Severity task zaten başarısız, atlayalım
""")
