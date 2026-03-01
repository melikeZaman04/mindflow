"""Mevcut veri setlerini analiz et ve karşılaştır."""
import pandas as pd
import os

print("=" * 60)
print(" VERİ SETLERİ ANALİZİ")
print("=" * 60)

datasets = {
    'clinical_v1': 'data/clinical_mood_dataset_backup.csv',
    'clinical_v2': 'data/clinical_mood_dataset_v2.csv', 
    'clinical_v3': 'data/clinical_mood_dataset.csv',
    'synthetic': 'data/synthetic_mood_dataset.csv',
}

results = []

for name, path in datasets.items():
    print(f"\n{'=' * 60}")
    print(f" {name.upper()}")
    print(f"{'=' * 60}")
    
    if not os.path.exists(path):
        print(f"   Dosya bulunamadı: {path}")
        continue
    
    try:
        df = pd.read_csv(path)
        
        info = {
            'Dataset': name,
            'Toplam': len(df),
            'Ortalama Uzunluk': df['text'].str.len().mean()
        }
        
        print(f"    Toplam: {len(df)} örnek")
        print(f"    Ortalama uzunluk: {df['text'].str.len().mean():.0f} karakter")
        print(f"    Min-Max: {df['text'].str.len().min()}-{df['text'].str.len().max()} karakter")
        
        if 'label' in df.columns:
            print(f"\n    Sınıf Dağılımı:")
            dist = df['label'].value_counts()
            for label, count in dist.items():
                pct = count / len(df) * 100
                print(f"      {label:12s}: {count:4d} ({pct:5.1f}%)")
                info[label] = count
            
            # Dengesizlik skoru
            max_count = dist.max()
            min_count = dist.min()
            imbalance = max_count / min_count
            print(f"\n   ⚖️  Dengesizlik oranı: {imbalance:.2f}x")
            info['Imbalance'] = imbalance
        
        # Örnek metinler
        print(f"\n   Örnek metinler:")
        for i, row in df.head(2).iterrows():
            label = row.get('label', 'N/A')
            text = row['text'][:80] + '...' if len(row['text']) > 80 else row['text']
            print(f"      [{label}] {text}")
        
        results.append(info)
        
    except Exception as e:
        print(f"    Hata: {e}")

# Özet tablo
print(f"\n{'=' * 60}")
print(" ÖZET KARŞILAŞTIRMA")
print("=" * 60)

df_summary = pd.DataFrame(results)
if not df_summary.empty:
    print(df_summary.to_string(index=False))

print(f"\n{'=' * 60}")
print(" ÖNERİLER")
print("=" * 60)
print("""
1. Clinical V3 (792 örnekli, boundary examples içeren) → Ana veri seti
2. Synthetic (1000 örnekli) → Augmentation için
3. Kaggle (49K) → Sentiment ama domain mismatch var, dikkatli kullan

ABLATION STUDY PLANI:
- Baseline: Sadece Clinical V3
- Test 1: Clinical V3 + Synthetic
- Test 2: Clinical V3 + Kaggle subset (dengelenmiş)
- Test 3: Clinical V3 + Synthetic + Kaggle subset
""")
