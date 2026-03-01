#!/usr/bin/env python3
"""Kaggle verisini 5 mood sınıfına uygun örnekler için analiz et."""

import pandas as pd
from pathlib import Path

# Veriyi yükle
df = pd.read_csv('data/kaggle_turkish_sentiment/labeled.csv')

print("="*60)
print("KAGGLE VERİSİNDEN MOOD SINIFI ÜRETİMİ ANALİZİ")
print("="*60)

# Anahtar kelimeler - Türkçe psikolojik terimler
KEYWORDS = {
    'depresyon': [
        'umutsuz', 'anlamsız', 'değersiz', 'yalnız', 'mutsuz', 'üzgün', 'ağla',
        'kötü hissed', 'istemiyorum', 'yorgun', 'bitkin', 'zevk almıyorum', 
        'enerji yok', 'kalkamıyorum', 'hayat', 'ölmek', 'yaşamak istemiyorum',
        'hiçbir şey', 'boşluk', 'karanlık', 'çaresiz', 'tükenmiş'
    ],
    'anksiyete': [
        'kaygı', 'endişe', 'korku', 'panik', 'tedirgin', 'huzursuz', 
        'kalbim çarpıyor', 'nefes alamıyorum', 'titreme', 'gergin', 
        'korkuyorum', 'ya olursa', 'telaş', 'sıkıntı', 'bunaltı',
        'fobia', 'takıntı', 'obsesif'
    ],
    'stres': [
        'stres', 'baskı', 'yetişmiyor', 'sıkıştım', 'bunaldım', 'başım ağrıyor',
        'uyuyamıyorum', 'iş yoğun', 'teslim tarihi', 'deadline', 'çok iş var',
        'yetişemiyorum', 'zaman yok', 'acele', 'koştur', 'yoğunluk'
    ],
    'bipolar': [
        'bir gün', 'ertesi gün', 'bazen çok', 'bazen hiç', 'dalgalan', 
        'inişli çıkışlı', 'bir an', 'sonra birden', 'mod değişiyor',
        'enerjik sonra yorgun', 'mutlu sonra üzgün'
    ]
}

def check_keywords(text, keywords):
    """Metinde anahtar kelimeleri ara."""
    text_lower = str(text).lower()
    matches = [kw for kw in keywords if kw in text_lower]
    return len(matches) > 0, matches

def classify_text(text, sentiment):
    """Metni 5-sınıf mood'a sınıflandır."""
    text_lower = str(text).lower()
    
    # Önce sentiment'e göre filtrele
    if sentiment == 'Notr':
        return 'normal', []
    
    if sentiment == 'Positive':
        # Pozitif metinlerin çoğu normal
        return 'normal', []
    
    # Negative metinleri analiz et
    if sentiment == 'Negative':
        # Anahtar kelime kontrolü
        for mood, keywords in KEYWORDS.items():
            has_match, matches = check_keywords(text, keywords)
            if has_match:
                return mood, matches
        
        # Eşleşme yoksa genel negative
        return 'negative_unclassified', []
    
    return 'unknown', []

# Analiz
print("\n📊 Sentiment Dağılımı:")
print(df['label'].value_counts())

# Negative verileri detaylı analiz
neg_df = df[df['label'] == 'Negative'].copy()
print(f"\n🔍 Negative örnekler ({len(neg_df)} adet) analiz ediliyor...")

results = []
for idx, row in neg_df.iterrows():
    mood, matches = classify_text(row['text'], row['label'])
    results.append({
        'text': row['text'],
        'original_label': row['label'],
        'mood_class': mood,
        'keywords_found': ', '.join(matches) if matches else ''
    })

results_df = pd.DataFrame(results)

print("\n📈 Mood Sınıfı Dağılımı (Negative veriden):")
mood_counts = results_df['mood_class'].value_counts()
for mood, count in mood_counts.items():
    pct = count / len(results_df) * 100
    print(f"   {mood}: {count} ({pct:.1f}%)")

# Her sınıftan örnek göster
print("\n" + "="*60)
print("ÖRNEK METİNLER")
print("="*60)

for mood in ['depresyon', 'anksiyete', 'stres', 'bipolar']:
    samples = results_df[results_df['mood_class'] == mood].head(5)
    print(f"\n🏷️ {mood.upper()} ({len(results_df[results_df['mood_class'] == mood])} örnek):")
    for _, row in samples.iterrows():
        text = row['text'][:120] + "..." if len(row['text']) > 120 else row['text']
        print(f"   [{row['keywords_found']}]")
        print(f"   {text}")
        print()

# Özet
print("\n" + "="*60)
print("ÖZET VE ÖNERİ")
print("="*60)

dep_count = len(results_df[results_df['mood_class'] == 'depresyon'])
anx_count = len(results_df[results_df['mood_class'] == 'anksiyete'])
str_count = len(results_df[results_df['mood_class'] == 'stres'])
bip_count = len(results_df[results_df['mood_class'] == 'bipolar'])
unclass_count = len(results_df[results_df['mood_class'] == 'negative_unclassified'])

print(f"""
Keyword-based pseudo-labeling sonuçları:
  - Depresyon: {dep_count} örnek
  - Anksiyete: {anx_count} örnek
  - Stres: {str_count} örnek
  - Bipolar: {bip_count} örnek
  - Sınıflandırılamayan Negative: {unclass_count} örnek

Normal sınıfı için kullanılabilir:
  - Positive: {len(df[df['label'] == 'Positive'])} örnek
  - Notr: {len(df[df['label'] == 'Notr'])} örnek
""")
