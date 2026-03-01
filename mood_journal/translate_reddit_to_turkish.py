#!/usr/bin/env python3
"""
Reddit Depression Severity verisini Türkçe'ye çevir.
3553 örneği batch halinde çeviriyoruz.
"""

import pandas as pd
from deep_translator import GoogleTranslator
from pathlib import Path
import time
import json
from tqdm import tqdm

# Veriyi yükle
df = pd.read_csv('data/depression_severity_reddit.csv')
print(f"Toplam örnek: {len(df)}")
print(f"Severity dağılımı:\n{df['label'].value_counts()}")

# Çevirici
translator = GoogleTranslator(source='en', target='tr')

# Checkpoint dosyası (yarıda kalırsa devam edebilmek için)
checkpoint_file = Path('data/translation_checkpoint.json')
output_file = Path('data/depression_severity_turkish.csv')

# Önceki checkpoint varsa yükle
if checkpoint_file.exists():
    with open(checkpoint_file, 'r', encoding='utf-8') as f:
        checkpoint = json.load(f)
    translated_texts = checkpoint.get('translated_texts', {})
    start_idx = checkpoint.get('last_idx', 0)
    print(f"Checkpoint bulundu: {len(translated_texts)} örnek çevrilmiş, {start_idx}'dan devam")
else:
    translated_texts = {}
    start_idx = 0

# Çeviri fonksiyonu (rate limit için retry)
def translate_with_retry(text, max_retries=5):
    # Çok uzun metinleri kırp (Google Translate limiti)
    if len(text) > 4500:
        text = text[:4500]
    
    for attempt in range(max_retries):
        try:
            result = translator.translate(text)
            return result
        except Exception as e:
            wait_time = min(2 ** attempt, 30)  # Max 30 saniye bekle
            if attempt < max_retries - 1:
                time.sleep(wait_time)
            else:
                print(f"Çeviri hatası (atlanıyor): {str(e)[:100]}")
                return None  # None döndür, sonra tekrar denenecek

# Batch çeviri
batch_size = 50  # Her 50 örnekte checkpoint kaydet
total = len(df)

print(f"\nÇeviri başlıyor... ({start_idx}/{total})")

for idx in tqdm(range(start_idx, total), initial=start_idx, total=total):
    row = df.iloc[idx]
    text = row['text']
    
    # Daha önce çevrilmiş mi?
    if str(idx) in translated_texts:
        continue
    
    # Çevir
    translated = translate_with_retry(text)
    translated_texts[str(idx)] = translated
    
    # Rate limit için kısa bekleme
    time.sleep(0.3)
    
    # Checkpoint kaydet
    if (idx + 1) % batch_size == 0:
        checkpoint = {
            'translated_texts': translated_texts,
            'last_idx': idx + 1
        }
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        print(f"\nCheckpoint kaydedildi: {idx + 1}/{total}")

# Final çeviri dataframe
df['text_tr'] = [translated_texts.get(str(i), df.iloc[i]['text']) for i in range(len(df))]

# Label mapping (Türkçe)
label_map = {
    'minimum': 'minimal',
    'mild': 'hafif', 
    'moderate': 'orta',
    'severe': 'agir'
}
df['label_tr'] = df['label'].map(label_map)
df['severity'] = df['label'].map({'minimum': 0, 'mild': 1, 'moderate': 2, 'severe': 3})

# Kaydet
df_turkish = df[['text_tr', 'label_tr', 'severity', 'label']].copy()
df_turkish.columns = ['text', 'label', 'severity', 'label_en']
df_turkish['source'] = 'reddit_translated'

df_turkish.to_csv(output_file, index=False, encoding='utf-8')
print(f"\n✅ Türkçe veri kaydedildi: {output_file}")
print(f"Toplam: {len(df_turkish)} örnek")
print(f"\nDağılım:\n{df_turkish['label'].value_counts()}")

# Örnek göster
print("\n" + "="*60)
print("ÖRNEK ÇEVİRİLER")
print("="*60)
for sev in ['minimal', 'hafif', 'orta', 'agir']:
    sample = df_turkish[df_turkish['label'] == sev].iloc[0]
    print(f"\n[{sev.upper()}]")
    print(f"TR: {sample['text'][:150]}...")
