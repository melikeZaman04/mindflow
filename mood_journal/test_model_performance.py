#!/usr/bin/env python3
"""Mevcut NLP modelinin performansını test et ve analiz et."""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("="*60)
print("NLP MODEL PERFORMANS ANALİZİ")
print("="*60)

# Model yükle
model_path = Path('models/mood-5class-hybrid')
LABELS = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']

if not model_path.exists():
    print("❌ Model bulunamadı!")
    exit(1)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"📱 Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(str(model_path))
model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
model.to(device)
model.eval()
print("✅ Model yüklendi!")

# ============================================================================
# 1. Basit Test Örnekleri
# ============================================================================
print("\n" + "="*60)
print("1. BASİT TEST ÖRNEKLERİ")
print("="*60)

test_samples = [
    # Depresyon
    ("Her şey çok anlamsız geliyor, hiçbir şey yapmak istemiyorum", "depresyon"),
    ("Kendimi değersiz hissediyorum, kimse beni anlamıyor", "depresyon"),
    ("Umutsuzum, hiçbir şeyden zevk alamıyorum", "depresyon"),
    
    # Anksiyete
    ("Yarınki toplantı için çok endişeleniyorum, kalbim çarpıyor", "anksiyete"),
    ("Sürekli kötü bir şey olacak diye korkuyorum", "anksiyete"),
    ("Panik atak geçiriyorum, nefes alamıyorum", "anksiyete"),
    
    # Stres
    ("İş yoğunluğu çok fazla, yetişemiyorum, bunaldım", "stres"),
    ("Teslim tarihi yarın, başım çok ağrıyor", "stres"),
    ("Her şey acil, öncelik belirleyemiyorum", "stres"),
    
    # Bipolar
    ("Dün çok enerjiktim bugün yerden kalkamıyorum", "bipolar"),
    ("Bazen kendimi süper güçlü hissediyorum, bazen hiç", "bipolar"),
    ("Bir gün her şeyi yapabiliyorum, ertesi gün hiçbir şey", "bipolar"),
    
    # Normal
    ("Bugün güzel bir gün geçirdim, her şey yolunda", "normal"),
    ("Ailemle güzel vakit geçirdim, huzurluyum", "normal"),
    ("İşler yolunda, kendimi iyi hissediyorum", "normal"),
]

def predict(text):
    """Tek bir metin için tahmin yap."""
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
    pred_idx = probs.argmax()
    return LABELS[pred_idx], probs[pred_idx], probs

correct = 0
predictions = []
actuals = []

for text, expected in test_samples:
    pred_label, conf, probs = predict(text)
    predictions.append(pred_label)
    actuals.append(expected)
    
    match = "✅" if pred_label == expected else "❌"
    if pred_label == expected:
        correct += 1
    
    print(f"{match} \"{text[:50]}...\"")
    print(f"   Beklenen: {expected} | Tahmin: {pred_label} ({conf:.1%})")

print(f"\n📊 Basit Test Doğruluğu: {correct}/{len(test_samples)} = {correct/len(test_samples):.0%}")

# ============================================================================
# 2. Clinical Dataset ile Değerlendirme
# ============================================================================
print("\n" + "="*60)
print("2. CLİNİCAL DATASET DEĞERLENDİRMESİ")
print("="*60)

clinical_path = Path('data/clinical_mood_dataset.csv')
if clinical_path.exists():
    df = pd.read_csv(clinical_path)
    
    # Tahminler
    all_preds = []
    all_probs = []
    
    for text in df['text']:
        pred_label, conf, probs = predict(text)
        all_preds.append(pred_label)
        all_probs.append(probs)
    
    df['predicted'] = all_preds
    df['correct'] = df['label'] == df['predicted']
    
    accuracy = df['correct'].mean()
    print(f"\n📊 Clinical Dataset Accuracy: {accuracy:.1%}")
    
    print("\n📋 Classification Report:")
    print(classification_report(df['label'], df['predicted'], target_names=LABELS))
    
    # Sınıf bazında hata analizi
    print("\n❌ Sınıf Bazında Hatalar:")
    for label in LABELS:
        subset = df[df['label'] == label]
        wrong = subset[~subset['correct']]
        print(f"\n   {label.upper()} ({len(subset)} örnek, {len(wrong)} hata):")
        if len(wrong) > 0:
            wrong_preds = wrong['predicted'].value_counts()
            for pred, count in wrong_preds.items():
                print(f"      → {pred}: {count} kez yanlış tahmin")
else:
    print("Clinical dataset bulunamadı!")

# ============================================================================
# 3. Zor Örnekler (Boundary Cases)
# ============================================================================
print("\n" + "="*60)
print("3. ZOR ÖRNEKLER (BOUNDARY CASES)")
print("="*60)

boundary_samples = [
    # Karışık belirtiler
    ("Çok yorgunum ama uyuyamıyorum, endişelerim var", "karışık: stres+anksiyete"),
    ("Bazen çok mutluyum ama genel olarak umutsuzum", "karışık: bipolar+depresyon"),
    ("İş stresi yüzünden panik atak geçirdim", "karışık: stres+anksiyete"),
    
    # Belirsiz ifadeler
    ("Bugün farklı hissediyorum", "belirsiz"),
    ("Bilmiyorum ne hissettiğimi", "belirsiz"),
    
    # Günlük normal ifadeler
    ("Bugün işe gittim, akşam eve döndüm", "normal"),
    ("Yemek yedim, ders çalıştım", "normal"),
]

print("\nZor örneklerde model davranışı:")
for text, note in boundary_samples:
    pred_label, conf, probs = predict(text)
    print(f"\n📝 \"{text}\"")
    print(f"   Not: {note}")
    print(f"   Tahmin: {pred_label} ({conf:.1%})")
    
    # Top 3 skor
    sorted_idx = np.argsort(probs)[::-1][:3]
    print("   Top 3:", end=" ")
    for idx in sorted_idx:
        print(f"{LABELS[idx]}:{probs[idx]:.1%}", end=" | ")
    print()

# ============================================================================
# 4. İyileştirme Önerileri
# ============================================================================
print("\n" + "="*60)
print("4. İYİLEŞTİRME ÖNERİLERİ")
print("="*60)

print("""
🔧 MODEL İYİLEŞTİRME STRATEJİLERİ:

1. VERİ ARTIRMA (Data Augmentation):
   - Mevcut: ~792 clinical + ~1000 synthetic = ~1800 örnek
   - Hedef: 3000-5000 dengeli örnek
   - Yöntem: Paraphrase, back-translation, synonym replacement

2. DAHA FAZLA GERÇEK VERİ:
   - Kaggle negative verilerinden mood etiketleme
   - Türkçe psikoloji forumlarından veri toplama
   - Akademik makalelerden örnek cümleler

3. MODEL MİMARİSİ:
   - Mevcut: DistilBERTurk (66M parametre)
   - Alternatif: BERTurk-base (110M) - daha güçlü
   - Alternatif: XLM-RoBERTa-base - çok dilli

4. EĞİTİM TEKNİKLERİ:
   - Focal Loss (nadir sınıflar için)
   - Label Smoothing (aşırı güven önleme)
   - Curriculum Learning (kolaydan zora)
   - Cross-validation (daha güvenilir metrik)

5. HİBRİT YAKLAŞIM:
   - BERT + Keyword scoring (mevcut)
   - Ensemble: Birden fazla model birleştirme
   - Rule-based post-processing

6. THRESHOLD OPTİMİZASYONU:
   - Düşük güvenli tahminlerde "belirsiz" döndür
   - Sınıf bazlı threshold ayarlama
""")

print("="*60)
print("ANALİZ TAMAMLANDI")
print("="*60)
