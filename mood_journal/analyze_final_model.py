#!/usr/bin/env python3
"""Final model detaylı analiz scripti."""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print('='*60)
print('CLINICAL TEST SET - DETAYLI ANALIZ')
print('='*60)

# Model yukle
model_path = 'models/pipeline-mood-final'
print(f'Model yukleniyor: {model_path}')
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
print(f'Device: {device}')

# Clinical veriyi yukle ve ayni sekilde bol
df = pd.read_csv('data/clinical_mood_dataset.csv')
LABELS = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']
label2id = {l: i for i, l in enumerate(LABELS)}
df['label_id'] = df['label'].map(label2id)

# Ayni split (seed=42)
train_val, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df['label_id'])

print(f'\nTest seti: {len(test_df)} ornek')
print(f'Dagilim: {test_df["label"].value_counts().to_dict()}')

# Tahminler
predictions = []
confidences = []
all_probs = []

for _, row in test_df.iterrows():
    inputs = tokenizer(row['text'], return_tensors='pt', truncation=True, max_length=256).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
    
    pred_idx = probs.argmax()
    predictions.append(pred_idx)
    confidences.append(probs[pred_idx])
    all_probs.append(probs)

actuals = test_df['label_id'].tolist()

# Metrikler
print('\n' + '='*60)
print('OVERALL METRICS')
print('='*60)
acc = accuracy_score(actuals, predictions)
macro_f1 = f1_score(actuals, predictions, average='macro')
weighted_f1 = f1_score(actuals, predictions, average='weighted')

print(f'Accuracy:     {acc:.3f} ({acc*100:.1f}%)')
print(f'Macro F1:     {macro_f1:.3f} ({macro_f1*100:.1f}%)')
print(f'Weighted F1:  {weighted_f1:.3f} ({weighted_f1*100:.1f}%)')
print(f'Mean Conf:    {np.mean(confidences):.3f} ({np.mean(confidences)*100:.1f}%)')

print('\n' + '='*60)
print('PER-CLASS METRICS')
print('='*60)
print(classification_report(actuals, predictions, target_names=LABELS, digits=3))

print('='*60)
print('CONFUSION MATRIX')
print('='*60)
cm = confusion_matrix(actuals, predictions)
header = '            ' + '  '.join([f'{l[:4]:>4}' for l in LABELS])
print(header)
for i, row in enumerate(cm):
    row_str = '  '.join([f'{v:4d}' for v in row])
    print(f'{LABELS[i]:<10}  {row_str}')

# Hatali ornekler
print('\n' + '='*60)
print('HATALI TAHMINLER ANALIZI')
print('='*60)
test_df_reset = test_df.reset_index(drop=True)
errors = []
for i, (actual, pred) in enumerate(zip(actuals, predictions)):
    if actual != pred:
        errors.append({
            'text': test_df_reset.iloc[i]['text'][:80],
            'actual': LABELS[actual],
            'predicted': LABELS[pred],
            'confidence': confidences[i]
        })

print(f'Toplam hata: {len(errors)}/{len(test_df)} ({len(errors)/len(test_df)*100:.1f}%)')
print('\nHatali ornekler:')
for e in errors[:15]:
    print(f'\n  Metin: "{e["text"]}..."')
    print(f'  Gercek: {e["actual"]} | Tahmin: {e["predicted"]} (guven: {e["confidence"]:.1%})')

# Basari degerlendirmesi
print('\n' + '='*60)
print('BASARI DEGERLENDIRMESI')
print('='*60)

print(f'''
+----------------------------------------------------------+
|                  MODEL PERFORMANS KARTI                   |
+----------------------------------------------------------+
|  Metrik          |  Deger    |  Hedef    |  Durum        |
+----------------------------------------------------------+
|  Accuracy        |  {acc*100:5.1f}%   |  > 80%    |  {"BASARILI" if acc > 0.80 else "YETERSIZ":13} |
|  Macro F1        |  {macro_f1*100:5.1f}%   |  > 75%    |  {"BASARILI" if macro_f1 > 0.75 else "YETERSIZ":13} |
|  Weighted F1     |  {weighted_f1*100:5.1f}%   |  > 75%    |  {"BASARILI" if weighted_f1 > 0.75 else "YETERSIZ":13} |
|  Mean Confidence |  {np.mean(confidences)*100:5.1f}%   |  > 70%    |  {"BASARILI" if np.mean(confidences) > 0.70 else "YETERSIZ":13} |
+----------------------------------------------------------+
''')

# Sinif bazli degerlendirme
print('SINIF BAZLI DEGERLENDIRME:')
report = classification_report(actuals, predictions, target_names=LABELS, output_dict=True)
for label in LABELS:
    f1 = report[label]['f1-score']
    status = "MUKEMMEL" if f1 > 0.95 else "COK IYI" if f1 > 0.90 else "IYI" if f1 > 0.80 else "ORTA" if f1 > 0.70 else "ZAYIF"
    print(f'  {label:<12}: F1={f1:.1%} - {status}')

print('\n' + '='*60)
print('SONUC')
print('='*60)
if macro_f1 > 0.90:
    print('MUKEMMEL! Model uretim ortamina hazir.')
elif macro_f1 > 0.80:
    print('COK IYI! Model kullanilabilir, kucuk iyilestirmeler yapilabilir.')
elif macro_f1 > 0.70:
    print('IYI! Model temel ihtiyaclari karsilar, iyilestirme onerilir.')
else:
    print('YETERSIZ! Model iyilestirilmeli.')
