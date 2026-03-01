#!/usr/bin/env python3
"""
Mevcut modeli yeni borderline ve zorlaştırılmış örnekler üzerinde test et.
Amaç: Yeni verilerin modeli ne kadar zorladığını görmek.
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print('='*60)
print('MEVCUT MODEL vs YENİ ZOR VERİ TESTİ')
print('='*60)

# Model yükle
model_path = 'models/pipeline-mood-final'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

LABELS = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']
label2id = {l: i for i, l in enumerate(LABELS)}

# Yeni veriyi yükle
df = pd.read_csv('data/clinical_mood_dataset_v2.csv')

# Yeni eklenen örnekleri filtrele
new_normal = df[df['source'] == 'hardened_normal']
borderline = df[df['source'] == 'borderline_cases']

def predict(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
    pred_idx = probs.argmax()
    return LABELS[pred_idx], probs[pred_idx], probs

# ============================================================
# 1. ZORLAŞTIRILMIŞ NORMAL ÖRNEKLERİ TEST ET
# ============================================================
print(f"\n{'='*60}")
print("1. ZORLAŞTIRILMIŞ NORMAL ÖRNEKLERİ ({} örnek)".format(len(new_normal)))
print('='*60)

normal_correct = 0
normal_errors = []

for _, row in new_normal.iterrows():
    pred, conf, probs = predict(row['text'])
    actual = row['label']
    
    if pred == actual:
        normal_correct += 1
    else:
        normal_errors.append({
            'text': row['text'],
            'actual': actual,
            'predicted': pred,
            'confidence': conf,
            'all_probs': probs
        })

print(f"Doğruluk: {normal_correct}/{len(new_normal)} ({normal_correct/len(new_normal)*100:.1f}%)")
print(f"Hatalar: {len(normal_errors)}")

if normal_errors:
    print("\nHatalı tahminler:")
    for e in normal_errors:
        print(f"\n  '{e['text'][:70]}...'")
        print(f"  Gerçek: {e['actual']} | Tahmin: {e['predicted']} ({e['confidence']:.1%})")
        print(f"  Olasılıklar: " + ", ".join([f"{LABELS[i]}:{p:.1%}" for i, p in enumerate(e['all_probs'])]))

# ============================================================
# 2. BORDERLINE ÖRNEKLERİ TEST ET
# ============================================================
print(f"\n{'='*60}")
print("2. BORDERLINE ÖRNEKLER ({} örnek)".format(len(borderline)))
print('='*60)

borderline_correct = 0
borderline_errors = []

for _, row in borderline.iterrows():
    pred, conf, probs = predict(row['text'])
    actual = row['label']
    note = row['borderline_note']
    
    # Sonuçları kategorize et
    result = {
        'text': row['text'],
        'actual': actual,
        'predicted': pred,
        'confidence': conf,
        'note': note,
        'all_probs': probs
    }
    
    if pred == actual:
        borderline_correct += 1
        result['status'] = '✅'
    else:
        result['status'] = '❌'
        borderline_errors.append(result)
    
    # Tüm borderline sonuçları göster
    print(f"\n[{result['status']}] {row['text'][:60]}...")
    print(f"    Not: {note}")
    print(f"    Gerçek: {actual} | Tahmin: {pred} ({conf:.1%})")
    # En yüksek 3 olasılık
    sorted_probs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]
    prob_str = ", ".join([f"{LABELS[i]}:{p:.1%}" for i, p in sorted_probs])
    print(f"    Top-3: {prob_str}")

print(f"\n{'='*60}")
print(f"BORDERLINE ÖZET: {borderline_correct}/{len(borderline)} doğru ({borderline_correct/len(borderline)*100:.1f}%)")
print('='*60)

# ============================================================
# 3. GENEL DEĞERLENDİRME
# ============================================================
print(f"\n{'='*60}")
print("GENEL DEĞERLENDİRME")
print('='*60)

total_new = len(new_normal) + len(borderline)
total_correct = normal_correct + borderline_correct
total_acc = total_correct / total_new

print(f"""
+----------------------------------------------------------+
|           YENİ VERİ ÜZERİNDE MODEL PERFORMANSI            |
+----------------------------------------------------------+
|  Kategori             |  Doğruluk  |  Hata Sayısı        |
+----------------------------------------------------------+
|  Zorlaştırılmış Normal|  {normal_correct:2d}/{len(new_normal):2d} ({normal_correct/len(new_normal)*100:5.1f}%)  |  {len(normal_errors):2d} hata             |
|  Borderline Vakalar   |  {borderline_correct:2d}/{len(borderline):2d} ({borderline_correct/len(borderline)*100:5.1f}%)  |  {len(borderline_errors):2d} hata             |
+----------------------------------------------------------+
|  TOPLAM               |  {total_correct:2d}/{total_new:2d} ({total_acc*100:5.1f}%)  |  {len(normal_errors)+len(borderline_errors):2d} hata             |
+----------------------------------------------------------+
""")

# Yorum
if total_acc > 0.85:
    print("✅ Model zor verilerde de iyi performans gösteriyor!")
elif total_acc > 0.70:
    print("⚠️ Model zor verilerde zorlanıyor - yeniden eğitim faydalı olabilir.")
else:
    print("❌ Model zor verilerde yetersiz - yeniden eğitim gerekli!")

# Borderline hatalarında pattern analizi
if borderline_errors:
    print(f"\n{'='*60}")
    print("HATA PATTERNİ ANALİZİ")
    print('='*60)
    
    error_patterns = {}
    for e in borderline_errors:
        pattern = f"{e['actual']} → {e['predicted']}"
        if pattern not in error_patterns:
            error_patterns[pattern] = []
        error_patterns[pattern].append(e['note'])
    
    for pattern, notes in error_patterns.items():
        print(f"\n{pattern}: {len(notes)} hata")
        for note in notes:
            print(f"  - {note}")
