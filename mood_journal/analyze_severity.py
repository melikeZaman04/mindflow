#!/usr/bin/env python3
"""
🔍 SEVERITY HEAD ANALİZ SCRIPTİ

Bu script:
1. Multi-task modelini yükler
2. Örnek cümleler üzerinde hem mood hem severity tahminleri yapar
3. Gri alan vakalarını test eder
4. Severity head'in gerçekten çalışıp çalışmadığını doğrular

Kullanım:
    python analyze_severity.py
    python analyze_severity.py --model_path models/multitask-severity
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np
from transformers import AutoTokenizer

# Multi-task model import (eğer train_multitask_severity.py'dan)
try:
    from train_multitask_severity import MultiTaskMoodClassifier, MultiTaskConfig
except ImportError:
    print("⚠️ Multi-task model henüz implement edilmemiş.")
    print("   Önce train_multitask_severity.py dosyasını çalıştırın.")
    exit(1)


# =============================================================================
# TEST CÜMLELERİ
# =============================================================================

# Depresyon - Farklı severity seviyeleri
DEPRESSION_SAMPLES = {
    "minimal": [
        "Bazen moralim bozuluyor ama kısa sürede toparlanıyorum.",
        "Ara sıra üzgün hissediyorum, bu normal sanırım.",
        "Bugün biraz keyfim yok ama işlerimi halledebiliyorum.",
    ],
    "hafif": [
        "Son günlerde kendimi daha çok yorgun ve isteksiz hissediyorum.",
        "Motivasyonum düştü, eskisi gibi zevk alamıyorum bazı şeylerden.",
        "İşe gitmek istemiyor muyum artık, ama gidiyorum yine de.",
    ],
    "orta": [
        "Hiçbir şey yapmak istemiyorum, sürekli yorgunum ve umutsuzum.",
        "Uyuyamıyorum, iştahım yok, her şey çok zor geliyor.",
        "Kimseyle konuşmak istemiyorum, kendimi tamamen çekirdek yaptım.",
    ],
    "agir": [
        "Yaşamak istemiyorum artık, her şey anlamsız.",
        "İntihar düşünceleri geliyor, bazen plan bile yapıyorum.",
        "Yataktan çıkamıyorum günlerdir, yemek yiyemiyorum.",
    ]
}

# Gri alan / Sınır vakalar
BORDERLINE_SAMPLES = [
    # Depresyon-normal sınırı
    ("Bazen üzülüyorum ama işe gidiyorum, arkadaşlarımla görüşüyorum.", "depresyon-normal sınırı"),
    ("Hayattan zevk alamıyorum ama rutin devam ediyor.", "hafif depresyon veya normal sıkıntı?"),
    
    # Depresyon-stres sınırı
    ("Çok yorgunum, işler çok yoğun, motivasyonum kalmadı.", "stres mi depresyon mu?"),
    ("Her şey üzerime geliyor, başa çıkamıyorum.", "stres veya depresyon?"),
    
    # Depresyon-anksiyete sınırı
    ("Sürekli endişeleniyorum ve umutsuz hissediyorum.", "anksiyete + depresyon?"),
    ("Gelecekten korkuyorum, hiçbir şeyin iyi olmayacağını düşünüyorum.", "karma durum"),
]

# Diğer sınıflar (severity olmamalı)
OTHER_CLASS_SAMPLES = [
    ("Kalbim çok hızlı çarpıyor, nefes alamıyorum.", "anksiyete"),
    ("Bazen çok enerjik, bazen çok çökkün oluyorum.", "bipolar"),
    ("İş stresi çok fazla, mola verince düzeliyorum.", "stres"),
    ("Hayatımdan memnunum, her şey yolunda.", "normal"),
]


# =============================================================================
# ANALİZ FONKSİYONLARI
# =============================================================================

def load_model(model_path: Path, config: MultiTaskConfig):
    """Model ve tokenizer yükle."""
    print(f"📦 Model yükleniyor: {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model bulunamadı: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = MultiTaskMoodClassifier.from_pretrained_base(
        config.BASE_MODEL,
        num_mood_labels=len(config.MOOD_LABELS),
        num_severity_labels=len(config.SEVERITY_LABELS)
    )
    
    # Load saved weights
    state_dict = torch.load(model_path / "pytorch_model.bin", map_location='cpu')
    model.load_state_dict(state_dict)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()
    
    print(f"✅ Model yüklendi (device: {device})")
    return model, tokenizer, device


def predict(model, tokenizer, text: str, device: str, config: MultiTaskConfig) -> Dict:
    """Tek bir metin için tahmin yap."""
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=config.MAX_LENGTH,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Mood prediction
    mood_probs = torch.softmax(outputs.mood_logits, dim=-1)[0].cpu().numpy()
    mood_pred_idx = mood_probs.argmax()
    mood_pred = config.MOOD_LABELS[mood_pred_idx]
    mood_confidence = mood_probs[mood_pred_idx]
    
    result = {
        'text': text[:100] + '...' if len(text) > 100 else text,
        'mood_prediction': mood_pred,
        'mood_confidence': float(mood_confidence),
        'mood_probs': {label: float(prob) for label, prob in zip(config.MOOD_LABELS, mood_probs)},
    }
    
    # Severity prediction (sadece depresyon ise anlamlı)
    sev_probs = torch.softmax(outputs.severity_logits, dim=-1)[0].cpu().numpy()
    sev_pred_idx = sev_probs.argmax()
    sev_pred = config.SEVERITY_LABELS[sev_pred_idx]
    sev_confidence = sev_probs[sev_pred_idx]
    
    result['severity_prediction'] = sev_pred
    result['severity_confidence'] = float(sev_confidence)
    result['severity_probs'] = {label: float(prob) for label, prob in zip(config.SEVERITY_LABELS, sev_probs)}
    
    return result


def analyze_depression_samples(model, tokenizer, device, config: MultiTaskConfig):
    """Depresyon örneklerini severity'ye göre analiz et."""
    print("\n" + "="*70)
    print("📊 DEPRESYON SEVERITY ANALİZİ")
    print("="*70)
    
    for expected_sev, samples in DEPRESSION_SAMPLES.items():
        print(f"\n🎯 Beklenen Severity: {expected_sev.upper()}")
        print("-"*60)
        
        for text in samples:
            result = predict(model, tokenizer, text, device, config)
            
            mood = result['mood_prediction']
            mood_conf = result['mood_confidence']
            sev = result['severity_prediction']
            sev_conf = result['severity_confidence']
            
            # Doğruluk kontrolü
            mood_correct = "✅" if mood == "depresyon" else "❌"
            sev_correct = "✅" if sev == expected_sev else "⚠️"
            
            print(f"  {mood_correct} Mood: {mood} ({mood_conf:.1%})")
            print(f"  {sev_correct} Severity: {sev} ({sev_conf:.1%}) [Beklenen: {expected_sev}]")
            print(f"     \"{text[:60]}...\"")
            print()


def analyze_borderline_samples(model, tokenizer, device, config: MultiTaskConfig):
    """Gri alan örneklerini analiz et."""
    print("\n" + "="*70)
    print("🔍 GRİ ALAN / SINIR VAKA ANALİZİ")
    print("="*70)
    
    for text, note in BORDERLINE_SAMPLES:
        result = predict(model, tokenizer, text, device, config)
        
        print(f"\n📝 Not: {note}")
        print(f"   \"{text}\"")
        print(f"   → Mood: {result['mood_prediction']} ({result['mood_confidence']:.1%})")
        
        if result['mood_prediction'] == 'depresyon':
            print(f"   → Severity: {result['severity_prediction']} ({result['severity_confidence']:.1%})")
        
        # Top 2 mood olasılıkları
        sorted_probs = sorted(result['mood_probs'].items(), key=lambda x: x[1], reverse=True)
        print(f"   Top-2: {sorted_probs[0][0]} ({sorted_probs[0][1]:.1%}), {sorted_probs[1][0]} ({sorted_probs[1][1]:.1%})")


def analyze_other_classes(model, tokenizer, device, config: MultiTaskConfig):
    """Diğer sınıfları analiz et (severity olmamalı)."""
    print("\n" + "="*70)
    print("🏷️ DİĞER SINIFLAR (Severity N/A olmalı)")
    print("="*70)
    
    for text, expected_class in OTHER_CLASS_SAMPLES:
        result = predict(model, tokenizer, text, device, config)
        
        mood = result['mood_prediction']
        mood_conf = result['mood_confidence']
        sev = result['severity_prediction']
        sev_conf = result['severity_confidence']
        
        correct = "✅" if mood == expected_class else "❌"
        
        print(f"\n  {correct} Beklenen: {expected_class} → Tahmin: {mood} ({mood_conf:.1%})")
        print(f"     \"{text}\"")
        
        # Severity (depresyon değilse anlamsız ama yine de göster)
        if mood == 'depresyon':
            print(f"     ⚠️ Yanlış depresyon tahmini! Severity: {sev} ({sev_conf:.1%})")


def check_severity_head_working(model, config: MultiTaskConfig):
    """Severity head'in gerçekten çalışıp çalışmadığını kontrol et."""
    print("\n" + "="*70)
    print("🔧 SEVERITY HEAD TEKNİK KONTROL")
    print("="*70)
    
    # Model yapısını kontrol et
    print("\n1. Model Yapısı:")
    print(f"   - Encoder: ✅ Mevcut")
    print(f"   - Mood Classifier: ✅ {len(config.MOOD_LABELS)} sınıf")
    
    if hasattr(model, 'severity_classifier'):
        print(f"   - Severity Classifier: ✅ {len(config.SEVERITY_LABELS)} sınıf")
        
        # Parametrelerin learnable olduğunu kontrol et
        sev_params = list(model.severity_classifier.parameters())
        trainable = sum(p.requires_grad for p in sev_params)
        total = len(sev_params)
        print(f"   - Severity parametreleri: {total} (trainable: {trainable})")
        
        if trainable > 0:
            print("   ✅ Severity head eğitilebilir durumda!")
        else:
            print("   ❌ Severity head freeze edilmiş!")
    else:
        print("   ❌ Severity Classifier: YOK!")


def run_analysis(model_path: Path = None):
    """Ana analiz fonksiyonu."""
    config = MultiTaskConfig()
    
    if model_path is None:
        model_path = config.OUTPUT_DIR
    
    try:
        model, tokenizer, device = load_model(model_path, config)
    except Exception as e:
        print(f"\n⚠️ Model yüklenemedi: {e}")
        print("\n📋 Multi-task model henüz eğitilmemiş olabilir.")
        print("   Çözüm: python train_multitask_severity.py")
        return
    
    # Teknik kontrol
    check_severity_head_working(model, config)
    
    # Depresyon analizi
    analyze_depression_samples(model, tokenizer, device, config)
    
    # Gri alan analizi
    analyze_borderline_samples(model, tokenizer, device, config)
    
    # Diğer sınıflar
    analyze_other_classes(model, tokenizer, device, config)
    
    print("\n" + "="*70)
    print("✅ ANALİZ TAMAMLANDI")
    print("="*70)


# =============================================================================
# MEVCUT MODEL İLE HIZLI TEST (Sadece 5-sınıf)
# =============================================================================

def test_current_model():
    """Mevcut pipeline-mood-final modelini test et (severity yok)."""
    from transformers import AutoModelForSequenceClassification
    
    print("\n" + "="*70)
    print("🔍 MEVCUT MODEL TESTİ (pipeline-mood-final, severity YOK)")
    print("="*70)
    
    model_path = Path("models/pipeline-mood-final")
    if not model_path.exists():
        print(f"❌ Model bulunamadı: {model_path}")
        return
    
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()
    
    LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
    
    print("\n📊 Depresyon Örnekleri (Mevcut model - sadece sınıf tahmini):")
    print("-"*60)
    
    all_samples = []
    for sev, samples in DEPRESSION_SAMPLES.items():
        for s in samples:
            all_samples.append((s, sev))
    
    for text, expected_sev in all_samples[:6]:  # İlk 6
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
        
        pred_idx = probs.argmax()
        pred = LABELS[pred_idx]
        conf = probs[pred_idx]
        
        status = "✅" if pred == "depresyon" else "❌"
        print(f"\n{status} Tahmin: {pred} ({conf:.1%}) [Severity olmalı: {expected_sev}]")
        print(f"   \"{text[:70]}...\"")
    
    print("\n⚠️ Mevcut model sadece 5-sınıf tahmin yapıyor.")
    print("   Severity için multi-task modeli eğitmeniz gerekiyor!")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Severity Head Analizi")
    parser.add_argument("--model_path", type=str, default=None, help="Model path")
    parser.add_argument("--test_current", action="store_true", help="Mevcut 5-sınıf modeli test et")
    args = parser.parse_args()
    
    if args.test_current:
        test_current_model()
    else:
        model_path = Path(args.model_path) if args.model_path else None
        run_analysis(model_path)
