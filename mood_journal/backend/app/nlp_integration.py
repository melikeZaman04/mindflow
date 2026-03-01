"""NLP Integration for Mood Journal Backend.

Bu modül eğitilmiş hibrit mood modelini yükler ve
FastAPI backend için analiz fonksiyonu sağlar.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Model path - hibrit mood modeli
MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "mood-5class-hybrid"

# Global değişkenler
_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForSequenceClassification] = None
_device: Optional[torch.device] = None

# Label mapping
LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
LABELS_TR = {
    "anksiyete": "Anksiyete",
    "bipolar": "Bipolar",
    "depresyon": "Depresyon",
    "normal": "Normal",
    "stres": "Stres"
}


def load_model() -> bool:
    """Hibrit mood modelini yükle.
    
    Returns:
        bool: Model başarıyla yüklendiyse True
    """
    global _tokenizer, _model, _device
    
    try:
        if not MODEL_PATH.exists():
            print(f"⚠️ Model bulunamadı: {MODEL_PATH}")
            return False
        
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"📱 Device: {_device}")
        
        _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        _model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
        _model.to(_device)
        _model.eval()
        
        print(f"✅ Model yüklendi: {MODEL_PATH}")
        return True
        
    except Exception as e:
        print(f"❌ Model yüklenemedi: {e}")
        return False


def analyze_text(text: str) -> Dict[str, Any]:
    """Metni analiz et ve tahmin sonuçlarını döndür.
    
    Args:
        text: Analiz edilecek metin
        
    Returns:
        Tahmin sonuçları dictionary
    """
    global _tokenizer, _model, _device
    
    # Model yüklü değilse yükle
    if _model is None or _tokenizer is None:
        if not load_model():
            # Fallback: basit sonuç döndür
            return {
                "predicted_class_id": 3,  # normal
                "predicted_class_label": "normal",
                "predicted_class_name_tr": "Normal",
                "probabilities": {label: 0.2 for label in LABELS},
                "error": "Model yüklenemedi"
            }
    
    try:
        # Tokenize
        inputs = _tokenizer(
            text,
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(_device) for k, v in inputs.items()}
        
        # Inference
        with torch.no_grad():
            outputs = _model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]
        
        # En yüksek olasılıklı sınıf
        predicted_id = torch.argmax(probs).item()
        predicted_label = LABELS[predicted_id]
        
        # Sonuçları hazırla
        probabilities = {LABELS[i]: round(probs[i].item() * 100, 2) for i in range(len(LABELS))}
        
        return {
            "predicted_class_id": predicted_id,
            "predicted_class_label": predicted_label,
            "predicted_class_name_tr": LABELS_TR[predicted_label],
            "probabilities": probabilities,
            "confidence": round(probs[predicted_id].item() * 100, 2)
        }
        
    except Exception as e:
        print(f"❌ Analiz hatası: {e}")
        return {
            "predicted_class_id": 3,
            "predicted_class_label": "normal",
            "predicted_class_name_tr": "Normal",
            "probabilities": {label: 20.0 for label in LABELS},
            "error": str(e)
        }


# Modülü import ederken yüklemeye çalış
try:
    load_model()
except Exception:
    pass
