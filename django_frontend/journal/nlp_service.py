"""
NLP Servisi - Django için mood analizi
Model: conditionB_final (%89.06 Accuracy, %89.13 Macro F1)
"""

import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

# Model yolu - conditionB_final (en iyi değerlendirilen model)
BASE_DIR = Path(__file__).parent.parent.parent  # 2209-B klasörü
MODEL_PATH = BASE_DIR / "models" / "conditionB_final"

# Sınıf tanımlamaları
LABELS = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']
LABELS_TR = {
    'anksiyete': 'Anksiyete',
    'bipolar': 'Bipolar',
    'depresyon': 'Depresyon',
    'normal': 'Normal',
    'stres': 'Stres'
}

# Global model ve tokenizer (lazy loading)
_model = None
_tokenizer = None
_device = None


def get_model():
    """Model ve tokenizer'ı lazy load et"""
    global _model, _tokenizer, _device
    
    if _model is None:
        print(f"🧠 NLP modeli yükleniyor: {MODEL_PATH}")
        
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model bulunamadı: {MODEL_PATH}")
        
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        
        _device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _model.to(_device)
        _model.eval()
        
        print(f"✅ Model yüklendi (device: {_device})")
    
    return _model, _tokenizer, _device


def analyze_text(text: str) -> dict:
    """
    Metni analiz et ve sonuçları döndür.
    
    Args:
        text: Analiz edilecek metin
        
    Returns:
        dict: {
            'predicted_class_id': int,
            'predicted_class_label': str,
            'predicted_class_name_tr': str,
            'probabilities': dict,
            'confidence': float
        }
    """
    if not text or not text.strip():
        return {
            'predicted_class_id': None,
            'predicted_class_label': None,
            'predicted_class_name_tr': None,
            'probabilities': {},
            'confidence': 0.0,
            'error': 'Metin boş olamaz'
        }
    
    try:
        model, tokenizer, device = get_model()
        
        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=256,
            padding=True
        ).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
        
        # Sonuçları hazırla
        predicted_idx = probs.argmax()
        predicted_label = LABELS[predicted_idx]
        
        probabilities = {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(LABELS, probs)
        }
        
        return {
            'predicted_class_id': int(predicted_idx),
            'predicted_class_label': predicted_label,
            'predicted_class_name_tr': LABELS_TR[predicted_label],
            'probabilities': probabilities,
            'confidence': round(float(probs[predicted_idx]) * 100, 2)
        }
        
    except Exception as e:
        return {
            'predicted_class_id': None,
            'predicted_class_label': None,
            'predicted_class_name_tr': None,
            'probabilities': {},
            'confidence': 0.0,
            'error': str(e)
        }


def is_model_ready() -> bool:
    """Model yüklenmiş mi kontrol et"""
    return _model is not None


def get_model_info() -> dict:
    """Model bilgilerini döndür"""
    return {
        'model_path': str(MODEL_PATH),
        'model_exists': MODEL_PATH.exists(),
        'labels': LABELS,
        'labels_tr': LABELS_TR,
        'device': _device if _device else 'not loaded',
        'is_loaded': _model is not None
    }
