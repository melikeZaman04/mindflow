#!/usr/bin/env python3
"""
Hibrit Mood Classification Training Pipeline

3 Aşamalı Eğitim:
1. Sentiment Model (Kaggle 49K) - Türkçe duygu anlama
2. Mood Model (Sentetik 1000 + Manual) - 5 sınıf transfer learning
3. Hibrit Inference - Model + Keywords

Kullanım:
    python train_hybrid_mood_pipeline.py --stage 1  # Sentiment model
    python train_hybrid_mood_pipeline.py --stage 2  # Mood model  
    python train_hybrid_mood_pipeline.py --stage 3  # Test & Evaluate
    python train_hybrid_mood_pipeline.py --stage all  # Hepsini çalıştır
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    # Paths
    KAGGLE_CSV = Path("data/kaggle_turkish_sentiment/labeled.csv")
    CLINICAL_CSV = Path("data/clinical_mood_dataset.csv")  # DSM-5 based
    SYNTHETIC_CSV = Path("data/synthetic_mood_dataset.csv")
    MANUAL_CSV = Path("mood_nlp_dataset_template.csv")
    
    # Model paths
    BASE_MODEL = "dbmdz/distilbert-base-turkish-cased"
    SENTIMENT_MODEL_DIR = Path("models/sentiment-turkish")
    MOOD_MODEL_DIR = Path("models/mood-5class-hybrid")
    
    # Training params
    SEED = 42
    MAX_LENGTH = 256
    
    # Sentiment training
    SENTIMENT_EPOCHS = 3
    SENTIMENT_BATCH_SIZE = 16
    SENTIMENT_LR = 2e-5
    
    # Mood training
    MOOD_EPOCHS = 10
    MOOD_BATCH_SIZE = 8
    MOOD_LR = 1e-5  # Lower LR for fine-tuning
    
    # Labels
    SENTIMENT_LABELS = ["negative", "notr", "positive"]
    MOOD_LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]

# =============================================================================
# STAGE 1: SENTIMENT MODEL TRAINING
# =============================================================================

def load_kaggle_data(config: Config) -> DatasetDict:
    """Kaggle sentiment verisini yükle ve hazırla."""
    logger.info(f"Loading Kaggle data from {config.KAGGLE_CSV}")
    
    df = pd.read_csv(config.KAGGLE_CSV)
    
    # Normalize labels
    df['label'] = df['label'].str.strip().str.lower()
    df['text'] = df['text'].astype(str)
    
    # Filter valid labels
    valid_labels = set(config.SENTIMENT_LABELS)
    df = df[df['label'].isin(valid_labels)].copy()
    
    # Create label mapping
    label2id = {label: i for i, label in enumerate(config.SENTIMENT_LABELS)}
    df['label_id'] = df['label'].map(label2id)
    
    logger.info(f"Loaded {len(df)} samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.1, random_state=config.SEED, stratify=df['label_id']
    )
    
    # Convert to Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df[['text', 'label_id']].reset_index(drop=True))
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset
    }), label2id

def train_sentiment_model(config: Config):
    """Aşama 1: Kaggle verisiyle sentiment modeli eğit."""
    logger.info("="*60)
    logger.info("STAGE 1: Training Sentiment Model")
    logger.info("="*60)
    
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    datasets, label2id = load_kaggle_data(config)
    id2label = {v: k for k, v in label2id.items()}
    
    # Compute class weights for imbalanced data
    train_labels = datasets['train']['label_id']
    class_weights = compute_class_weight(
        'balanced', 
        classes=np.unique(train_labels), 
        y=train_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.SENTIMENT_LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized_datasets = datasets.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.rename_column("label_id", "labels")
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Metrics
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            'accuracy': accuracy_score(labels, preds),
            'macro_f1': f1_score(labels, preds, average='macro'),
        }
    
    # Custom Trainer with class weights
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(config.SENTIMENT_MODEL_DIR / "checkpoints"),
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        learning_rate=config.SENTIMENT_LR,
        per_device_train_batch_size=config.SENTIMENT_BATCH_SIZE,
        per_device_eval_batch_size=config.SENTIMENT_BATCH_SIZE,
        num_train_epochs=config.SENTIMENT_EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.SEED,
    )
    
    # Trainer
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save
    config.SENTIMENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.SENTIMENT_MODEL_DIR))
    tokenizer.save_pretrained(str(config.SENTIMENT_MODEL_DIR))
    
    # Evaluate
    logger.info("Final evaluation:")
    eval_results = trainer.evaluate()
    logger.info(f"Results: {eval_results}")
    
    # Detailed report
    preds = trainer.predict(tokenized_datasets['validation'])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = preds.label_ids
    
    print("\n" + "="*60)
    print("SENTIMENT MODEL - CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=config.SENTIMENT_LABELS))
    
    logger.info(f"Model saved to {config.SENTIMENT_MODEL_DIR}")
    return model, tokenizer

# =============================================================================
# STAGE 2: MOOD MODEL TRAINING (Transfer Learning)
# =============================================================================

def load_mood_data(config: Config) -> DatasetDict:
    """Klinik + sentetik + manual mood verisini yükle."""
    logger.info("Loading mood training data...")
    
    dfs = []
    
    # Klinik veri (DSM-5 based) - PRIMARY SOURCE
    if config.CLINICAL_CSV.exists():
        clin_df = pd.read_csv(config.CLINICAL_CSV)
        clin_df['source'] = 'clinical'
        dfs.append(clin_df[['text', 'label', 'source']])
        logger.info(f"Clinical DSM-5 data: {len(clin_df)} samples")
    
    # Sentetik veri (opsiyonel)
    if config.SYNTHETIC_CSV.exists() and not config.CLINICAL_CSV.exists():
        syn_df = pd.read_csv(config.SYNTHETIC_CSV)
        syn_df = syn_df.rename(columns={'label_5class': 'label'})
        syn_df['source'] = 'synthetic'
        dfs.append(syn_df[['text', 'label', 'source']])
        logger.info(f"Synthetic data: {len(syn_df)} samples")
    
    # Manual veri
    if config.MANUAL_CSV.exists():
        try:
            man_df = pd.read_csv(config.MANUAL_CSV)
            if 'code_switching' in man_df.columns:
                man_df = man_df[man_df['code_switching'] == 0]
            
            # Text column
            if 'clean_text' in man_df.columns:
                man_df['text'] = man_df['clean_text'].fillna(man_df.get('raw_text', ''))
            elif 'raw_text' in man_df.columns:
                man_df['text'] = man_df['raw_text']
            
            if 'label_5class' in man_df.columns:
                man_df['label'] = man_df['label_5class']
                man_df['source'] = 'manual'
                dfs.append(man_df[['text', 'label', 'source']])
                logger.info(f"Manual data: {len(man_df)} samples")
        except Exception as e:
            logger.warning(f"Could not load manual data: {e}")
    
    if not dfs:
        raise ValueError("No mood data found!")
    
    df = pd.concat(dfs, ignore_index=True)
    df['text'] = df['text'].astype(str)
    df['label'] = df['label'].str.strip().str.lower()
    
    # Filter valid labels
    valid_labels = set(config.MOOD_LABELS)
    df = df[df['label'].isin(valid_labels)].copy()
    
    # Create label mapping
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    df['label_id'] = df['label'].map(label2id)
    
    logger.info(f"Total mood data: {len(df)} samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=config.SEED, stratify=df['label_id']
    )
    
    # Convert to Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df[['text', 'label_id']].reset_index(drop=True))
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset
    }), label2id

def train_mood_model(config: Config):
    """Aşama 2: Sentiment model üzerine mood model eğit."""
    logger.info("="*60)
    logger.info("STAGE 2: Training Mood Model (Transfer Learning)")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load mood data
    datasets, label2id = load_mood_data(config)
    id2label = {v: k for k, v in label2id.items()}
    
    # Load sentiment model as base (if exists)
    if config.SENTIMENT_MODEL_DIR.exists():
        logger.info(f"Loading pre-trained sentiment model from {config.SENTIMENT_MODEL_DIR}")
        base_model_path = str(config.SENTIMENT_MODEL_DIR)
    else:
        logger.info("No sentiment model found, using base model")
        base_model_path = config.BASE_MODEL
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # Load model with new classification head (5 classes)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=len(config.MOOD_LABELS),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # Important! Different num_labels
    )
    
    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized_datasets = datasets.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.rename_column("label_id", "labels")
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            'accuracy': accuracy_score(labels, preds),
            'macro_f1': f1_score(labels, preds, average='macro'),
        }
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(config.MOOD_MODEL_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.MOOD_LR,
        per_device_train_batch_size=config.MOOD_BATCH_SIZE,
        per_device_eval_batch_size=config.MOOD_BATCH_SIZE,
        num_train_epochs=config.MOOD_EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.SEED,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    logger.info("Starting mood model training...")
    trainer.train()
    
    # Save
    config.MOOD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.MOOD_MODEL_DIR))
    tokenizer.save_pretrained(str(config.MOOD_MODEL_DIR))
    
    # Evaluate
    logger.info("Final evaluation:")
    eval_results = trainer.evaluate()
    logger.info(f"Results: {eval_results}")
    
    # Detailed report
    preds = trainer.predict(tokenized_datasets['validation'])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = preds.label_ids
    
    print("\n" + "="*60)
    print("MOOD MODEL - CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=config.MOOD_LABELS))
    
    logger.info(f"Model saved to {config.MOOD_MODEL_DIR}")
    return model, tokenizer

# =============================================================================
# STAGE 3: HYBRID INFERENCE
# =============================================================================

class HybridMoodClassifier:
    """Hibrit sınıflandırıcı: Model + Keyword skorları."""
    
    KEYWORDS = {
        'depresyon': [
            'umutsuz', 'anlamsız', 'değersiz', 'yalnız', 'mutsuz', 'üzgün',
            'boş', 'karanlık', 'çaresiz', 'tükenmiş', 'bitkin', 'yorgun',
            'istemiyorum', 'yapamıyorum', 'zevk almıyorum', 'enerji yok'
        ],
        'anksiyete': [
            'kaygı', 'endişe', 'korku', 'panik', 'tedirgin', 'huzursuz',
            'gergin', 'titreme', 'nefes alamıyorum', 'kalbim çarpıyor',
            'ya olursa', 'korkuyorum', 'telaş'
        ],
        'stres': [
            'stres', 'baskı', 'yoğun', 'yetişmiyor', 'bunaldım', 'sıkıştım',
            'başım ağrıyor', 'uyuyamıyorum', 'zaman yok', 'acele', 'koştur'
        ],
        'bipolar': [
            'bir gün', 'ertesi gün', 'bazen çok', 'bazen hiç', 'dalgalanma',
            'inişli çıkışlı', 'enerjik sonra', 'mutlu sonra üzgün', 'uçlar'
        ],
        'normal': [
            'iyi', 'güzel', 'normal', 'dengeli', 'sakin', 'huzurlu',
            'rahat', 'keyifli', 'memnun', 'yolunda'
        ]
    }
    
    def __init__(self, model_path: str, keyword_weight: float = 0.2):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        self.keyword_weight = keyword_weight
        self.label_names = list(self.model.config.id2label.values())
        
    def get_keyword_scores(self, text: str) -> Dict[str, float]:
        """Anahtar kelime bazlı skorlar."""
        text_lower = text.lower()
        scores = {}
        
        for label, keywords in self.KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            scores[label] = min(count / 3, 1.0)  # Max 1.0
            
        return scores
    
    def predict(self, text: str) -> Dict:
        """Hibrit tahmin: Model + Keywords."""
        # Model prediction
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=256
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
        
        # Keyword scores
        kw_scores = self.get_keyword_scores(text)
        
        # Combine scores
        final_scores = {}
        for i, label in enumerate(self.label_names):
            model_score = probs[i]
            kw_score = kw_scores.get(label, 0)
            final_scores[label] = (
                (1 - self.keyword_weight) * model_score + 
                self.keyword_weight * kw_score
            )
        
        # Normalize
        total = sum(final_scores.values())
        final_scores = {k: v/total for k, v in final_scores.items()}
        
        # Get prediction
        predicted_label = max(final_scores, key=final_scores.get)
        confidence = final_scores[predicted_label]
        
        return {
            'text': text,
            'predicted_label': predicted_label,
            'confidence': confidence,
            'all_scores': final_scores,
            'model_probs': {self.label_names[i]: float(probs[i]) for i in range(len(probs))},
            'keyword_scores': kw_scores,
        }

def test_hybrid_model(config: Config):
    """Aşama 3: Hibrit modeli test et."""
    logger.info("="*60)
    logger.info("STAGE 3: Testing Hybrid Model")
    logger.info("="*60)
    
    if not config.MOOD_MODEL_DIR.exists():
        logger.error("Mood model not found! Run stage 2 first.")
        return
    
    classifier = HybridMoodClassifier(str(config.MOOD_MODEL_DIR))
    
    # Test samples
    test_texts = [
        # Depresyon
        "Bugün yine hiçbir şey yapmak istemedim, her şey anlamsız geliyor",
        "Kendimi çok değersiz hissediyorum, kimse beni anlamıyor",
        
        # Anksiyete
        "Yarınki toplantıyı düşününce kalbim çarpıyor, çok gerginim",
        "Sürekli kötü bir şey olacakmış gibi hissediyorum, rahat edemiyorum",
        
        # Stres
        "İş yoğunluğu yüzünden başım çok ağrıyor, yetişemiyorum",
        "Teslim tarihi yaklaşıyor ve çok bunaldım",
        
        # Bipolar
        "Dün çok enerjiktim, bugün yataktan kalkamıyorum",
        "Bazen kendimi çok güçlü hissediyorum, bazen hiçbir şeye gücüm yok",
        
        # Normal
        "Bugün güzel bir gün geçirdim, arkadaşlarla buluştuk",
        "Genel olarak iyiyim, her şey yolunda gidiyor",
    ]
    
    print("\n" + "="*60)
    print("HYBRID MODEL TEST RESULTS")
    print("="*60)
    
    for text in test_texts:
        result = classifier.predict(text)
        print(f"\n📝 Text: {text[:60]}...")
        print(f"   🏷️ Prediction: {result['predicted_label'].upper()}")
        print(f"   📊 Confidence: {result['confidence']:.2%}")
        print(f"   📈 Top 3 scores:")
        sorted_scores = sorted(result['all_scores'].items(), key=lambda x: -x[1])[:3]
        for label, score in sorted_scores:
            print(f"      - {label}: {score:.2%}")

# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid Mood Classification Pipeline")
    parser.add_argument(
        "--stage", 
        type=str, 
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which stage to run: 1=Sentiment, 2=Mood, 3=Test, all=All stages"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    config = Config()
    
    # Set seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    if args.stage in ["1", "all"]:
        train_sentiment_model(config)
    
    if args.stage in ["2", "all"]:
        train_mood_model(config)
    
    if args.stage in ["3", "all"]:
        test_hybrid_model(config)
    
    logger.info("="*60)
    logger.info("PIPELINE COMPLETE!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
