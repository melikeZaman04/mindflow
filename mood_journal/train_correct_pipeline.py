#!/usr/bin/env python3
"""
🎯 DOĞRU VERİ STRATEJİSİ İLE EĞİTİM PİPELİNE

Strateji:
=========
1. AŞAMA (Pre-training): Kaggle Sentiment (49K)
   → Türkçe dil ve duygu kalıplarını öğren
   → 3 sınıf: positive, negative, notr
   
2. AŞAMA (Main Training): Synthetic (1000) + Clinical (792) birlikte
   → 5 sınıf mood classification
   → Transfer learning from sentiment model
   
3. AŞAMA (Fine-tuning): SADECE Clinical (792)
   → Son ince ayar
   → Gerçek veri dağılımına adaptasyon
   
4. DEĞERLENDİRME: SADECE Clinical test set
   → Final performans metrikleri
   → Bu metrik raporlanır!

Kullanım:
    python train_correct_pipeline.py --stage 1    # Sentiment pre-training
    python train_correct_pipeline.py --stage 2    # Mood training (syn+clin)
    python train_correct_pipeline.py --stage 3    # Clinical fine-tuning
    python train_correct_pipeline.py --stage 4    # Evaluation only
    python train_correct_pipeline.py --stage all  # Full pipeline
"""

from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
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

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

class PipelineConfig:
    """Pipeline konfigürasyonu."""
    
    # === PATHS ===
    KAGGLE_CSV = Path("data/kaggle_turkish_sentiment/labeled.csv")
    CLINICAL_CSV = Path("data/clinical_mood_dataset.csv")
    SYNTHETIC_CSV = Path("data/synthetic_mood_dataset.csv")
    
    # === MODEL PATHS ===
    BASE_MODEL = "dbmdz/distilbert-base-turkish-cased"
    
    # Aşama 1 çıktısı - Sentiment model
    SENTIMENT_MODEL_DIR = Path("models/pipeline-sentiment")
    
    # Aşama 2 çıktısı - Mood model (syn+clin)
    MOOD_COMBINED_DIR = Path("models/pipeline-mood-combined")
    
    # Aşama 3 çıktısı - Final model (clinical fine-tuned)
    FINAL_MODEL_DIR = Path("models/pipeline-mood-final")
    
    # === LABELS ===
    SENTIMENT_LABELS = ["negative", "notr", "positive"]
    MOOD_LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
    
    # === TRAINING PARAMS ===
    SEED = 42
    MAX_LENGTH = 256
    
    # Stage 1: Sentiment (large data, more epochs)
    S1_EPOCHS = 3
    S1_BATCH_SIZE = 16
    S1_LR = 2e-5
    
    # Stage 2: Combined mood (medium data)
    S2_EPOCHS = 10
    S2_BATCH_SIZE = 8
    S2_LR = 2e-5
    
    # Stage 3: Clinical fine-tune (small data, careful)
    S3_EPOCHS = 5
    S3_BATCH_SIZE = 8
    S3_LR = 1e-5  # Lower LR for fine-tuning
    
    # === DATA SPLIT ===
    # Clinical veriyi bölerken kullanılacak oranlar
    CLINICAL_TEST_RATIO = 0.20   # %20 test (asla eğitimde kullanılmaz!)
    CLINICAL_VAL_RATIO = 0.15    # %15 validation (kalan %65 training)


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def load_kaggle_sentiment(config: PipelineConfig) -> Tuple[DatasetDict, Dict]:
    """Aşama 1: Kaggle sentiment verisini yükle."""
    logger.info("="*60)
    logger.info("Loading Kaggle Sentiment Data (Stage 1)")
    logger.info("="*60)
    
    if not config.KAGGLE_CSV.exists():
        raise FileNotFoundError(f"Kaggle data not found: {config.KAGGLE_CSV}")
    
    df = pd.read_csv(config.KAGGLE_CSV)
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].str.strip().str.lower()
    
    # Normalize labels
    label_map = {'positive': 'positive', 'negative': 'negative', 'notr': 'notr'}
    df['label'] = df['label'].map(label_map)
    df = df.dropna(subset=['label'])
    
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Label encoding
    label2id = {label: i for i, label in enumerate(config.SENTIMENT_LABELS)}
    df['label_id'] = df['label'].map(label2id)
    
    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.1, random_state=config.SEED, stratify=df['label_id']
    )
    
    datasets = DatasetDict({
        'train': Dataset.from_pandas(train_df[['text', 'label_id']].reset_index(drop=True)),
        'validation': Dataset.from_pandas(val_df[['text', 'label_id']].reset_index(drop=True)),
    })
    
    return datasets, label2id


def load_clinical_data_splits(config: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clinical veriyi train/val/test olarak böl.
    
    ÖNEMLİ: Test seti ASLA eğitimde kullanılmaz!
    """
    logger.info("="*60)
    logger.info("Loading Clinical Data with Proper Splits")
    logger.info("="*60)
    
    if not config.CLINICAL_CSV.exists():
        raise FileNotFoundError(f"Clinical data not found: {config.CLINICAL_CSV}")
    
    df = pd.read_csv(config.CLINICAL_CSV)
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].str.strip().str.lower()
    
    # Filter valid labels
    df = df[df['label'].isin(config.MOOD_LABELS)].copy()
    
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    df['label_id'] = df['label'].map(label2id)
    
    logger.info(f"Total clinical samples: {len(df)}")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    
    # İlk önce TEST setini ayır (bu asla eğitimde kullanılmayacak!)
    train_val_df, test_df = train_test_split(
        df, 
        test_size=config.CLINICAL_TEST_RATIO, 
        random_state=config.SEED, 
        stratify=df['label_id']
    )
    
    # Sonra train/val'ı ayır
    val_size = config.CLINICAL_VAL_RATIO / (1 - config.CLINICAL_TEST_RATIO)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=config.SEED,
        stratify=train_val_df['label_id']
    )
    
    logger.info(f"\n📊 Clinical Data Splits:")
    logger.info(f"   Train: {len(train_df)} samples")
    logger.info(f"   Val:   {len(val_df)} samples")
    logger.info(f"   Test:  {len(test_df)} samples (HELD OUT!)")
    
    return train_df, val_df, test_df


def load_synthetic_data(config: PipelineConfig) -> pd.DataFrame:
    """Synthetic veriyi yükle."""
    logger.info("Loading Synthetic Data")
    
    if not config.SYNTHETIC_CSV.exists():
        logger.warning("Synthetic data not found, skipping...")
        return pd.DataFrame()
    
    df = pd.read_csv(config.SYNTHETIC_CSV)
    df = df.rename(columns={'label_5class': 'label'})
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].str.strip().str.lower()
    df = df[df['label'].isin(config.MOOD_LABELS)].copy()
    
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    df['label_id'] = df['label'].map(label2id)
    df['source'] = 'synthetic'
    
    logger.info(f"Synthetic samples: {len(df)}")
    
    return df


# =============================================================================
# CUSTOM TRAINER WITH CLASS WEIGHTS
# =============================================================================

class WeightedTrainer(Trainer):
    """Class weights destekli trainer."""
    
    def __init__(self, *args, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = nn.CrossEntropyLoss()
        
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(eval_pred) -> Dict[str, float]:
    """Metrik hesaplama."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    return {
        'accuracy': accuracy_score(labels, preds),
        'macro_f1': f1_score(labels, preds, average='macro'),
        'weighted_f1': f1_score(labels, preds, average='weighted'),
    }


# =============================================================================
# STAGE 1: SENTIMENT PRE-TRAINING
# =============================================================================

def run_stage1_sentiment(config: PipelineConfig):
    """Aşama 1: Kaggle verisiyle Türkçe sentiment öğren."""
    logger.info("\n" + "="*60)
    logger.info("🔵 STAGE 1: Sentiment Pre-training (Kaggle 49K)")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Load data
    datasets, label2id = load_kaggle_sentiment(config)
    id2label = {v: k for k, v in label2id.items()}
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    def tokenize_fn(examples):
        return tokenizer(examples['text'], truncation=True, max_length=config.MAX_LENGTH)
    
    tokenized = datasets.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label_id", "labels")
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.SENTIMENT_LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Class weights
    train_labels = datasets['train']['label_id']
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Training args
    training_args = TrainingArguments(
        output_dir=str(config.SENTIMENT_MODEL_DIR / "checkpoints"),
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        learning_rate=config.S1_LR,
        per_device_train_batch_size=config.S1_BATCH_SIZE,
        per_device_eval_batch_size=32,
        num_train_epochs=config.S1_EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.SEED,
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=class_weights,
    )
    
    # Train
    logger.info("Starting sentiment pre-training...")
    trainer.train()
    
    # Save
    config.SENTIMENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.SENTIMENT_MODEL_DIR))
    tokenizer.save_pretrained(str(config.SENTIMENT_MODEL_DIR))
    
    # Evaluate
    results = trainer.evaluate()
    logger.info(f"Stage 1 Results: {results}")
    
    print("\n" + "="*60)
    print("✅ STAGE 1 COMPLETE: Sentiment Model Saved")
    print(f"   Path: {config.SENTIMENT_MODEL_DIR}")
    print(f"   Macro F1: {results['eval_macro_f1']:.3f}")
    print("="*60)
    
    return results


# =============================================================================
# STAGE 2: COMBINED MOOD TRAINING
# =============================================================================

def run_stage2_combined(config: PipelineConfig):
    """Aşama 2: Synthetic + Clinical train ile mood model eğit."""
    logger.info("\n" + "="*60)
    logger.info("🟢 STAGE 2: Combined Mood Training (Synthetic + Clinical)")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Load clinical splits
    clin_train, clin_val, clin_test = load_clinical_data_splits(config)
    
    # Load synthetic
    syn_df = load_synthetic_data(config)
    
    # Combine for training (synthetic + clinical train)
    clin_train['source'] = 'clinical'
    combined_train = pd.concat([syn_df, clin_train], ignore_index=True)
    
    logger.info(f"\n📊 Stage 2 Training Data:")
    logger.info(f"   Synthetic: {len(syn_df)} samples")
    logger.info(f"   Clinical (train): {len(clin_train)} samples")
    logger.info(f"   Combined: {len(combined_train)} samples")
    logger.info(f"\n   Validation (clinical only): {len(clin_val)} samples")
    
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    id2label = {v: k for k, v in label2id.items()}
    
    # Load pre-trained sentiment model as base
    if config.SENTIMENT_MODEL_DIR.exists():
        logger.info(f"Loading sentiment model from {config.SENTIMENT_MODEL_DIR}")
        base_model_path = str(config.SENTIMENT_MODEL_DIR)
    else:
        logger.warning("No sentiment model found, using base model")
        base_model_path = config.BASE_MODEL
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # Create datasets
    train_dataset = Dataset.from_pandas(combined_train[['text', 'label_id']].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(clin_val[['text', 'label_id']].reset_index(drop=True))
    
    def tokenize_fn(examples):
        return tokenizer(examples['text'], truncation=True, max_length=config.MAX_LENGTH)
    
    train_tokenized = train_dataset.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    val_tokenized = val_dataset.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    
    # Model (new classification head for 5 classes)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=len(config.MOOD_LABELS),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # Different num_labels!
    )
    
    # Class weights (from combined training data)
    train_labels = combined_train['label_id'].tolist()
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Training args
    training_args = TrainingArguments(
        output_dir=str(config.MOOD_COMBINED_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.S2_LR,
        per_device_train_batch_size=config.S2_BATCH_SIZE,
        per_device_eval_batch_size=16,
        num_train_epochs=config.S2_EPOCHS,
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
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=class_weights,
    )
    
    # Train
    logger.info("Starting combined mood training...")
    trainer.train()
    
    # Save
    config.MOOD_COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.MOOD_COMBINED_DIR))
    tokenizer.save_pretrained(str(config.MOOD_COMBINED_DIR))
    
    # Evaluate on clinical validation
    results = trainer.evaluate()
    logger.info(f"Stage 2 Results (Clinical Val): {results}")
    
    print("\n" + "="*60)
    print("✅ STAGE 2 COMPLETE: Combined Mood Model Saved")
    print(f"   Path: {config.MOOD_COMBINED_DIR}")
    print(f"   Macro F1 (Clinical Val): {results['eval_macro_f1']:.3f}")
    print("="*60)
    
    return results


# =============================================================================
# STAGE 3: CLINICAL FINE-TUNING
# =============================================================================

def run_stage3_clinical_finetune(config: PipelineConfig):
    """Aşama 3: SADECE clinical veri ile ince ayar."""
    logger.info("\n" + "="*60)
    logger.info("🟡 STAGE 3: Clinical Fine-tuning (Clinical Only)")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Load clinical splits
    clin_train, clin_val, clin_test = load_clinical_data_splits(config)
    
    logger.info(f"\n📊 Stage 3 Data (Clinical Only):")
    logger.info(f"   Train: {len(clin_train)} samples")
    logger.info(f"   Val: {len(clin_val)} samples")
    logger.info(f"   Test: {len(clin_test)} samples (HELD OUT)")
    
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    id2label = {v: k for k, v in label2id.items()}
    
    # Load Stage 2 model as base
    if config.MOOD_COMBINED_DIR.exists():
        logger.info(f"Loading combined model from {config.MOOD_COMBINED_DIR}")
        base_model_path = str(config.MOOD_COMBINED_DIR)
    else:
        logger.warning("No combined model found, using sentiment model or base")
        base_model_path = str(config.SENTIMENT_MODEL_DIR) if config.SENTIMENT_MODEL_DIR.exists() else config.BASE_MODEL
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # Create datasets
    train_dataset = Dataset.from_pandas(clin_train[['text', 'label_id']].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(clin_val[['text', 'label_id']].reset_index(drop=True))
    
    def tokenize_fn(examples):
        return tokenizer(examples['text'], truncation=True, max_length=config.MAX_LENGTH)
    
    train_tokenized = train_dataset.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    val_tokenized = val_dataset.map(tokenize_fn, batched=True).rename_column("label_id", "labels")
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=len(config.MOOD_LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Class weights (from clinical train only)
    train_labels = clin_train['label_id'].tolist()
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Training args - LOWER LR for fine-tuning!
    training_args = TrainingArguments(
        output_dir=str(config.FINAL_MODEL_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.S3_LR,  # Lower LR!
        per_device_train_batch_size=config.S3_BATCH_SIZE,
        per_device_eval_batch_size=16,
        num_train_epochs=config.S3_EPOCHS,
        weight_decay=0.01,
        warmup_ratio=0.2,  # More warmup for fine-tuning
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.SEED,
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        class_weights=class_weights,
    )
    
    # Train
    logger.info("Starting clinical fine-tuning...")
    trainer.train()
    
    # Save
    config.FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.FINAL_MODEL_DIR))
    tokenizer.save_pretrained(str(config.FINAL_MODEL_DIR))
    
    # Evaluate on clinical validation
    results = trainer.evaluate()
    logger.info(f"Stage 3 Results (Clinical Val): {results}")
    
    print("\n" + "="*60)
    print("✅ STAGE 3 COMPLETE: Final Model Saved")
    print(f"   Path: {config.FINAL_MODEL_DIR}")
    print(f"   Macro F1 (Clinical Val): {results['eval_macro_f1']:.3f}")
    print("="*60)
    
    return results


# =============================================================================
# STAGE 4: FINAL EVALUATION (TEST SET)
# =============================================================================

def run_stage4_evaluation(config: PipelineConfig) -> Dict[str, Any]:
    """Aşama 4: SADECE clinical TEST set ile final değerlendirme.
    
    ⚠️ BU METRİKLER RAPORLANIR!
    """
    logger.info("\n" + "="*60)
    logger.info("🔴 STAGE 4: FINAL EVALUATION (Clinical Test Set)")
    logger.info("="*60)
    logger.info("⚠️  THIS IS THE REPORTED PERFORMANCE!")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load clinical test set
    _, _, clin_test = load_clinical_data_splits(config)
    
    logger.info(f"\n📊 Evaluation Data:")
    logger.info(f"   Clinical Test: {len(clin_test)} samples")
    logger.info(f"   Label distribution:\n{clin_test['label'].value_counts()}")
    
    # Load final model
    if not config.FINAL_MODEL_DIR.exists():
        logger.error(f"Final model not found: {config.FINAL_MODEL_DIR}")
        logger.info("Trying combined model...")
        model_path = config.MOOD_COMBINED_DIR if config.MOOD_COMBINED_DIR.exists() else None
        if model_path is None:
            raise FileNotFoundError("No trained model found!")
    else:
        model_path = config.FINAL_MODEL_DIR
    
    logger.info(f"Loading model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    
    # Predict
    predictions = []
    actuals = []
    confidences = []
    
    label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    
    for _, row in clin_test.iterrows():
        inputs = tokenizer(
            row['text'],
            return_tensors='pt',
            truncation=True,
            max_length=config.MAX_LENGTH
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
        
        pred_idx = probs.argmax()
        predictions.append(pred_idx)
        actuals.append(label2id[row['label']])
        confidences.append(probs[pred_idx])
    
    # Calculate metrics
    accuracy = accuracy_score(actuals, predictions)
    macro_f1 = f1_score(actuals, predictions, average='macro')
    weighted_f1 = f1_score(actuals, predictions, average='weighted')
    macro_precision = precision_score(actuals, predictions, average='macro')
    macro_recall = recall_score(actuals, predictions, average='macro')
    
    # Per-class metrics
    report = classification_report(
        actuals, predictions, 
        target_names=config.MOOD_LABELS, 
        output_dict=True
    )
    
    conf_matrix = confusion_matrix(actuals, predictions)
    
    # Results
    results = {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'per_class_report': report,
        'confusion_matrix': conf_matrix.tolist(),
        'mean_confidence': np.mean(confidences),
        'test_size': len(clin_test),
    }
    
    # Print results
    print("\n" + "="*60)
    print("📊 FINAL EVALUATION RESULTS")
    print("="*60)
    print(f"\n🎯 Overall Metrics:")
    print(f"   Accuracy:         {accuracy:.3f} ({accuracy*100:.1f}%)")
    print(f"   Macro F1:         {macro_f1:.3f} ({macro_f1*100:.1f}%)")
    print(f"   Weighted F1:      {weighted_f1:.3f} ({weighted_f1*100:.1f}%)")
    print(f"   Macro Precision:  {macro_precision:.3f}")
    print(f"   Macro Recall:     {macro_recall:.3f}")
    print(f"   Mean Confidence:  {np.mean(confidences):.3f}")
    
    print(f"\n📋 Per-Class Performance:")
    print(f"   {'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
    print("   " + "-"*55)
    for label in config.MOOD_LABELS:
        r = report[label]
        print(f"   {label:<12} {r['precision']:.3f}        {r['recall']:.3f}        {r['f1-score']:.3f}        {int(r['support'])}")
    
    print(f"\n📉 Confusion Matrix:")
    print(f"   Predicted →")
    print(f"   Actual ↓   {' '.join([f'{l[:4]:>6}' for l in config.MOOD_LABELS])}")
    for i, row in enumerate(conf_matrix):
        print(f"   {config.MOOD_LABELS[i][:4]:<10} {' '.join([f'{v:>6}' for v in row])}")
    
    # Save results
    results_path = config.FINAL_MODEL_DIR / "evaluation_results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Results saved to: {results_path}")
    print("="*60)
    
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Correct Training Pipeline")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Which stage to run"
    )
    args = parser.parse_args()
    
    config = PipelineConfig()
    
    # Set seeds
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    print("\n" + "="*60)
    print("🚀 CORRECT TRAINING PIPELINE")
    print("="*60)
    print(f"""
    Strateji:
    ---------
    Stage 1: Kaggle Sentiment (49K) → Türkçe dil öğren
    Stage 2: Synthetic + Clinical → 5-class mood öğren
    Stage 3: Clinical Only → Final fine-tune
    Stage 4: Clinical TEST → Final evaluation (RAPORLANIR!)
    """)
    print("="*60 + "\n")
    
    all_results = {}
    
    if args.stage in ["1", "all"]:
        all_results['stage1'] = run_stage1_sentiment(config)
    
    if args.stage in ["2", "all"]:
        all_results['stage2'] = run_stage2_combined(config)
    
    if args.stage in ["3", "all"]:
        all_results['stage3'] = run_stage3_clinical_finetune(config)
    
    if args.stage in ["4", "all"]:
        all_results['stage4'] = run_stage4_evaluation(config)
    
    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE!")
    print("="*60)
    
    # Summary
    if 'stage4' in all_results:
        print(f"\n🎯 FINAL REPORTED METRICS:")
        print(f"   Accuracy: {all_results['stage4']['accuracy']:.1%}")
        print(f"   Macro F1: {all_results['stage4']['macro_f1']:.1%}")


if __name__ == "__main__":
    main()
