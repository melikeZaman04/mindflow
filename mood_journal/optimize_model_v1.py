#!/usr/bin/env python3
"""
AŞAMA 1: Mevcut Veriden Maksimum Performans

Bu script mevcut veri ile en iyi sonucu elde etmek için:
1. Hyperparameter optimizasyonu
2. Class weighting stratejileri
3. Focal Loss implementasyonu
4. Learning rate scheduling
5. K-Fold Cross Validation
6. Ensemble yöntemleri

Kullanım:
    python optimize_model_v1.py --experiment baseline    # Temel model
    python optimize_model_v1.py --experiment focal       # Focal Loss
    python optimize_model_v1.py --experiment weighted    # Class Weights
    python optimize_model_v1.py --experiment kfold       # K-Fold CV
    python optimize_model_v1.py --experiment all         # Tüm deneyler
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split, StratifiedKFold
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
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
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

class OptimizationConfig:
    """Optimizasyon konfigürasyonu."""
    
    # Paths
    CLINICAL_CSV = Path("data/clinical_mood_dataset.csv")
    SYNTHETIC_CSV = Path("data/synthetic_mood_dataset.csv")
    OUTPUT_DIR = Path("models/optimized-mood")
    RESULTS_DIR = Path("optimization_results")
    
    # Model
    BASE_MODEL = "dbmdz/distilbert-base-turkish-cased"
    MAX_LENGTH = 256
    
    # Labels
    LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
    
    # Training defaults
    SEED = 42
    
    # Hyperparameter search space
    LEARNING_RATES = [1e-5, 2e-5, 3e-5, 5e-5]
    BATCH_SIZES = [8, 16]
    EPOCHS_OPTIONS = [5, 10, 15]
    WEIGHT_DECAY_OPTIONS = [0.01, 0.1]
    WARMUP_RATIOS = [0.0, 0.1, 0.2]
    DROPOUT_OPTIONS = [0.1, 0.2, 0.3]


# =============================================================================
# FOCAL LOSS IMPLEMENTATION
# =============================================================================

class FocalLoss(nn.Module):
    """Focal Loss - Zor örneklere daha fazla odaklanır.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    gamma > 0: Kolay örneklerin ağırlığını azaltır
    alpha: Sınıf dengesizliği için ağırlık
    """
    
    def __init__(
        self, 
        alpha: Optional[torch.Tensor] = None, 
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingLoss(nn.Module):
    """Label Smoothing - Overconfidence'ı önler."""
    
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Smooth labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


# =============================================================================
# DATA LOADING
# =============================================================================

def load_all_data(config: OptimizationConfig) -> pd.DataFrame:
    """Tüm mood verisini birleştir."""
    dfs = []
    
    # Clinical data (primary)
    if config.CLINICAL_CSV.exists():
        clin_df = pd.read_csv(config.CLINICAL_CSV)
        clin_df['source'] = 'clinical'
        dfs.append(clin_df[['text', 'label', 'source']])
        logger.info(f"Clinical data: {len(clin_df)} samples")
    
    # Synthetic data
    if config.SYNTHETIC_CSV.exists():
        syn_df = pd.read_csv(config.SYNTHETIC_CSV)
        syn_df = syn_df.rename(columns={'label_5class': 'label'})
        syn_df['source'] = 'synthetic'
        dfs.append(syn_df[['text', 'label', 'source']])
        logger.info(f"Synthetic data: {len(syn_df)} samples")
    
    if not dfs:
        raise ValueError("No data found!")
    
    df = pd.concat(dfs, ignore_index=True)
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].str.strip().str.lower()
    
    # Filter valid labels
    df = df[df['label'].isin(config.LABELS)].copy()
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)
    
    logger.info(f"Total unique samples: {len(df)}")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    
    return df


def prepare_dataset(
    df: pd.DataFrame, 
    config: OptimizationConfig,
    test_size: float = 0.15
) -> Tuple[DatasetDict, Dict[str, int], Dict[int, str]]:
    """Dataset hazırla."""
    
    label2id = {label: i for i, label in enumerate(config.LABELS)}
    id2label = {i: label for label, i in label2id.items()}
    
    df['label_id'] = df['label'].map(label2id)
    
    # Stratified split
    train_df, val_df = train_test_split(
        df, 
        test_size=test_size, 
        random_state=config.SEED, 
        stratify=df['label_id']
    )
    
    train_dataset = Dataset.from_pandas(
        train_df[['text', 'label_id']].reset_index(drop=True)
    )
    val_dataset = Dataset.from_pandas(
        val_df[['text', 'label_id']].reset_index(drop=True)
    )
    
    return DatasetDict({
        'train': train_dataset,
        'validation': val_dataset
    }), label2id, id2label


# =============================================================================
# CUSTOM TRAINERS
# =============================================================================

class FocalLossTrainer(Trainer):
    """Focal Loss kullanan Trainer."""
    
    def __init__(self, *args, focal_gamma: float = 2.0, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.focal_gamma = focal_gamma
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        loss_fct = FocalLoss(
            alpha=self.class_weights.to(logits.device) if self.class_weights is not None else None,
            gamma=self.focal_gamma
        )
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


class WeightedLossTrainer(Trainer):
    """Class weights kullanan Trainer."""
    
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


class LabelSmoothingTrainer(Trainer):
    """Label smoothing kullanan Trainer."""
    
    def __init__(self, *args, smoothing: float = 0.1, num_classes: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self.smoothing = smoothing
        self.num_classes = num_classes
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        loss_fct = LabelSmoothingLoss(self.num_classes, self.smoothing)
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(eval_pred) -> Dict[str, float]:
    """Detaylı metrikler hesapla."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    return {
        'accuracy': accuracy_score(labels, preds),
        'macro_f1': f1_score(labels, preds, average='macro'),
        'weighted_f1': f1_score(labels, preds, average='weighted'),
        'macro_precision': precision_score(labels, preds, average='macro'),
        'macro_recall': recall_score(labels, preds, average='macro'),
    }


# =============================================================================
# EXPERIMENTS
# =============================================================================

def run_baseline_experiment(config: OptimizationConfig) -> Dict[str, Any]:
    """Baseline model eğitimi."""
    logger.info("="*60)
    logger.info("EXPERIMENT: Baseline Model")
    logger.info("="*60)
    
    # Load data
    df = load_all_data(config)
    datasets, label2id, id2label = prepare_dataset(df, config)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    # Tokenize
    def tokenize_fn(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized = datasets.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label_id", "labels")
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Training args
    output_dir = config.OUTPUT_DIR / "baseline"
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=10,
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
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    # Train
    trainer.train()
    
    # Evaluate
    results = trainer.evaluate()
    
    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    # Detailed report
    preds = trainer.predict(tokenized['validation'])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = preds.label_ids
    
    report = classification_report(y_true, y_pred, target_names=config.LABELS, output_dict=True)
    
    return {
        'experiment': 'baseline',
        'eval_results': results,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def run_focal_loss_experiment(config: OptimizationConfig) -> Dict[str, Any]:
    """Focal Loss ile eğitim."""
    logger.info("="*60)
    logger.info("EXPERIMENT: Focal Loss (gamma=2.0)")
    logger.info("="*60)
    
    # Load data
    df = load_all_data(config)
    datasets, label2id, id2label = prepare_dataset(df, config)
    
    # Compute class weights
    train_labels = datasets['train']['label_id']
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    def tokenize_fn(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized = datasets.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label_id", "labels")
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    output_dir = config.OUTPUT_DIR / "focal_loss"
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=10,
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
    
    trainer = FocalLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        focal_gamma=2.0,
        class_weights=class_weights,
    )
    
    trainer.train()
    results = trainer.evaluate()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    preds = trainer.predict(tokenized['validation'])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = preds.label_ids
    
    report = classification_report(y_true, y_pred, target_names=config.LABELS, output_dict=True)
    
    return {
        'experiment': 'focal_loss',
        'eval_results': results,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def run_weighted_experiment(config: OptimizationConfig) -> Dict[str, Any]:
    """Class weights ile eğitim."""
    logger.info("="*60)
    logger.info("EXPERIMENT: Class Weighted Loss")
    logger.info("="*60)
    
    df = load_all_data(config)
    datasets, label2id, id2label = prepare_dataset(df, config)
    
    train_labels = datasets['train']['label_id']
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    def tokenize_fn(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized = datasets.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label_id", "labels")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    
    output_dir = config.OUTPUT_DIR / "weighted"
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=10,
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
    
    trainer = WeightedLossTrainer(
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
    
    trainer.train()
    results = trainer.evaluate()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    preds = trainer.predict(tokenized['validation'])
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = preds.label_ids
    
    report = classification_report(y_true, y_pred, target_names=config.LABELS, output_dict=True)
    
    return {
        'experiment': 'weighted',
        'eval_results': results,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def run_kfold_experiment(config: OptimizationConfig, n_splits: int = 5) -> Dict[str, Any]:
    """K-Fold Cross Validation."""
    logger.info("="*60)
    logger.info(f"EXPERIMENT: {n_splits}-Fold Cross Validation")
    logger.info("="*60)
    
    df = load_all_data(config)
    label2id = {label: i for i, label in enumerate(config.LABELS)}
    id2label = {i: label for label, i in label2id.items()}
    df['label_id'] = df['label'].map(label2id)
    
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    
    fold_results = []
    all_preds = []
    all_labels = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(df, df['label_id'])):
        logger.info(f"\n--- Fold {fold + 1}/{n_splits} ---")
        
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        
        train_dataset = Dataset.from_pandas(
            train_df[['text', 'label_id']].reset_index(drop=True)
        )
        val_dataset = Dataset.from_pandas(
            val_df[['text', 'label_id']].reset_index(drop=True)
        )
        
        def tokenize_fn(examples):
            return tokenizer(
                examples['text'],
                truncation=True,
                max_length=config.MAX_LENGTH,
                padding=False,
            )
        
        train_tokenized = train_dataset.map(tokenize_fn, batched=True)
        val_tokenized = val_dataset.map(tokenize_fn, batched=True)
        
        train_tokenized = train_tokenized.rename_column("label_id", "labels")
        val_tokenized = val_tokenized.rename_column("label_id", "labels")
        
        # Fresh model for each fold
        model = AutoModelForSequenceClassification.from_pretrained(
            config.BASE_MODEL,
            num_labels=len(config.LABELS),
            id2label=id2label,
            label2id=label2id,
        )
        
        output_dir = config.OUTPUT_DIR / f"kfold/fold_{fold}"
        training_args = TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            num_train_epochs=10,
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
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_tokenized,
            eval_dataset=val_tokenized,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        
        trainer.train()
        results = trainer.evaluate()
        fold_results.append(results)
        
        # Collect predictions
        preds = trainer.predict(val_tokenized)
        all_preds.extend(np.argmax(preds.predictions, axis=-1).tolist())
        all_labels.extend(preds.label_ids.tolist())
        
        logger.info(f"Fold {fold + 1} - Macro F1: {results['eval_macro_f1']:.4f}")
    
    # Aggregate results
    avg_results = {
        'mean_accuracy': np.mean([r['eval_accuracy'] for r in fold_results]),
        'std_accuracy': np.std([r['eval_accuracy'] for r in fold_results]),
        'mean_macro_f1': np.mean([r['eval_macro_f1'] for r in fold_results]),
        'std_macro_f1': np.std([r['eval_macro_f1'] for r in fold_results]),
    }
    
    report = classification_report(all_labels, all_preds, target_names=config.LABELS, output_dict=True)
    
    return {
        'experiment': f'{n_splits}_fold_cv',
        'fold_results': fold_results,
        'avg_results': avg_results,
        'classification_report': report,
        'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist(),
    }


def run_hyperparameter_search(config: OptimizationConfig) -> Dict[str, Any]:
    """Basit grid search ile hyperparameter optimizasyonu."""
    logger.info("="*60)
    logger.info("EXPERIMENT: Hyperparameter Search")
    logger.info("="*60)
    
    df = load_all_data(config)
    datasets, label2id, id2label = prepare_dataset(df, config)
    
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    
    def tokenize_fn(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=False,
        )
    
    tokenized = datasets.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label_id", "labels")
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Search space (limited for speed)
    search_results = []
    
    for lr in [1e-5, 2e-5, 3e-5]:
        for batch_size in [8, 16]:
            for warmup in [0.0, 0.1]:
                logger.info(f"\nTrying: LR={lr}, BS={batch_size}, Warmup={warmup}")
                
                model = AutoModelForSequenceClassification.from_pretrained(
                    config.BASE_MODEL,
                    num_labels=len(config.LABELS),
                    id2label=id2label,
                    label2id=label2id,
                )
                
                training_args = TrainingArguments(
                    output_dir=str(config.OUTPUT_DIR / "hp_search" / f"lr{lr}_bs{batch_size}_w{warmup}"),
                    eval_strategy="epoch",
                    save_strategy="no",
                    learning_rate=lr,
                    per_device_train_batch_size=batch_size,
                    per_device_eval_batch_size=16,
                    num_train_epochs=5,  # Quick evaluation
                    weight_decay=0.01,
                    warmup_ratio=warmup,
                    logging_steps=100,
                    fp16=torch.cuda.is_available(),
                    report_to="none",
                    seed=config.SEED,
                )
                
                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=tokenized['train'],
                    eval_dataset=tokenized['validation'],
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                    compute_metrics=compute_metrics,
                )
                
                trainer.train()
                results = trainer.evaluate()
                
                search_results.append({
                    'learning_rate': lr,
                    'batch_size': batch_size,
                    'warmup_ratio': warmup,
                    'macro_f1': results['eval_macro_f1'],
                    'accuracy': results['eval_accuracy'],
                })
                
                logger.info(f"  → Macro F1: {results['eval_macro_f1']:.4f}")
    
    # Find best
    best = max(search_results, key=lambda x: x['macro_f1'])
    
    return {
        'experiment': 'hyperparameter_search',
        'all_results': search_results,
        'best_config': best,
    }


# =============================================================================
# MAIN
# =============================================================================

def save_results(results: Dict[str, Any], config: OptimizationConfig):
    """Sonuçları kaydet."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{results['experiment']}_{timestamp}.json"
    
    with open(config.RESULTS_DIR / filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Results saved to {config.RESULTS_DIR / filename}")


def print_comparison(all_results: List[Dict[str, Any]]):
    """Tüm deneyleri karşılaştır."""
    print("\n" + "="*60)
    print("DENEY KARŞILAŞTIRMASI")
    print("="*60)
    
    print(f"\n{'Experiment':<25} {'Accuracy':<12} {'Macro F1':<12} {'Weighted F1':<12}")
    print("-"*60)
    
    for result in all_results:
        exp = result['experiment']
        
        if 'avg_results' in result:  # K-Fold
            acc = f"{result['avg_results']['mean_accuracy']:.3f}±{result['avg_results']['std_accuracy']:.3f}"
            f1 = f"{result['avg_results']['mean_macro_f1']:.3f}±{result['avg_results']['std_macro_f1']:.3f}"
            wf1 = "-"
        elif 'eval_results' in result:
            acc = f"{result['eval_results']['eval_accuracy']:.3f}"
            f1 = f"{result['eval_results']['eval_macro_f1']:.3f}"
            wf1 = f"{result['eval_results'].get('eval_weighted_f1', 0):.3f}"
        else:
            continue
        
        print(f"{exp:<25} {acc:<12} {f1:<12} {wf1:<12}")
    
    print()


def main():
    parser = argparse.ArgumentParser(description="Mood Model Optimization")
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["baseline", "focal", "weighted", "kfold", "hpsearch", "all"],
        default="baseline",
        help="Which experiment to run"
    )
    args = parser.parse_args()
    
    config = OptimizationConfig()
    
    # Set seeds
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    all_results = []
    
    if args.experiment in ["baseline", "all"]:
        result = run_baseline_experiment(config)
        save_results(result, config)
        all_results.append(result)
    
    if args.experiment in ["focal", "all"]:
        result = run_focal_loss_experiment(config)
        save_results(result, config)
        all_results.append(result)
    
    if args.experiment in ["weighted", "all"]:
        result = run_weighted_experiment(config)
        save_results(result, config)
        all_results.append(result)
    
    if args.experiment in ["kfold", "all"]:
        result = run_kfold_experiment(config, n_splits=5)
        save_results(result, config)
        all_results.append(result)
    
    if args.experiment in ["hpsearch"]:
        result = run_hyperparameter_search(config)
        save_results(result, config)
        all_results.append(result)
    
    if all_results:
        print_comparison(all_results)
    
    print("\n" + "="*60)
    print("OPTİMİZASYON TAMAMLANDI")
    print("="*60)


if __name__ == "__main__":
    main()
