#!/usr/bin/env python3
"""
🎯 MULTI-TASK DEPRESYON SEVERITY MODELİ

Ana Görev: 5-sınıf mood classification (anksiyete, bipolar, depresyon, normal, stres)
Yan Görev: Depresyon severity tahmini (0-3: minimal, hafif, orta, ağır)

Mimari:
- Shared Encoder: DistilBERTurk (veya XLM-RoBERTa)
- Head A: 5-class mood classifier
- Head B: 4-class severity classifier (sadece depresyon için)

Loss: L_total = L_class + λ * L_severity
"""

from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    PreTrainedModel,
    TrainerCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput

# Logging
# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# =====================
# EPOCH LOGGER CALLBACK
# =====================
import os

class EpochLoggerCallback(TrainerCallback):
    """Epoch başına train ve validation metriklerini kaydeder ve konsola yazdırır."""
    
    def __init__(self):
        self.history = []
        self.current_epoch_train_losses = []
        
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Her log adımında çağrılır - train loss'ları topla"""
        if logs is None:
            return
        
        # Train loss kaydı (eval_loss olmayanlar train)
        if "loss" in logs and "eval_loss" not in logs:
            self.current_epoch_train_losses.append(float(logs["loss"]))
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Validation sonrası - tüm metrikleri birleştir ve kaydet"""
        if metrics is None:
            return
        
        epoch = float(state.epoch) if state.epoch is not None else None
        
        # O epoch için ortalama train loss'u hesapla
        train_loss = None
        if self.current_epoch_train_losses:
            train_loss = sum(self.current_epoch_train_losses) / len(self.current_epoch_train_losses)
        
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(metrics.get("eval_loss")) if "eval_loss" in metrics else None,
            "val_accuracy": float(metrics.get("eval_accuracy")) if "eval_accuracy" in metrics else None,
            "val_macro_f1": float(metrics.get("eval_macro_f1")) if "eval_macro_f1" in metrics else None,
            "val_weighted_f1": float(metrics.get("eval_weighted_f1")) if "eval_weighted_f1" in metrics else None,
        }
        
        self.history.append(record)
        
        # JSON'a kaydet
        import os, json
        os.makedirs("results", exist_ok=True)
        with open("results/epoch_history.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        
        # Konsola yazdır
        print(f"\n{'='*60}")
        print(f"📊 EPOCH {epoch:.1f} SUMMARY")
        print(f"{'='*60}")
        if train_loss:
            print(f"   Train Loss:    {train_loss:.4f}")
        if record['val_loss']:
            print(f"   Val Loss:      {record['val_loss']:.4f}")
        if record['val_accuracy']:
            print(f"   Val Accuracy:  {record['val_accuracy']:.4f} ({record['val_accuracy']*100:.2f}%)")
        if record['val_macro_f1']:
            print(f"   Val Macro F1:  {record['val_macro_f1']:.4f}")
        if record['val_weighted_f1']:
            print(f"   Val Weight F1: {record['val_weighted_f1']:.4f}")
        print(f"{'='*60}\n")
        
        # Bir sonraki epoch için train losses'ı sıfırla
        self.current_epoch_train_losses = []

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class MultiTaskConfig:
    """Multi-task model konfigürasyonu."""
    
    # Paths
    CLINICAL_CSV: Path = Path("mood_journal/data/clinical_mood_dataset_v2.csv")
    SEVERITY_CSV: Path = Path("mood_journal/data/depression_severity_balanced.csv")  # Dengeli versiyon
    SEVERITY_CSV_3CLASS: Path = Path("mood_journal/data/depression_severity_balanced_3class.csv")  # 3-sınıf versiyon
    SYNTHETIC_CSV: Path = Path("mood_journal/data/synthetic_mood_dataset.csv")  # ✅ Eklenecek!
    OUTPUT_DIR: Path = Path("models/multitask-severity-with-synthetic")
    
    # Severity mode: "4class" veya "3class"
    SEVERITY_MODE: str = "4class"
    
    # Base model
    BASE_MODEL: str = "dbmdz/distilbert-base-turkish-cased"
    # Alternatif: "xlm-roberta-base" (cross-lingual için)
    
    # Labels
    MOOD_LABELS: List[str] = None
    SEVERITY_LABELS: List[str] = None
    DEPRESYON_IDX: int = 2  # depresyon sınıfının indexi
    
    # Training
    SEED: int = 42
    MAX_LENGTH: int = 256
    BATCH_SIZE: int = 8
    EPOCHS: int = 10
    LEARNING_RATE: float = 2e-5
    WARMUP_RATIO: float = 0.1
    
    # Multi-task
    LAMBDA_SEV: float = 0.4  # Severity loss ağırlığı
    SEVERITY_HIDDEN: int = 128  # Severity head hidden size
    
    # Data
    CLINICAL_TEST_RATIO: float = 0.20
    CLINICAL_VAL_RATIO: float = 0.15
    
    def __post_init__(self):
        if self.MOOD_LABELS is None:
            self.MOOD_LABELS = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
        # Severity labels'ı her zaman SEVERITY_MODE'a göre ayarla
        if self.SEVERITY_MODE == "3class":
            self.SEVERITY_LABELS = ["minimal", "hafif", "orta_agir"]
        else:
            self.SEVERITY_LABELS = ["minimal", "hafif", "orta", "agir"]
    
    def get_severity_csv(self) -> Path:
        """Severity moduna göre doğru CSV'yi döndür."""
        if self.SEVERITY_MODE == "3class":
            return self.SEVERITY_CSV_3CLASS
        return self.SEVERITY_CSV


# =============================================================================
# MULTI-TASK MODEL
# =============================================================================

class MultiTaskMoodClassifier(PreTrainedModel):
    """
    Multi-task model:
    - Primary: 5-class mood classification
    - Secondary: 4-class severity (sadece depresyon için)
    """
    
    def __init__(self, config, num_mood_labels: int = 5, num_severity_labels: int = 4):
        super().__init__(config)
        
        self.num_mood_labels = num_mood_labels
        self.num_severity_labels = num_severity_labels
        
        # Shared encoder
        self.encoder = AutoModel.from_config(config)
        hidden_size = config.hidden_size
        
        # Dropout
        self.dropout = nn.Dropout(config.hidden_dropout_prob if hasattr(config, 'hidden_dropout_prob') else 0.1)
        
        # Head A: Mood classifier (5 sınıf)
        self.mood_classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_mood_labels)
        )
        
        # Head B: Severity classifier (4 sınıf - sadece depresyon için)
        self.severity_classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_severity_labels)
        )
        
        # Initialize weights
        self.post_init()
    
    def forward(
        self,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        severity_labels: torch.Tensor = None,
        return_dict: bool = True,
        **kwargs
    ):
        """
        Forward pass with multi-task outputs.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            labels: Mood labels (0-4)
            severity_labels: Severity labels (0-3), -1 for non-depresyon samples
            
        Returns:
            MultiTaskOutput with mood_logits, severity_logits, and losses
        """
        # Encoder forward
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        # [CLS] token embedding
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        
        # Head A: Mood logits (tüm örnekler için)
        mood_logits = self.mood_classifier(pooled_output)
        
        # Head B: Severity logits (tüm örnekler için hesapla, loss'ta filtrele)
        severity_logits = self.severity_classifier(pooled_output)
        
        loss = None
        loss_mood = None
        loss_severity = None
        
        if labels is not None:
            # Mood loss (tüm örnekler)
            loss_fct = nn.CrossEntropyLoss()
            loss_mood = loss_fct(mood_logits, labels)
            
            loss = loss_mood
            
            # Severity loss (sadece depresyon + severity_labels var)
            if severity_labels is not None:
                # Mask: depresyon sınıfı VE severity etiketi var (-1 değil)
                mask = (severity_labels != -1)
                
                if mask.sum() > 0:
                    severity_loss_fct = nn.CrossEntropyLoss()
                    loss_severity = severity_loss_fct(
                        severity_logits[mask], 
                        severity_labels[mask]
                    )
                    
                    # Combined loss
                    lambda_sev = getattr(self.config, 'lambda_sev', 0.4)
                    loss = loss_mood + lambda_sev * loss_severity
        
        if not return_dict:
            return (loss, mood_logits, severity_logits)
        
        return MultiTaskOutput(
            loss=loss,
            loss_mood=loss_mood,
            loss_severity=loss_severity,
            mood_logits=mood_logits,
            severity_logits=severity_logits,
            hidden_states=outputs.hidden_states if hasattr(outputs, 'hidden_states') else None,
        )
    
    @classmethod
    def from_pretrained_base(cls, model_name: str, num_mood_labels: int = 5, num_severity_labels: int = 4, lambda_sev: float = 0.4):
        """Load from a base pretrained model."""
        # Try online first, fallback to local cache
        try:
            config = AutoConfig.from_pretrained(model_name)
        except Exception:
            config = AutoConfig.from_pretrained(model_name, local_files_only=True)
        config.lambda_sev = lambda_sev
        
        model = cls(config, num_mood_labels, num_severity_labels)
        
        # Load pretrained encoder weights
        try:
            pretrained = AutoModel.from_pretrained(model_name)
        except Exception:
            pretrained = AutoModel.from_pretrained(model_name, local_files_only=True)
        model.encoder.load_state_dict(pretrained.state_dict())
        
        return model


@dataclass
class MultiTaskOutput:
    """Multi-task model output."""
    loss: Optional[torch.Tensor] = None
    loss_mood: Optional[torch.Tensor] = None
    loss_severity: Optional[torch.Tensor] = None
    mood_logits: Optional[torch.Tensor] = None
    severity_logits: Optional[torch.Tensor] = None
    hidden_states: Optional[Tuple[torch.Tensor]] = None


# =============================================================================
# DATASET
# =============================================================================

class MultiTaskDataset(Dataset):
    """Dataset for multi-task training."""
    
    def __init__(
        self,
        texts: List[str],
        mood_labels: List[int],
        severity_labels: List[int],  # -1 for non-depresyon
        tokenizer,
        max_length: int = 256
    ):
        self.texts = texts
        self.mood_labels = mood_labels
        self.severity_labels = severity_labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.mood_labels[idx], dtype=torch.long),
            'severity_labels': torch.tensor(self.severity_labels[idx], dtype=torch.long),
        }


# =============================================================================
# CUSTOM TRAINER
# =============================================================================

class MultiTaskTrainer(Trainer):
    """Custom trainer for multi-task model."""
    
    def __init__(self, *args, mood_class_weights=None, severity_class_weights=None, lambda_sev=0.4, **kwargs):
        super().__init__(*args, **kwargs)
        self.mood_class_weights = mood_class_weights
        self.severity_class_weights = severity_class_weights
        self.lambda_sev = lambda_sev
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        severity_labels = inputs.pop("severity_labels")
        
        outputs = model(**inputs)
        mood_logits = outputs.mood_logits
        severity_logits = outputs.severity_logits
        
        # Mood loss with class weights (dtype'ı logits ile eşleştir - fp16 uyumu)
        if self.mood_class_weights is not None:
            weights = self.mood_class_weights.to(device=mood_logits.device, dtype=mood_logits.dtype)
            mood_loss_fct = nn.CrossEntropyLoss(weight=weights)
        else:
            mood_loss_fct = nn.CrossEntropyLoss()
        
        loss_mood = mood_loss_fct(mood_logits, labels)
        
        # Severity loss (masked) - dtype'ı logits ile eşleştir
        loss_severity = torch.tensor(0.0, device=mood_logits.device, dtype=mood_logits.dtype)
        mask = (severity_labels != -1)
        
        if mask.sum() > 0:
            if self.severity_class_weights is not None:
                weights = self.severity_class_weights.to(device=severity_logits.device, dtype=severity_logits.dtype)
                sev_loss_fct = nn.CrossEntropyLoss(weight=weights)
            else:
                sev_loss_fct = nn.CrossEntropyLoss()
            
            loss_severity = sev_loss_fct(severity_logits[mask], severity_labels[mask])
        
        # Combined loss
        loss = loss_mood + self.lambda_sev * loss_severity
        
        # Log individual losses
        if self.state.global_step % self.args.logging_steps == 0:
            self.log({
                "loss_mood": loss_mood.item(),
                "loss_severity": loss_severity.item() if mask.sum() > 0 else 0.0,
                "loss_total": loss.item(),
            })
        
        # SequenceClassifierOutput kullan (Trainer uyumlu)
        output = SequenceClassifierOutput(
            loss=loss,
            logits=mood_logits,  # For standard metrics (mood classification)
        )
        # Severity logits'i ayrıca ekle
        output.severity_logits = severity_logits
        output.mood_logits = mood_logits
        
        return (loss, output) if return_outputs else loss
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Override prediction_step for multi-task evaluation."""
        inputs = self._prepare_inputs(inputs)
        
        labels = inputs.pop("labels")
        severity_labels = inputs.pop("severity_labels")
        
        with torch.no_grad():
            outputs = model(**inputs)
            mood_logits = outputs.mood_logits
            severity_logits = outputs.severity_logits
            
            # Compute loss
            if self.mood_class_weights is not None:
                weights = self.mood_class_weights.to(device=mood_logits.device, dtype=mood_logits.dtype)
                mood_loss_fct = nn.CrossEntropyLoss(weight=weights)
            else:
                mood_loss_fct = nn.CrossEntropyLoss()
            
            loss_mood = mood_loss_fct(mood_logits, labels)
            
            loss_severity = torch.tensor(0.0, device=mood_logits.device, dtype=mood_logits.dtype)
            mask = (severity_labels != -1)
            if mask.sum() > 0:
                if self.severity_class_weights is not None:
                    weights = self.severity_class_weights.to(device=severity_logits.device, dtype=severity_logits.dtype)
                    sev_loss_fct = nn.CrossEntropyLoss(weight=weights)
                else:
                    sev_loss_fct = nn.CrossEntropyLoss()
                loss_severity = sev_loss_fct(severity_logits[mask], severity_labels[mask])
            
            loss = loss_mood + self.lambda_sev * loss_severity
        
        if prediction_loss_only:
            return (loss, None, None)
        
        return (loss, mood_logits, labels)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_combined_data(config: MultiTaskConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and combine clinical + synthetic data with severity labels.
    
    Returns:
        train_df, val_df, test_df with columns: text, mood_label, mood_label_id, severity_label
    """
    logger.info("="*60)
    logger.info("Loading Multi-Task Data")
    logger.info("="*60)
    
    mood_label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    sev_label2id = {label: i for i, label in enumerate(config.SEVERITY_LABELS)}
    
    # 1. Clinical data
    clinical_df = pd.read_csv(config.CLINICAL_CSV)
    clinical_df['text'] = clinical_df['text'].astype(str).str.strip()
    clinical_df['label'] = clinical_df['label'].str.strip().str.lower()
    clinical_df = clinical_df[clinical_df['label'].isin(config.MOOD_LABELS)].copy()
    clinical_df['mood_label_id'] = clinical_df['label'].map(mood_label2id)
    clinical_df['source'] = 'clinical'
    
    # Clinical için severity yok (şimdilik -1)
    clinical_df['severity_label'] = -1
    
    logger.info(f"Clinical: {len(clinical_df)} samples")
    
    # 2. Severity data (Türkçe depresyon) - Dengeli versiyon kullan
    severity_csv = config.get_severity_csv()
    logger.info(f"Severity CSV: {severity_csv} (mode: {config.SEVERITY_MODE})")
    
    severity_df = pd.read_csv(severity_csv)
    severity_df['text'] = severity_df['text'].astype(str).str.strip()
    severity_df['label'] = 'depresyon'  # Hepsi depresyon
    severity_df['mood_label_id'] = config.DEPRESYON_IDX
    severity_df['severity_label'] = severity_df['severity'].astype(int)
    severity_df['source'] = 'severity_reddit'
    
    logger.info(f"Severity data: {len(severity_df)} samples")
    logger.info(f"Severity distribution:\n{severity_df['severity_label'].value_counts()}")
    
    # 3. Synthetic data (opsiyonel)
    if config.SYNTHETIC_CSV.exists():
        syn_df = pd.read_csv(config.SYNTHETIC_CSV)
        syn_df = syn_df.rename(columns={'label_5class': 'label'})
        syn_df['text'] = syn_df['text'].astype(str).str.strip()
        syn_df['label'] = syn_df['label'].str.strip().str.lower()
        syn_df = syn_df[syn_df['label'].isin(config.MOOD_LABELS)].copy()
        syn_df['mood_label_id'] = syn_df['label'].map(mood_label2id)
        syn_df['severity_label'] = -1  # Synthetic için severity yok
        syn_df['source'] = 'synthetic'
        logger.info(f"Synthetic: {len(syn_df)} samples")
    else:
        syn_df = pd.DataFrame()
    
    # Combine
    combined_df = pd.concat([clinical_df, severity_df, syn_df], ignore_index=True)
    combined_df = combined_df.dropna(subset=['text', 'mood_label_id'])
    
    logger.info(f"\nTotal combined: {len(combined_df)} samples")
    logger.info(f"Mood distribution:\n{combined_df['label'].value_counts()}")
    logger.info(f"Samples with severity: {(combined_df['severity_label'] != -1).sum()}")
    
    # Split - stratify by mood label
    train_val_df, test_df = train_test_split(
        combined_df,
        test_size=config.CLINICAL_TEST_RATIO,
        random_state=config.SEED,
        stratify=combined_df['mood_label_id']
    )
    
    val_size = config.CLINICAL_VAL_RATIO / (1 - config.CLINICAL_TEST_RATIO)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=config.SEED,
        stratify=train_val_df['mood_label_id']
    )
    
    logger.info(f"\n📊 Data Splits:")
    logger.info(f"   Train: {len(train_df)} samples ({(train_df['severity_label'] != -1).sum()} with severity)")
    logger.info(f"   Val:   {len(val_df)} samples ({(val_df['severity_label'] != -1).sum()} with severity)")
    logger.info(f"   Test:  {len(test_df)} samples ({(test_df['severity_label'] != -1).sum()} with severity)")
    
    return train_df, val_df, test_df


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute metrics for mood classification."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_recall = recall_score(labels, preds, average='macro', zero_division=0)
    weighted_recall = recall_score(labels, preds, average='weighted', zero_division=0)
    # Macro AUC (one-vs-rest)
    try:
        from sklearn.preprocessing import label_binarize
        n_classes = logits.shape[1]
        labels_bin = label_binarize(labels, classes=list(range(n_classes)))
        import scipy.special
        probs = scipy.special.softmax(logits, axis=1)
        from sklearn.metrics import roc_auc_score
        macro_auc = roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr')
    except Exception:
        macro_auc = None
    return {
        'accuracy': accuracy_score(labels, preds),
        'macro_f1': f1_score(labels, preds, average='macro'),
        'weighted_f1': f1_score(labels, preds, average='weighted'),
        'macro_recall': macro_recall,
        'weighted_recall': weighted_recall,
        'macro_auc': macro_auc
    }


# =============================================================================
# TRAINING
# =============================================================================


def train_multitask(config: MultiTaskConfig):
    """Train multi-task model."""
    logger.info("\n" + "="*60)
    logger.info("🎯 MULTI-TASK SEVERITY MODEL TRAINING")
    logger.info("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Load data
    train_df, val_df, test_df = load_combined_data(config)
    
    # Tokenizer (try online, fallback to local cache)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    except Exception:
        logger.warning("Online loading failed, using local cache...")
        tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, local_files_only=True)
    
    # Create datasets
    train_dataset = MultiTaskDataset(
        texts=train_df['text'].tolist(),
        mood_labels=train_df['mood_label_id'].tolist(),
        severity_labels=train_df['severity_label'].tolist(),
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH
    )
    
    val_dataset = MultiTaskDataset(
        texts=val_df['text'].tolist(),
        mood_labels=val_df['mood_label_id'].tolist(),
        severity_labels=val_df['severity_label'].tolist(),
        tokenizer=tokenizer,
        max_length=config.MAX_LENGTH
    )
    
    # Model
    model = MultiTaskMoodClassifier.from_pretrained_base(
        config.BASE_MODEL,
        num_mood_labels=len(config.MOOD_LABELS),
        num_severity_labels=len(config.SEVERITY_LABELS),
        lambda_sev=config.LAMBDA_SEV
    )
    
    # Class weights
    mood_labels = train_df['mood_label_id'].tolist()
    mood_class_weights = compute_class_weight('balanced', classes=np.unique(mood_labels), y=mood_labels)
    mood_class_weights = torch.tensor(mood_class_weights, dtype=torch.float32)
    logger.info(f"Mood class weights: {mood_class_weights.tolist()}")
    
    # Severity class weights (sadece severity olan örneklerden)
    sev_df = train_df[train_df['severity_label'] != -1]
    if len(sev_df) > 0:
        sev_labels = sev_df['severity_label'].tolist()
        sev_class_weights = compute_class_weight('balanced', classes=np.unique(sev_labels), y=sev_labels)
        sev_class_weights = torch.tensor(sev_class_weights, dtype=torch.float32)
        logger.info(f"Severity class weights: {sev_class_weights.tolist()}")
    else:
        sev_class_weights = None
    
    # Training args
    training_args = TrainingArguments(
        output_dir=str(config.OUTPUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=16,
        num_train_epochs=config.EPOCHS,
        weight_decay=0.01,
        warmup_ratio=config.WARMUP_RATIO,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.SEED,
    )
    
    # Trainer
    trainer = MultiTaskTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EpochLoggerCallback(), EarlyStoppingCallback(early_stopping_patience=3)],
        mood_class_weights=mood_class_weights,
        severity_class_weights=sev_class_weights,
        lambda_sev=config.LAMBDA_SEV,
    )
    
    # Train
    logger.info("Starting multi-task training...")
    trainer.train()
    
    # Save
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.OUTPUT_DIR))
    tokenizer.save_pretrained(str(config.OUTPUT_DIR))
    
    # Save config
    with open(config.OUTPUT_DIR / "multitask_config.json", 'w') as f:
        json.dump({
            'mood_labels': config.MOOD_LABELS,
            'severity_labels': config.SEVERITY_LABELS,
            'lambda_sev': config.LAMBDA_SEV,
            'base_model': config.BASE_MODEL,
            'severity_mode': config.SEVERITY_MODE,
        }, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n✅ Model saved to: {config.OUTPUT_DIR}")
    
    # Return trainer, test_df ve split boyutları
    split_info = {
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df)
    }
    
    return trainer, test_df, split_info


# =============================================================================
# JSON RESULT SAVING
# =============================================================================

def save_eval_results_to_json(
    results_dict: Dict[str, Any],
    output_dir: Path,
    severity_mode: str,
    append: bool = True
) -> Path:
    """
    Evaluation sonuçlarını JSON formatında kaydet.
    
    Args:
        results_dict: Tüm metrikleri içeren sözlük
        output_dir: Çıktı klasörü
        severity_mode: '3class' veya '4class'
        append: True ise mevcut dosyaya ekle, False ise üzerine yaz
        
    Returns:
        JSON dosyasının yolu
    """
    # results/ klasörünü oluştur
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Dosya adı
    json_filename = f"severity_eval_{severity_mode}.json"
    json_path = results_dir / json_filename
    
    if append and json_path.exists():
        # Mevcut dosyayı oku ve listeye dönüştür
        with open(json_path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        
        # Eğer liste değilse, listeye çevir
        if not isinstance(existing_data, list):
            existing_data = [existing_data]
        
        # Yeni sonucu ekle
        existing_data.append(results_dict)
        final_data = existing_data
    else:
        # Yeni liste oluştur
        final_data = [results_dict]
    
    # JSON'a yaz
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"📁 Evaluation results saved to: {json_path}")
    
    # Ayrıca output_dir'e de kopyala (timestamped)
    timestamp_str = results_dict['timestamp'].replace(':', '-').replace('.', '-')
    output_json_path = output_dir / f"eval_results_{timestamp_str}.json"
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    logger.info(f"📁 Copy saved to: {output_json_path}")
    
    return json_path


def build_evaluation_results(
    mood_actuals: List[int],
    mood_preds: List[int],
    sev_actuals: List[int],
    sev_preds: List[int],
    config: MultiTaskConfig,
    train_samples: int,
    val_samples: int,
    test_samples: int
) -> Dict[str, Any]:
    """
    Tüm evaluation sonuçlarını yapılandırılmış bir sözlük olarak oluştur.
    
    Returns:
        İstenen JSON şemasına uygun sözlük
    """
    
    # === MAIN TASK (MOOD) METRICS ===
    mood_accuracy = accuracy_score(mood_actuals, mood_preds)
    mood_macro_f1 = f1_score(mood_actuals, mood_preds, average='macro')
    mood_weighted_f1 = f1_score(mood_actuals, mood_preds, average='weighted')
    
    # Per-class metrics for mood
    mood_precision = precision_score(mood_actuals, mood_preds, average=None, zero_division=0)
    mood_recall = recall_score(mood_actuals, mood_preds, average=None, zero_division=0)
    mood_f1_per_class = f1_score(mood_actuals, mood_preds, average=None, zero_division=0)
    
    mood_per_class = {}
    for i, label in enumerate(config.MOOD_LABELS):
        mood_per_class[label] = {
            "precision": round(float(mood_precision[i]), 4),
            "recall": round(float(mood_recall[i]), 4),
            "f1": round(float(mood_f1_per_class[i]), 4)
        }
    
    # Mood confusion matrix
    mood_conf_matrix = confusion_matrix(mood_actuals, mood_preds).tolist()
    
    # === SEVERITY TASK METRICS ===
    severity_metrics = None
    if len(sev_preds) > 0 and len(sev_actuals) > 0:
        sev_accuracy = accuracy_score(sev_actuals, sev_preds)
        sev_macro_f1 = f1_score(sev_actuals, sev_preds, average='macro')
        sev_weighted_f1 = f1_score(sev_actuals, sev_preds, average='weighted')
        
        # Per-class metrics for severity
        sev_precision = precision_score(sev_actuals, sev_preds, average=None, zero_division=0)
        sev_recall = recall_score(sev_actuals, sev_preds, average=None, zero_division=0)
        sev_f1_per_class = f1_score(sev_actuals, sev_preds, average=None, zero_division=0)
        
        sev_per_class = {}
        for i, label in enumerate(config.SEVERITY_LABELS):
            sev_per_class[label] = {
                "precision": round(float(sev_precision[i]), 4),
                "recall": round(float(sev_recall[i]), 4),
                "f1": round(float(sev_f1_per_class[i]), 4)
            }
        
        # Severity confusion matrix
        sev_conf_matrix = confusion_matrix(sev_actuals, sev_preds).tolist()
        
        severity_metrics = {
            "num_classes": len(config.SEVERITY_LABELS),
            "labels": config.SEVERITY_LABELS,
            "accuracy": round(sev_accuracy, 4),
            "macro_f1": round(sev_macro_f1, 4),
            "weighted_f1": round(sev_weighted_f1, 4),
            "per_class": sev_per_class,
            "confusion_matrix": sev_conf_matrix,
            "num_eval_samples": len(sev_preds)
        }
    
    # === BUILD FINAL RESULT DICT ===
    results_dict = {
        "timestamp": datetime.now().isoformat(),
        "severity_mode": config.SEVERITY_MODE,
        "data": {
            "train_file": str(config.get_severity_csv()),
            "clinical_file": str(config.CLINICAL_CSV),
            "num_train_samples": train_samples,
            "num_val_samples": val_samples,
            "num_test_samples": test_samples
        },
        "config": {
            "base_model": config.BASE_MODEL,
            "num_epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "lambda_severity": config.LAMBDA_SEV,
            "max_length": config.MAX_LENGTH,
            "warmup_ratio": config.WARMUP_RATIO,
            "seed": config.SEED,
            "early_stopping_patience": 3  # EarlyStoppingCallback'ten
        },
        "metrics": {
            "main_task": {
                "task_name": "5-class mood classification",
                "labels": config.MOOD_LABELS,
                "accuracy": round(mood_accuracy, 4),
                "macro_f1": round(mood_macro_f1, 4),
                "weighted_f1": round(mood_weighted_f1, 4),
                "per_class": mood_per_class,
                "confusion_matrix": mood_conf_matrix,
                "num_eval_samples": len(mood_preds)
            },
            "severity_task": severity_metrics
        },
        "output_dir": str(config.OUTPUT_DIR)
    }
    
    return results_dict


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_multitask(
    model, 
    tokenizer, 
    test_df: pd.DataFrame, 
    config: MultiTaskConfig,
    train_samples: int = 0,
    val_samples: int = 0
) -> Dict[str, Any]:
    """
    Evaluate both mood and severity tasks and save results to JSON.
    
    Args:
        model: Trained multi-task model
        tokenizer: Tokenizer
        test_df: Test dataframe
        config: Configuration
        train_samples: Number of training samples (for JSON logging)
        val_samples: Number of validation samples (for JSON logging)
        
    Returns:
        Results dictionary (also saved to JSON)
    """
    logger.info("\n" + "="*60)
    logger.info("📊 MULTI-TASK EVALUATION")
    logger.info("="*60)
    
    device = next(model.parameters()).device
    model.eval()
    
    mood_preds = []
    mood_actuals = []
    sev_preds = []
    sev_actuals = []
    
    mood_label2id = {label: i for i, label in enumerate(config.MOOD_LABELS)}
    
    for _, row in test_df.iterrows():
        inputs = tokenizer(
            row['text'],
            return_tensors='pt',
            truncation=True,
            max_length=config.MAX_LENGTH,
            padding=True
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Mood prediction
        mood_pred = outputs.mood_logits.argmax(dim=-1).item()
        mood_actual = int(row['mood_label_id'])
        mood_preds.append(mood_pred)
        mood_actuals.append(mood_actual)
        
        # Severity prediction (sadece depresyon için)
        if row['severity_label'] != -1:
            sev_pred = outputs.severity_logits.argmax(dim=-1).item()
            sev_preds.append(sev_pred)
            sev_actuals.append(int(row['severity_label']))
    
    # Mood metrics
    print("\n" + "="*60)
    print("🎯 MOOD CLASSIFICATION RESULTS")
    print("="*60)
    print(classification_report(mood_actuals, mood_preds, target_names=config.MOOD_LABELS))
    
    mood_conf = confusion_matrix(mood_actuals, mood_preds)
    print("\nConfusion Matrix (Mood):")
    print(f"   {'  '.join([l[:4] for l in config.MOOD_LABELS])}")
    for i, row in enumerate(mood_conf):
        print(f"   {config.MOOD_LABELS[i][:4]}: {row}")
    
    # Severity metrics (eğer veri varsa)
    if len(sev_preds) > 0:
        print("\n" + "="*60)
        print("📈 SEVERITY CLASSIFICATION RESULTS")
        print("="*60)
        print(f"Samples with severity: {len(sev_preds)}")
        print(classification_report(sev_actuals, sev_preds, target_names=config.SEVERITY_LABELS))
        
        sev_conf = confusion_matrix(sev_actuals, sev_preds)
        print("\nConfusion Matrix (Severity):")
        print(f"   {'  '.join([l[:4] for l in config.SEVERITY_LABELS])}")
        for i, row in enumerate(sev_conf):
            print(f"   {config.SEVERITY_LABELS[i][:4]}: {row}")
    else:
        print("\n⚠️ No severity samples in test set!")
    
    # =========================================================================
    # BUILD STRUCTURED RESULTS DICTIONARY
    # =========================================================================
    print("\n" + "="*60)
    print("📁 SAVING STRUCTURED RESULTS TO JSON")
    print("="*60)
    
    # Build comprehensive results dict
    results_dict = build_evaluation_results(
        mood_actuals=mood_actuals,
        mood_preds=mood_preds,
        sev_actuals=sev_actuals,
        sev_preds=sev_preds,
        config=config,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=len(test_df)
    )
    
    # Output dir'i oluştur (eğer yoksa)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save to results/ directory (with append mode)
    json_path = save_eval_results_to_json(
        results_dict=results_dict,
        output_dir=config.OUTPUT_DIR,
        severity_mode=config.SEVERITY_MODE,
        append=True
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("📊 EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Severity Mode: {config.SEVERITY_MODE}")
    print(f"  Main Task (Mood):")
    print(f"    - Accuracy:    {results_dict['metrics']['main_task']['accuracy']:.4f}")
    print(f"    - Macro F1:    {results_dict['metrics']['main_task']['macro_f1']:.4f}")
    print(f"    - Weighted F1: {results_dict['metrics']['main_task']['weighted_f1']:.4f}")
    
    if results_dict['metrics']['severity_task']:
        sev = results_dict['metrics']['severity_task']
        print(f"  Severity Task ({sev['num_classes']}-class):")
        print(f"    - Accuracy:    {sev['accuracy']:.4f}")
        print(f"    - Macro F1:    {sev['macro_f1']:.4f}")
        print(f"    - Weighted F1: {sev['weighted_f1']:.4f}")
    
    print(f"\n💾 Results saved to:")
    print(f"   - {json_path}")
    print(f"   - {config.OUTPUT_DIR}/eval_results_*.json")
    
    return results_dict


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Multi-Task Severity Training")
    parser.add_argument("--lambda_sev", type=float, default=0.4, help="Severity loss weight")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--severity_mode", type=str, choices=["4class", "3class"], default="4class",
                        help="Severity sınıf sayısı: 4class (minimal/hafif/orta/agir) veya 3class (minimal/hafif/orta_agir)")
    parser.add_argument("--eval_only", action="store_true", help="Only run evaluation")
    args = parser.parse_args()
    
    config = MultiTaskConfig()
    config.LAMBDA_SEV = args.lambda_sev
    config.EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.SEVERITY_MODE = args.severity_mode
    
    # Post-init'i tekrar çağır (severity labels güncellensin)
    config.__post_init__()
    
    # Çıktı klasörünü severity moduna göre ayarla
    config.OUTPUT_DIR = Path(f"models/multitask-severity-{args.severity_mode}")
    
    # Set seeds
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    print("\n" + "="*60)
    print("🚀 MULTI-TASK SEVERITY MODEL")
    print("="*60)
    print(f"""
    Configuration:
    - Base Model: {config.BASE_MODEL}
    - Severity Mode: {config.SEVERITY_MODE}
    - Severity CSV: {config.get_severity_csv()}
    - Lambda (severity): {config.LAMBDA_SEV}
    - Epochs: {config.EPOCHS}
    - Batch Size: {config.BATCH_SIZE}
    - Learning Rate: {config.LEARNING_RATE}
    - Mood Labels: {config.MOOD_LABELS}
    - Severity Labels: {config.SEVERITY_LABELS}
    - Output Dir: {config.OUTPUT_DIR}
    """)
    
    if args.eval_only:
        # Load model and evaluate
        logger.info("Loading model for evaluation...")
        model = MultiTaskMoodClassifier.from_pretrained_base(config.BASE_MODEL)
        # Load weights...
        # evaluate_multitask(model, tokenizer, test_df, config)
    else:
        # Train and evaluate
        trainer, test_df, split_info = train_multitask(config)
        
        tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
        results = evaluate_multitask(
            model=trainer.model, 
            tokenizer=tokenizer, 
            test_df=test_df, 
            config=config,
            train_samples=split_info['train_samples'],
            val_samples=split_info['val_samples']
        )
        
        # Final summary
        print("\n" + "="*60)
        print("📊 FINAL RESULTS SUMMARY")
        print("="*60)
        print(f"  Main Task Macro F1:     {results['metrics']['main_task']['macro_f1']:.4f}")
        if results['metrics']['severity_task']:
            print(f"  Severity Task Macro F1: {results['metrics']['severity_task']['macro_f1']:.4f}")
    
    print("\n✅ COMPLETE!")



if __name__ == "__main__":
    main()
