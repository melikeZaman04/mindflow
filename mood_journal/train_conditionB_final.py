#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CONDITION B FINAL TRAINING
==========================
Clinical + Full Synthetic (595 + 1000 train)
3 epochs, macro F1 focus
Full evaluation + model saving
"""

import sys
import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorWithPadding,
    set_seed,
)

warnings.filterwarnings('ignore')

# Fix Windows Unicode issues
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Constants
LABEL_NAMES = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
SEED = 42


def safe_print(msg: str):
    """Unicode-safe print for Windows."""
    try:
        print(msg)
    except UnicodeEncodeError:
        # Fallback to ASCII
        print(msg.encode('ascii', errors='replace').decode('ascii'))


def setup_logging(log_file: str):
    """Setup logging to file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def load_clinical_data(path: str, logger) -> pd.DataFrame:
    """Load clinical dataset."""
    logger.info(f"Loading clinical data: {path}")
    df = pd.read_csv(path)
    
    # Detect label column
    label_col = None
    for col in ['label', 'mood', 'label_5class', 'target']:
        if col in df.columns:
            label_col = col
            break
    
    if label_col is None:
        raise ValueError(f"No label column found in {path}")
    
    df = df.rename(columns={label_col: 'label'})
    df = df[['text', 'label']].copy()
    df['text'] = df['text'].astype(str)
    df['label'] = df['label'].astype(str)
    
    # Filter empty
    df = df[df['text'].str.strip() != ''].copy()
    df = df[df['label'].str.strip() != ''].copy()
    
    logger.info(f"  Loaded {len(df)} samples")
    return df.reset_index(drop=True)


def load_synthetic_data(path: str, logger) -> pd.DataFrame:
    """Load synthetic dataset."""
    logger.info(f"Loading synthetic data: {path}")
    df = pd.read_csv(path)
    
    # Detect label column
    label_col = None
    for col in ['label', 'label_5class', 'mood', 'target']:
        if col in df.columns:
            label_col = col
            break
    
    if label_col is None:
        raise ValueError(f"No label column found in {path}")
    
    df = df.rename(columns={label_col: 'label'})
    df = df[['text', 'label']].copy()
    df['text'] = df['text'].astype(str)
    df['label'] = df['label'].astype(str)
    
    # Filter empty
    df = df[df['text'].str.strip() != ''].copy()
    df = df[df['label'].str.strip() != ''].copy()
    
    logger.info(f"  Loaded {len(df)} samples")
    return df.reset_index(drop=True)


def split_clinical_data(df: pd.DataFrame, seed: int, logger) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split clinical data: 70% train, 15% val, 15% test (stratified)."""
    logger.info("Splitting clinical data (stratified 70/15/15)...")
    
    # Map labels to int
    label2id = {label: idx for idx, label in enumerate(LABEL_NAMES)}
    df['label_id'] = df['label'].map(label2id)
    
    # Split: 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=seed, stratify=df['label_id']
    )
    
    # Split temp: 50/50 -> val/test
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed, stratify=temp_df['label_id']
    )
    
    logger.info(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def prepare_conditionB_dataset(
    clinical_path: str,
    synthetic_path: str,
    seed: int,
    logger
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Prepare Condition B dataset:
    - Clinical: split into train/val/test
    - Synthetic: add ALL to train only
    """
    logger.info("=" * 80)
    logger.info("PREPARING CONDITION B DATASET")
    logger.info("=" * 80)
    
    # Load data
    clinical_df = load_clinical_data(clinical_path, logger)
    synthetic_df = load_synthetic_data(synthetic_path, logger)
    
    # Split clinical
    train_clinical, val_df, test_df = split_clinical_data(clinical_df, seed, logger)
    
    # Add synthetic to train only
    train_df = pd.concat([train_clinical, synthetic_df], ignore_index=True)
    
    # Shuffle train
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Log distributions
    logger.info("\nFINAL DATASET SUMMARY:")
    logger.info(f"  Train: {len(train_df)} samples (clinical: {len(train_clinical)}, synthetic: {len(synthetic_df)})")
    logger.info(f"  Val:   {len(val_df)} samples")
    logger.info(f"  Test:  {len(test_df)} samples")
    
    logger.info("\nTRAIN CLASS DISTRIBUTION:")
    for label in LABEL_NAMES:
        count = (train_df['label'] == label).sum()
        logger.info(f"  {label:12s}: {count:4d}")
    
    logger.info("\nVAL CLASS DISTRIBUTION:")
    for label in LABEL_NAMES:
        count = (val_df['label'] == label).sum()
        logger.info(f"  {label:12s}: {count:4d}")
    
    logger.info("\nTEST CLASS DISTRIBUTION:")
    for label in LABEL_NAMES:
        count = (test_df['label'] == label).sum()
        logger.info(f"  {label:12s}: {count:4d}")
    
    return train_df, val_df, test_df


def tokenize_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    max_length: int,
    logger
):
    """Tokenize and encode datasets."""
    logger.info(f"\nTokenizing datasets (max_length={max_length})...")
    
    # Create label mapping
    label2id = {label: idx for idx, label in enumerate(LABEL_NAMES)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    # Encode labels
    train_df['label_id'] = train_df['label'].map(label2id)
    val_df['label_id'] = val_df['label'].map(label2id)
    test_df['label_id'] = test_df['label'].map(label2id)
    
    # Convert to HF Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']])
    val_dataset = Dataset.from_pandas(val_df[['text', 'label_id']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label_id']])
    
    # Tokenize function
    def tokenize_fn(examples):
        return tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=max_length
        )
    
    # Apply tokenization
    train_dataset = train_dataset.map(tokenize_fn, batched=True)
    val_dataset = val_dataset.map(tokenize_fn, batched=True)
    test_dataset = test_dataset.map(tokenize_fn, batched=True)
    
    # Rename label column
    train_dataset = train_dataset.rename_column("label_id", "labels")
    val_dataset = val_dataset.rename_column("label_id", "labels")
    test_dataset = test_dataset.rename_column("label_id", "labels")
    
    # Set format
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    
    logger.info("  Tokenization complete!")
    return train_dataset, val_dataset, test_dataset, label2id, id2label


def compute_metrics(pred):
    """Compute metrics for evaluation."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    # Overall metrics
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0, labels=range(len(LABEL_NAMES))
    )
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
    }


class MetricsCallback(TrainerCallback):
    """Callback to log training/validation metrics for plotting."""
    
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.val_macro_f1s = []
        self.epochs = []
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            # Training loss
            if 'loss' in logs:
                self.train_losses.append(logs['loss'])
            
            # Validation metrics
            if 'eval_loss' in logs:
                self.val_losses.append(logs['eval_loss'])
            if 'eval_macro_f1' in logs:
                self.val_macro_f1s.append(logs['eval_macro_f1'])
                self.epochs.append(state.epoch)


def train_model(
    train_dataset,
    val_dataset,
    model_name: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    use_class_weights: bool,
    train_df: pd.DataFrame,
    logger
):
    """Train the model."""
    logger.info("=" * 80)
    logger.info("TRAINING MODEL")
    logger.info("=" * 80)
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Learning rate: {lr}")
    logger.info(f"  Use class weights: {use_class_weights}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"  Device: {device}")
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_NAMES),
        id2label={i: label for i, label in enumerate(LABEL_NAMES)},
        label2id={label: i for i, label in enumerate(LABEL_NAMES)},
    )
    
    # Class weights
    if use_class_weights:
        label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
        train_labels = train_df['label'].map(label2id).values
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.arange(len(LABEL_NAMES)),
            y=train_labels
        )
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        logger.info(f"  Class weights: {class_weights}")
        
        # Custom Trainer with weighted loss
        class WeightedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)
                loss = loss_fct(logits, labels)
                return (loss, outputs) if return_outputs else loss
        
        TrainerClass = WeightedTrainer
    else:
        TrainerClass = Trainer
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="epoch",
        logging_steps=50,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,  # Windows compatibility
        report_to=[],  # Disable wandb/tensorboard
    )
    
    # Callback
    metrics_callback = MetricsCallback()
    
    # Trainer
    trainer = TrainerClass(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[metrics_callback],
    )
    
    # Train
    logger.info("\nStarting training...")
    trainer.train()
    logger.info("Training complete!")
    
    return trainer, metrics_callback


def evaluate_and_save(
    trainer,
    test_dataset,
    test_df: pd.DataFrame,
    metrics_callback,
    output_dir: str,
    logger
):
    """Evaluate on test set and save all results."""
    logger.info("=" * 80)
    logger.info("EVALUATION ON TEST SET")
    logger.info("=" * 80)
    
    # Predict
    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(-1)
    labels = predictions.label_ids
    
    # Metrics
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    
    logger.info(f"\nTEST RESULTS:")
    logger.info(f"  Accuracy:    {accuracy:.4f}")
    logger.info(f"  Macro F1:    {macro_f1:.4f}")
    logger.info(f"  Weighted F1: {weighted_f1:.4f}")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0, labels=range(len(LABEL_NAMES))
    )
    
    logger.info("\nPER-CLASS METRICS:")
    for i, label in enumerate(LABEL_NAMES):
        logger.info(f"  {label:12s}: P={precision[i]:.4f}, R={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")
        if label == 'stres':
            logger.info(f"    >>> STRES class: Precision={precision[i]:.4f}, Recall={recall[i]:.4f}, F1={f1[i]:.4f}")
    
    # Save metrics JSON
    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i, label in enumerate(LABEL_NAMES)
        }
    }
    
    metrics_file = Path(output_dir) / "conditionB_final_metrics.json"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"\nMetrics saved: {metrics_file}")
    
    # Classification report
    report = classification_report(
        labels, preds,
        target_names=LABEL_NAMES,
        zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    
    # Save report
    report_file = Path(output_dir) / "conditionB_final_report.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("CONDITION B FINAL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Accuracy:    {accuracy:.4f}\n")
        f.write(f"Macro F1:    {macro_f1:.4f}\n")
        f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write("-" * 80 + "\n")
        f.write(report)
        f.write("\n\nCONFUSION MATRIX:\n")
        f.write("-" * 80 + "\n")
        f.write(str(cm))
    logger.info(f"Report saved: {report_file}")
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, LABEL_NAMES, output_dir, logger)
    
    # Plot training curves
    plot_training_curves(metrics_callback, output_dir, logger)
    
    return metrics


def plot_confusion_matrix(cm, labels, output_dir, logger):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Condition B Final', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    cm_file = Path(output_dir) / "conditionB_final_confusion_matrix.png"
    plt.savefig(cm_file, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved: {cm_file}")


def plot_training_curves(metrics_callback, output_dir, logger):
    """Plot training/validation curves."""
    if not metrics_callback.epochs:
        logger.warning("No training metrics to plot")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    if metrics_callback.val_losses:
        ax1.plot(metrics_callback.epochs, metrics_callback.val_losses, 'o-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
    
    # F1 curves
    if metrics_callback.val_macro_f1s:
        ax2.plot(metrics_callback.epochs, metrics_callback.val_macro_f1s, 's-', label='Val Macro F1', linewidth=2, color='green')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Macro F1', fontsize=12)
        ax2.set_title('Validation Macro F1', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    curves_file = Path(output_dir) / "conditionB_final_train_val_curves.png"
    plt.savefig(curves_file, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Training curves saved: {curves_file}")


def save_model_and_tokenizer(trainer, tokenizer, output_dir, logger):
    """Save model and tokenizer."""
    model_dir = Path(output_dir) / "conditionB_final"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\nSaving model and tokenizer to: {model_dir}")
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    logger.info("Model and tokenizer saved!")


def main():
    parser = argparse.ArgumentParser(description="Condition B Final Training")
    parser.add_argument("--clinical_path", default="mood_journal/data/clinical_mood_clinical_v1v2_dedup.csv")
    parser.add_argument("--synthetic_path", default="mood_journal/data/synthetic_mood_dataset.csv")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--log_file", default="outputs/conditionB_final.log")
    parser.add_argument("--model_name", default="dbmdz/distilbert-base-turkish-cased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--use_class_weights", action='store_true', help="Use class weights for imbalanced data")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(SEED)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logging(args.log_file)
    
    logger.info("=" * 80)
    logger.info("CONDITION B FINAL TRAINING")
    logger.info("=" * 80)
    logger.info(f"Clinical: {args.clinical_path}")
    logger.info(f"Synthetic: {args.synthetic_path}")
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Max length: {args.max_len}")
    logger.info(f"Class weights: {args.use_class_weights}")
    
    # Load tokenizer
    logger.info("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Prepare dataset
    train_df, val_df, test_df = prepare_conditionB_dataset(
        args.clinical_path,
        args.synthetic_path,
        SEED,
        logger
    )
    
    # Tokenize
    train_dataset, val_dataset, test_dataset, label2id, id2label = tokenize_datasets(
        train_df, val_df, test_df, tokenizer, args.max_len, logger
    )
    
    # Train
    trainer, metrics_callback = train_model(
        train_dataset,
        val_dataset,
        args.model_name,
        args.results_dir,
        args.epochs,
        args.batch_size,
        args.lr,
        args.use_class_weights,
        train_df,
        logger
    )
    
    # Evaluate
    evaluate_and_save(
        trainer,
        test_dataset,
        test_df,
        metrics_callback,
        args.results_dir,
        logger
    )
    
    # Save model
    save_model_and_tokenizer(trainer, tokenizer, args.models_dir, logger)
    
    logger.info("\n" + "=" * 80)
    logger.info("ALL DONE! CONDITION B FINAL TRAINING COMPLETE")
    logger.info("=" * 80)
    safe_print("\nTraining complete! Check results/ and models/ directories.")


if __name__ == "__main__":
    main()
