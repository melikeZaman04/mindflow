#!/usr/bin/env python3
"""
MOOD CLASSIFICATION ABLATION STUDY
===================================

A/B/C karşılaştırması:
  A) clinical_only            (850)
  B) clinical_plus_synth_full (850 + 1000)
  C) clinical_plus_synth_half (850 + 500)

Aynı train/val/test split kullanılır (seed=42, stratified).
Synthetic veri SADECE train'e eklenir (val/test'e karışmaz).

Usage:
    python run_mood_ablation.py --epochs 1
    python run_mood_ablation.py --epochs 3 --batch_size 16
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# LABELS - sabit
LABEL_NAMES = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]


def load_clinical_data(path: str) -> pd.DataFrame:
    """Clinical dataset yükle."""
    df = pd.read_csv(path)
    
    # Label kolonu tespit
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
    
    return df.reset_index(drop=True)


def load_synthetic_data(path: str, n_samples: int = None) -> pd.DataFrame:
    """Synthetic dataset yükle, opsiyonel sample al."""
    df = pd.read_csv(path)
    
    # Label kolonu tespit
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
    
    # Sample if requested
    if n_samples is not None and n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42).reset_index(drop=True)
    
    return df


def split_clinical_data(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clinical data'yı train/val/test'e böl (stratified)."""
    # Encode labels
    label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    df['label_id'] = df['label'].map(label2id)
    
    # Split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=seed, stratify=df['label_id']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed, stratify=temp_df['label_id']
    )
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def prepare_dataset(
    condition: str,
    clinical_path: str,
    synthetic_path: str,
    bipolar_boost_path: str = None,
    use_bipolar_boost: bool = False,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Condition'a göre dataset hazırla.
    
    Args:
        use_bipolar_boost: If True, adds bipolar_boost to train set only
    
    Returns:
        train_df, val_df, test_df
    """
    logger.info(f"\n{'=' * 80}")
    logger.info(f"📦 Preparing dataset for condition: {condition}")
    logger.info(f"{'=' * 80}")
    
    # Clinical data yükle
    clinical_df = load_clinical_data(clinical_path)
    logger.info(f"   Clinical loaded: {len(clinical_df)} samples")
    
    # Split clinical (aynı split tüm conditions için)
    train_clinical, val_df, test_df = split_clinical_data(clinical_df, seed=seed)
    logger.info(f"   Clinical split: train={len(train_clinical)}, val={len(val_df)}, test={len(test_df)}")
    
    # Bipolar boost yükle (sadece use_bipolar_boost=True ise)
    bipolar_boost_df = pd.DataFrame(columns=['text', 'label'])
    if use_bipolar_boost and bipolar_boost_path:
        try:
            bipolar_boost_df = pd.read_csv(bipolar_boost_path)
            bipolar_boost_df = bipolar_boost_df[['text', 'label']].copy()
            bipolar_boost_df['text'] = bipolar_boost_df['text'].astype(str)
            bipolar_boost_df['label'] = bipolar_boost_df['label'].astype(str)
            bipolar_boost_df = bipolar_boost_df[bipolar_boost_df['text'].str.strip() != ''].copy()
            logger.info(f"   ✅ Bipolar boost loaded: {len(bipolar_boost_df)} samples (TRAIN ONLY)")
        except FileNotFoundError:
            logger.warning(f"   ⚠️ Bipolar boost file not found: {bipolar_boost_path}")
            bipolar_boost_df = pd.DataFrame(columns=['text', 'label'])
    elif use_bipolar_boost and not bipolar_boost_path:
        logger.warning(f"   ⚠️ use_bipolar_boost=True but no path provided")
    
    # Condition'a göre train'e synthetic ekle
    if condition == "A":
        # Sadece clinical + bipolar boost
        train_df = pd.concat([train_clinical, bipolar_boost_df], ignore_index=True)
        logger.info(f"   [A] clinical_only + bipolar_boost: train={len(train_df)}")
        
    elif condition == "B":
        # Clinical + full synthetic + bipolar boost
        synthetic_df = load_synthetic_data(synthetic_path, n_samples=None)
        logger.info(f"   Synthetic loaded (full): {len(synthetic_df)} samples")
        train_df = pd.concat([train_clinical, synthetic_df, bipolar_boost_df], ignore_index=True)
        logger.info(f"   [B] clinical + synth_full + bipolar_boost: train={len(train_df)}")
        
    elif condition == "C":
        # Clinical + half synthetic + bipolar boost
        synthetic_df = load_synthetic_data(synthetic_path, n_samples=500)
        logger.info(f"   Synthetic loaded (half): {len(synthetic_df)} samples")
        train_df = pd.concat([train_clinical, synthetic_df, bipolar_boost_df], ignore_index=True)
        logger.info(f"   [C] clinical + synth_half + bipolar_boost: train={len(train_df)}")
        
    else:
        raise ValueError(f"Unknown condition: {condition}")
    
    # Shuffle train
    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Detaylı loglama
    logger.info(f"\n   📊 Dataset Summary:")
    logger.info(f"      Train: {len(train_df)} samples")
    logger.info(f"      Val:   {len(val_df)} samples")
    logger.info(f"      Test:  {len(test_df)} samples")
    
    logger.info(f"\n   📈 Train class distribution:")
    for label, count in train_df['label'].value_counts().sort_index().items():
        logger.info(f"      {label:12s}: {count:4d}")
    
    logger.info(f"\n   📉 Val class distribution:")
    for label, count in val_df['label'].value_counts().sort_index().items():
        logger.info(f"      {label:12s}: {count:4d}")
    
    logger.info(f"\n   📉 Test class distribution:")
    for label, count in test_df['label'].value_counts().sort_index().items():
        logger.info(f"      {label:12s}: {count:4d}")
    
    return train_df, val_df, test_df


def tokenize_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    max_length: int = 128
):
    """Tokenize datasets."""
    # Encode labels
    label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    
    train_df['labels'] = train_df['label'].map(label2id)
    val_df['labels'] = val_df['label'].map(label2id)
    test_df['labels'] = test_df['label'].map(label2id)
    
    # Convert to HF Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'labels']])
    val_dataset = Dataset.from_pandas(val_df[['text', 'labels']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'labels']])
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            padding='max_length',
            max_length=max_length
        )
    
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    
    return train_dataset, val_dataset, test_dataset


def compute_metrics(eval_pred):
    """Metrics hesaplama."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    weighted_f1 = f1_score(labels, preds, average='weighted')
    
    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
    }


def train_model(
    condition: str,
    train_dataset,
    val_dataset,
    model_name: str,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int
):
    """Model eğit."""
    logger.info(f"\n{'=' * 80}")
    logger.info(f" Training model for condition: {condition}")
    logger.info(f"{'=' * 80}")
    
    # Model
    label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    id2label = {i: label for label, i in label2id.items()}
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_NAMES),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Training args
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy="no",  # Sadece final evaluation yapacağız
        save_strategy="no",  # Checkpoint kaydetmeyelim (disk space)
        logging_strategy="epoch",
        load_best_model_at_end=False,
        save_total_limit=0,
        report_to="none",
        seed=seed,
        data_seed=seed,
        use_cpu=False,  # GPU kullan
        fp16=False,  # Mixed precision kapalı (stabilite için)
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train
    trainer.train()
    
    return trainer


def evaluate_and_save(
    condition: str,
    trainer,
    test_dataset,
    test_df: pd.DataFrame,
    output_dir: Path,
    config: dict
):
    """Test seti değerlendir ve sonuçları kaydet."""
    logger.info(f"\n{'=' * 80}")
    logger.info(f"Evaluating condition: {condition}")
    logger.info(f"{'=' * 80}")
    
    # Predict
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    
    # Metrics
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    weighted_f1 = f1_score(labels, preds, average='weighted')
    
    # Per-class F1 and precision
    from sklearn.metrics import precision_score, recall_score
    
    per_class_f1 = f1_score(labels, preds, average=None)
    per_class_precision = precision_score(labels, preds, average=None)
    per_class_recall = recall_score(labels, preds, average=None)
    
    # Classification report
    report = classification_report(
        labels, preds, target_names=LABEL_NAMES, digits=4
    )
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    
    # Predicted class distribution
    pred_dist = {}
    for i, label in enumerate(LABEL_NAMES):
        pred_dist[label] = int(np.sum(preds == i))
    
    # Save metrics.json
    metrics = {
        'condition': condition,
        'accuracy': float(acc),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'per_class': {
            label: {
                'f1': float(per_class_f1[i]),
                'precision': float(per_class_precision[i]),
                'recall': float(per_class_recall[i]),
            }
            for i, label in enumerate(LABEL_NAMES)
        }
    }
    
    with open(output_dir / "metrics.json", 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    # Save classification_report.txt
    with open(output_dir / "classification_report.txt", 'w', encoding='utf-8') as f:
        f.write(report)
    
    # Save pred_class_distribution.json
    with open(output_dir / "pred_class_distribution.json", 'w', encoding='utf-8') as f:
        json.dump(pred_dist, f, indent=2, ensure_ascii=False)
    
    # Save run_config.json
    with open(output_dir / "run_config.json", 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(LABEL_NAMES)))
    ax.set_yticks(range(len(LABEL_NAMES)))
    ax.set_xticklabels(LABEL_NAMES, rotation=45, ha='right')
    ax.set_yticklabels(LABEL_NAMES)
    
    # Annotate
    for i in range(len(LABEL_NAMES)):
        for j in range(len(LABEL_NAMES)):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix - Condition {condition}')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    
    # Plot F1 by class
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(LABEL_NAMES))
    ax.bar(x, per_class_f1, color='steelblue', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_NAMES, rotation=45, ha='right')
    ax.set_ylabel('F1 Score')
    ax.set_title(f'F1 Score by Class - Condition {condition}')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Annotate bars
    for i, v in enumerate(per_class_f1):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_dir / "f1_by_class.png", dpi=150)
    plt.close()
    
    logger.info(f"\n   Accuracy:    {acc:.4f}")
    logger.info(f"   Macro F1:    {macro_f1:.4f}")
    logger.info(f"   Weighted F1: {weighted_f1:.4f}")
    logger.info(f"\n   Per-class F1:")
    for i, label in enumerate(LABEL_NAMES):
        logger.info(f"      {label:12s}: {per_class_f1[i]:.4f}")
    
    logger.info(f"\n   Results saved to: {output_dir}")
    
    return metrics


def print_summary_table(all_metrics: List[dict]):
    """Özet tablo yazdır."""
    print("\n" + "=" * 120)
    print(" ABLATION STUDY SUMMARY")
    print("=" * 120)
    
    # Header
    header = f"{'Condition':<12} | {'Acc':<8} | {'MacroF1':<8} | {'WeightedF1':<10} |"
    for label in LABEL_NAMES:
        header += f" {label[:4]}_Prec |"
    print(header)
    print("-" * 120)
    
    # Rows
    for metrics in all_metrics:
        cond = metrics['condition']
        acc = metrics['accuracy']
        macro_f1 = metrics['macro_f1']
        weighted_f1 = metrics['weighted_f1']
        
        row = f"{cond:<12} | {acc:<8.4f} | {macro_f1:<8.4f} | {weighted_f1:<10.4f} |"
        for label in LABEL_NAMES:
            prec = metrics['per_class'][label]['precision']
            row += f" {prec:<9.4f} |"
        print(row)
    
    print("=" * 120)
    
    # Best condition
    best = max(all_metrics, key=lambda x: x['macro_f1'])
    print(f"\n🏆 Best Condition: {best['condition']} (Macro F1: {best['macro_f1']:.4f})")
    print()


def main():
    parser = argparse.ArgumentParser(description="Mood Classification Ablation Study")
    parser.add_argument("--clinical_path", default="mood_journal/data/clinical_mood_clinical_v1v2_dedup.csv")
    parser.add_argument("--synthetic_path", default="mood_journal/data/synthetic_mood_dataset.csv")
    parser.add_argument("--bipolar_boost_path", default="mood_journal/data/bipolar_boost_clean.csv",
                        help="Path to bipolar boost dataset")
    parser.add_argument("--use_bipolar_boost", action="store_true", default=False,
                        help="Whether to use bipolar boost (only added to train set)")
    parser.add_argument("--output_dir", default="mood_journal/outputs/mood_ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--model_name", default="dbmdz/distilbert-base-turkish-cased")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Output dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 80)
    logger.info(" MOOD CLASSIFICATION ABLATION STUDY")
    logger.info("=" * 80)
    logger.info(f"Clinical: {args.clinical_path}")
    logger.info(f"Synthetic: {args.synthetic_path}")
    logger.info(f"Bipolar Boost: {'ENABLED' if args.use_bipolar_boost else 'DISABLED'}")
    if args.use_bipolar_boost:
        logger.info(f"  Path: {args.bipolar_boost_path}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Conditions
    conditions = ["A", "B", "C"]
    all_metrics = []
    
    for condition in conditions:
        # Prepare dataset
        train_df, val_df, test_df = prepare_dataset(
            condition=condition,
            clinical_path=args.clinical_path,
            synthetic_path=args.synthetic_path,
            bipolar_boost_path=args.bipolar_boost_path,
            use_bipolar_boost=args.use_bipolar_boost,
            seed=args.seed
        )
        
        # Tokenize
        train_dataset, val_dataset, test_dataset = tokenize_datasets(
            train_df, val_df, test_df, tokenizer, args.max_len
        )
        
        # Output dir for this condition
        condition_output_dir = output_dir / condition
        condition_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Config
        config = {
            'condition': condition,
            'model_name': args.model_name,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'max_length': args.max_len,
            'seed': args.seed,
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
        }
        
        # Train
        trainer = train_model(
            condition=condition,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            model_name=args.model_name,
            output_dir=condition_output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed
        )
        
        # Evaluate
        metrics = evaluate_and_save(
            condition=condition,
            trainer=trainer,
            test_dataset=test_dataset,
            test_df=test_df,
            output_dir=condition_output_dir,
            config=config
        )
        
        all_metrics.append(metrics)
    
    # Summary table
    print_summary_table(all_metrics)
    
    logger.info("ABLATION STUDY COMPLETE!")


if __name__ == "__main__":
    main()
