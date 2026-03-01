"""
Data Ablation Study: Hangi veri seti ne kadar katkı sağlıyor?

Testler:
1. Baseline: Clinical V3 only (792)
2. Test A: Clinical V3 + Synthetic (1792)
3. Test B: Clinical V2 + Synthetic (1850) - mevcut multitask
4. Test C: Clinical V1 + V2 + Synthetic (2642)
5. Test D: Clinical V3 + Synthetic (augmented x2) (2792)
"""

import pandas as pd
import logging
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import torch
import numpy as np
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Config
MODEL_NAME = "dbmdz/distilbert-base-turkish-cased"
LABEL_NAMES = ["anksiyete", "bipolar", "depresyon", "normal", "stres"]
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

def load_dataset(config_name):
    """Veri setini yükle"""
    logger.info(f"\n{'=' * 60}")
    logger.info(f" {config_name} veri seti yükleniyor...")
    logger.info(f"{'=' * 60}")
    
    if config_name == "baseline":
        # Sadece Clinical V3
        df = pd.read_csv("data/clinical_mood_dataset.csv")
        
    elif config_name == "test_a":
        # Clinical V3 + Synthetic
        clinical = pd.read_csv("data/clinical_mood_dataset.csv")
        synthetic = pd.read_csv("data/synthetic_mood_dataset.csv")
        synthetic = synthetic.rename(columns={"label_5class": "label"})
        df = pd.concat([clinical, synthetic], ignore_index=True)
        
    elif config_name == "test_b":
        # Clinical V2 + Synthetic (mevcut multitask config)
        clinical = pd.read_csv("data/clinical_mood_dataset_v2.csv")
        synthetic = pd.read_csv("data/synthetic_mood_dataset.csv")
        synthetic = synthetic.rename(columns={"label_5class": "label"})
        df = pd.concat([clinical, synthetic], ignore_index=True)
        
    elif config_name == "test_c":
        # Clinical V1 + V2 + Synthetic
        clinical_v1 = pd.read_csv("data/clinical_mood_dataset_backup.csv")
        clinical_v2 = pd.read_csv("data/clinical_mood_dataset_v2.csv")
        synthetic = pd.read_csv("data/synthetic_mood_dataset.csv")
        synthetic = synthetic.rename(columns={"label_5class": "label"})
        
        # V1 ve V2'yi deduplicate et
        combined_clinical = pd.concat([clinical_v1, clinical_v2], ignore_index=True)
        combined_clinical = combined_clinical.drop_duplicates(subset=['text'], keep='first')
        
        df = pd.concat([combined_clinical, synthetic], ignore_index=True)
        
    elif config_name == "test_d":
        # Clinical V3 + Synthetic (augmented 2x with noise)
        clinical = pd.read_csv("data/clinical_mood_dataset.csv")
        synthetic = pd.read_csv("data/synthetic_mood_dataset.csv")
        synthetic = synthetic.rename(columns={"label_5class": "label"})
        
        # Synthetic'i 2 kez ekle (basit augmentation)
        df = pd.concat([clinical, synthetic, synthetic], ignore_index=True)
        
    else:
        raise ValueError(f"Unknown config: {config_name}")
    
    logger.info(f"   Toplam: {len(df)} örnek")
    logger.info(f"   Dağılım:\n{df['label'].value_counts().to_string()}")
    
    # Label encode
    label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    df['label_id'] = df['label'].map(label2id)
    
    return df

def compute_metrics(pred):
    """Metrik hesaplama"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    weighted_f1 = f1_score(labels, preds, average='weighted')
    
    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
    }

def train_and_evaluate(config_name):
    """Bir konfigürasyon için model eğit ve değerlendir"""
    logger.info(f"\n\n{'=' * 60}")
    logger.info(f" {config_name.upper()} BAŞLIYOR")
    logger.info(f"{'=' * 60}")
    
    # Load data
    df = load_dataset(config_name)
    
    # Split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_id'])
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label_id'])
    
    logger.info(f"\n   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=MAX_LENGTH)
    
    # Prepare datasets
    from datasets import Dataset
    train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']])
    val_dataset = Dataset.from_pandas(val_df[['text', 'label_id']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label_id']])
    
    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)
    test_dataset = test_dataset.map(tokenize, batched=True)
    
    train_dataset = train_dataset.rename_column("label_id", "labels")
    val_dataset = val_dataset.rename_column("label_id", "labels")
    test_dataset = test_dataset.rename_column("label_id", "labels")
    
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label={i: label for i, label in enumerate(LABEL_NAMES)},
        label2id={label: i for i, label in enumerate(LABEL_NAMES)},
    )
    
    # Training args
    output_dir = f"models/ablation_{config_name}"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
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
    logger.info("\n Eğitim başlıyor...")
    trainer.train()
    
    # Evaluate on test set
    logger.info("\n Test seti değerlendirmesi...")
    test_results = trainer.evaluate(test_dataset)
    
    # Classification report
    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(-1)
    labels = predictions.label_ids
    
    report = classification_report(
        labels,
        preds,
        target_names=LABEL_NAMES,
        digits=2
    )
    
    logger.info(f"\n{'=' * 60}")
    logger.info(f" {config_name.upper()} - TEST SONUÇLARI")
    logger.info(f"{'=' * 60}")
    logger.info(f"\n{report}")
    logger.info(f"\n   Test Accuracy:    {test_results['eval_accuracy']:.4f}")
    logger.info(f"   Test Macro F1:    {test_results['eval_macro_f1']:.4f}")
    logger.info(f"   Test Weighted F1: {test_results['eval_weighted_f1']:.4f}")
    
    return {
        'config': config_name,
        'dataset_size': len(df),
        'test_accuracy': test_results['eval_accuracy'],
        'test_macro_f1': test_results['eval_macro_f1'],
        'test_weighted_f1': test_results['eval_weighted_f1'],
        'report': report
    }

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f" Device: {device}")
    
    configs = ["baseline", "test_a", "test_b", "test_c", "test_d"]
    results = []
    
    for config in configs:
        try:
            result = train_and_evaluate(config)
            results.append(result)
        except Exception as e:
            logger.error(f" {config} başarısız: {e}")
            continue
    
    # Final comparison
    logger.info(f"\n\n{'=' * 60}")
    logger.info(" ABLATION STUDY SONUÇLARI - KARŞILAŞTIRMA")
    logger.info(f"{'=' * 60}\n")
    
    comparison_df = pd.DataFrame(results)
    logger.info(comparison_df[['config', 'dataset_size', 'test_accuracy', 'test_macro_f1', 'test_weighted_f1']].to_string(index=False))
    
    # Save
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    comparison_df.to_csv(f"results/ablation_study_{timestamp}.csv", index=False)
    logger.info(f"\n Sonuçlar kaydedildi: results/ablation_study_{timestamp}.csv")
