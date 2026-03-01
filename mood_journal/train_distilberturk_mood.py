#!/usr/bin/env python3
"""
Fine-tune DistilBERTurk (dbmdz/distilbert-base-turkish-cased)
for 5-class mood classification on mood_nlp_dataset_template.csv.

Usage (from mood_journal folder):

    python train_distilberturk_mood.py --csv mood_nlp_dataset_template.csv

CSV gereksinimleri:
    - code_switching
    - clean_text veya raw_text
    - label_5class (depresyon, anksiyete, stres, bipolar, normal)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


# --------------------
# Data loading
# --------------------
def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    """CSV'yi yükle, filtrele ve text/label kolonlarını hazırla."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Robust read: önce default, hata olursa python engine + on_bad_lines="skip"
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")
        logger.warning("read_csv: used engine='python' and skipped malformed lines")

    if "code_switching" not in df.columns:
        raise ValueError("CSV must contain 'code_switching' column")

    df = df[df["code_switching"] == 0].copy()
    if df.empty:
        raise ValueError("No rows with code_switching == 0")

    # Text kolonu
    if "clean_text" in df.columns:
        df["text"] = df["clean_text"].fillna("")
        if "raw_text" in df.columns:
            mask = df["text"].str.strip() == ""
            df.loc[mask, "text"] = df.loc[mask, "raw_text"].fillna("")
    elif "raw_text" in df.columns:
        df["text"] = df["raw_text"].fillna("")
    else:
        raise ValueError("CSV must contain 'clean_text' or 'raw_text'")

    if "label_5class" not in df.columns:
        raise ValueError("CSV must contain 'label_5class' column")

    df["text"] = df["text"].astype(str)
    df["label_5class"] = df["label_5class"].astype(str)

    df = df[df["text"].str.strip() != ""].copy()
    df = df[df["label_5class"].str.strip() != ""].copy()

    if df.empty:
        raise ValueError("No usable rows after filtering")

    return df[["text", "label_5class"]].reset_index(drop=True)


def make_label_mapping(labels: pd.Series) -> Dict[str, int]:
    """Label -> id map üret."""
    unique = sorted(labels.unique())
    return {label: i for i, label in enumerate(unique)}


# --------------------
# Metrics
# --------------------
def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
    }


# --------------------
# Argümanlar
# --------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune DistilBERTurk for 5-class mood classification"
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("mood_nlp_dataset_template.csv"),
        help="Path to CSV file",
    )
    p.add_argument(
        "--model-name",
        type=str,
        default="dbmdz/distilbert-base-turkish-cased",
        help="Hugging Face model name",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/distilberturk-mood"),
        help="Directory to save final model",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Train/eval batch size per device (default: 8)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return p.parse_args()


# --------------------
# Main
# --------------------
def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    logger.info("Loading dataset from: %s", args.csv)
    df = load_and_prepare(args.csv)
    logger.info("Total usable rows: %d", len(df))

    # Label mapping
    label2id = make_label_mapping(df["label_5class"])
    id2label = {v: k for k, v in label2id.items()}
    df["label"] = df["label_5class"].map(label2id)

    logger.info("Label mapping:")
    for k, v in label2id.items():
        logger.info("  %s -> %d", k, v)

    # Stratified train/val split (80/20)
    X = df["text"].values
    y = df["label"].values

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=args.seed,
        stratify=y,
    )

    logger.info("Train size: %d, Val size: %d", len(X_train), len(X_val))

    train_df = pd.DataFrame({"text": X_train, "label": y_train})
    val_df = pd.DataFrame({"text": X_val, "label": y_val})

    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)

    # Tokenizer & model
    logger.info("Loading model and tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=128,
        )

    train_ds_tok = train_ds.map(tokenize_fn, batched=True)
    val_ds_tok = val_ds.map(tokenize_fn, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 🔹 Checkpoint kaydetme yok – permission hatasını kökten çözüyoruz
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",   # her epoch'ta eval
        save_strategy="no",            # ✅ checkpoint yok
        logging_strategy="steps",
        logging_steps=10,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds_tok,
        eval_dataset=val_ds_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("🚀 Starting training...")
    trainer.train()
    logger.info("✅ Training finished.")

    logger.info("📊 Final evaluation on validation set:")
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        logger.info("  %s: %s", k, v)

    logger.info("💾 Saving final model to: %s", args.output_dir)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
