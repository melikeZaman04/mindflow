#!/usr/bin/env python3
"""Train DistilBERTurk on a Kaggle Turkish sentiment CSV.

Usage:
    python train_distilberturk_kaggle_sentiment.py --csv data/kaggle_turkish_sentiment/train.csv

The script trains a 3-class classifier with labels: negative, Notr, positive.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
)


LOG = logging.getLogger(__name__)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("Train DistilBERTurk on Kaggle Turkish sentiment CSV")
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("data/kaggle_turkish_sentiment/train.csv"),
        help="Path to labeled Kaggle CSV (default: data/kaggle_turkish_sentiment/train.csv)",
    )
    p.add_argument("--text-col", type=str, default="text", help="Column name containing text")
    p.add_argument("--label-col", type=str, default="label", help="Column name containing label")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/distilberturk-kaggle-sentiment"),
        help="Directory to save trained model",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    # If argv is None, argparse will read from sys.argv automatically.
    return p.parse_args(argv)


def read_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin1")
    except Exception:
        # try with python engine and skip bad lines
        df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")
        LOG.warning("read_csv: used engine='python' and skipped malformed lines")
    return df


def load_dataset(csv_path: Path, text_col: str, label_col: str, seed: int) -> DatasetDict:
    """Load CSV, filter labels, create mappings, and return a DatasetDict with train/validation splits."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin1")
    except Exception:
        df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")
        LOG.warning("read_csv: used engine='python' and skipped malformed lines")

    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found in CSV")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in CSV")

    # Keep only necessary columns and normalize label
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)

    allowed_labels = {"negative", "notr", "positive"}
    before = len(df)
    df = df[df["label"].isin(allowed_labels)].copy()
    after = len(df)
    LOG.info("Rows after filtering to allowed labels %s: %d (dropped %d)", allowed_labels, after, before - after)

    if df.empty:
        raise ValueError("No rows left after filtering to allowed labels")

    label2id = {"negative": 0, "notr": 1, "positive": 2}
    id2label = {v: k for k, v in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    LOG.info("Label distribution:\n%s", df["label"].value_counts())

    # Stratified train/validation split
    try:
        train_df, val_df = train_test_split(df, test_size=0.10, random_state=seed, stratify=df["label_id"])
    except Exception as exc:
        raise RuntimeError(f"Train/validation split failed: {exc}")

    ds_train = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    ds_val = Dataset.from_pandas(val_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    return DatasetDict({"train": ds_train, "validation": ds_val})


def filter_and_map(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found in CSV")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in CSV")

    LOG.info(f"Initial rows: {len(df)}")

    df = df[[text_col, label_col]].copy()
    df = df.rename(columns={text_col: "text", label_col: "label"})

    # Keep only labels in the allowed set
    allowed = {"negative", "Notr", "positive"}
    before = len(df)
    df = df[df["label"].isin(allowed)].copy()
    after = len(df)
    LOG.info(f"Rows after filtering to allowed labels {allowed}: {after} (dropped {before - after})")

    if df.empty:
        raise ValueError("No rows left after filtering for allowed labels {negative, Notr, positive}")

    # Map to ids
    label2id = {"negative": 0, "Notr": 1, "positive": 2}
    id2label = {v: k for k, v in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    LOG.info("Label distribution:\n%s", df["label"].value_counts().to_string())
    return df, label2id, id2label


def tokenize_function(batch, tokenizer, max_length: int = 128):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)


def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "macro_f1": macro_f1}


def main(argv: List[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    # Use the csv path provided via CLI
    csv_path = Path(args.csv)
    if not csv_path.exists():
        LOG.error("CSV not found: %s", csv_path)
        return 2

    try:
        datasets = load_dataset(csv_path=csv_path, text_col=args.text_col, label_col=args.label_col, seed=args.seed)
    except Exception as exc:
        LOG.error("Failed to read CSV: %s", exc)
        return 2

    # Tokenizer
    model_name = "dbmdz/distilbert-base-turkish-cased"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception as exc:
        LOG.error("Failed to load tokenizer '%s': %s", model_name, exc)
        return 5

    # Tokenize
    tokenized = datasets.map(lambda batch: tokenize_function(batch, tokenizer), batched=True)

    # Model
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=3,
            id2label={0: "negative", 1: "notr", 2: "positive"},
            label2id={"negative": 0, "notr": 1, "positive": 2},
        )
    except Exception as exc:
        LOG.error("Failed to load model '%s': %s", model_name, exc)
        return 6

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    LOG.info("Starting training")
    try:
        trainer.train()
    except Exception as exc:
        LOG.error("Training failed: %s", exc)
        return 7

    LOG.info("Training complete. Evaluating on validation set...")
    try:
        metrics = trainer.evaluate()
        LOG.info("Evaluation results: %s", metrics)
    except Exception as exc:
        LOG.error("Evaluation failed: %s", exc)
        return 8

    # Save model and tokenizer
    try:
        trainer.save_model(str(args.output_dir))
        tokenizer.save_pretrained(str(args.output_dir))
        LOG.info("Saved model and tokenizer to: %s", args.output_dir)
    except Exception as exc:
        LOG.error("Failed to save model/tokenizer: %s", exc)
        return 9

    # Print final metrics
    print("Final evaluation metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
