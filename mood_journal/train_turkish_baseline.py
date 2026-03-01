#!/usr/bin/env python3
"""Train a Turkish baseline TF-IDF + LogisticRegression model.

Usage:
    python train_turkish_baseline.py --csv mood_nlp_dataset_template.csv

The script will:
 - load the CSV
 - keep only rows where `code_switching == 0`
 - use `clean_text` if present, otherwise `raw_text`
 - train/test split (test_size=0.2, stratify=y when possible)
 - vectorize with TF-IDF and train a LogisticRegression classifier
 - print classification_report and confusion_matrix

This file is intentionally standalone and minimal in dependencies (pandas, scikit-learn).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections import Counter

import csv
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Read CSV. Try a few strategies to be tolerant of malformed rows/encodings.
    # 1) default read_csv (fast, strict)
    # 2) engine='python' with on_bad_lines='skip' (more permissive for unclosed quotes)
    # 3) latin1 encoding fallback
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc_default:
        # Try permissive python engine and skip bad lines (pandas >=1.3 supports on_bad_lines)
        try:
            df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip")
            print(
                "Warning: read_csv failed with default engine — reloaded with engine='python' and skipped malformed lines",
                file=sys.stderr,
            )
        except Exception:
            # Try latin1 encoding with permissive engine
            try:
                df = pd.read_csv(csv_path, encoding="latin1", engine="python", on_bad_lines="skip")
                print(
                    "Warning: read_csv reloaded with latin1 encoding and engine='python' (malformed lines skipped)",
                    file=sys.stderr,
                )
            except Exception as exc_all:
                # If all attempts fail, raise the original error to the caller with context
                raise ValueError(f"Failed to read CSV ({csv_path}): {exc_default}; {exc_all}")

    # Require code_switching column
    if "code_switching" not in df.columns:
        raise ValueError("CSV must contain a 'code_switching' column")

    # Keep only rows where code_switching == 0
    df = df[df["code_switching"] == 0].copy()

    if df.empty:
        raise ValueError("No rows with code_switching == 0 found in the dataset")

    # Choose text column: use clean_text if present, otherwise raw_text
    if "clean_text" in df.columns:
        df["text"] = df["clean_text"].fillna("")
        # if some rows have empty clean_text, fallback to raw_text when available
        if "raw_text" in df.columns:
            empty_mask = df["text"].str.strip() == ""
            df.loc[empty_mask, "text"] = df.loc[empty_mask, "raw_text"].fillna("")
    elif "raw_text" in df.columns:
        df["text"] = df["raw_text"].fillna("")
    else:
        raise ValueError("CSV must contain either 'clean_text' or 'raw_text' column")

    # Label column
    if "label_5class" not in df.columns:
        raise ValueError("CSV must contain a 'label_5class' column")

    # Drop rows with empty text or missing label
    df["text"] = df["text"].astype(str)
    df["label_5class"] = df["label_5class"].astype(str)
    df = df[df["text"].str.strip() != ""].copy()
    df = df[df["label_5class"].str.strip() != ""].copy()

    if df.empty:
        raise ValueError("No usable rows after filtering empty text / labels")

    return df


def train_and_report(df: pd.DataFrame, random_state: int = 42):
    X = df["text"].values
    y = df["label_5class"].values

    # ---- stratify için min örnek kontrolü ----
    counts = Counter(y)
    min_count = min(counts.values())
    if min_count < 2:
        print(
            f"[WARN] Some classes have fewer than 2 samples (min={min_count}). "
            "Stratified split is disabled.",
            file=sys.stderr,
        )
        stratify_param = None
    else:
        stratify_param = y

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=stratify_param,
    )

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # TF-IDF vectorizer (unigrams + bigrams), limit features for performance
    vect = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train_tfidf = vect.fit_transform(X_train)
    X_test_tfidf = vect.transform(X_test)

    # Logistic Regression (multinomial)
    clf = LogisticRegression(
        solver="lbfgs",
        multi_class="multinomial",
        max_iter=1000,
        random_state=random_state,
    )
    clf.fit(X_train_tfidf, y_train)

    y_pred = clf.predict(X_test_tfidf)

    # Classification report
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, digits=4))

    # Confusion matrix (as DataFrame)
    labels = np.unique(np.concatenate([y_test, y_pred]))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print("\nConfusion Matrix:\n")
    print(cm_df)

    # Return trained objects so caller may persist them
    return clf, vect


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train TF-IDF + LogisticRegression baseline for Turkish mood dataset"
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("mood_nlp_dataset_template.csv"),
        help="Path to mood_nlp_dataset_template.csv (default: %(default)s)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument(
        "--model-out",
        type=Path,
        default=None,
        help="Optional path to save trained model+vectorizer as joblib",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args([] if argv is None else argv)

    try:
        df = load_and_prepare(args.csv)
    except Exception as exc:
        print(f"Error loading dataset: {exc}", file=sys.stderr)
        return 2

    try:
        clf, vect = train_and_report(df, random_state=args.seed)
    except Exception as exc:
        print(f"Error during training: {exc}", file=sys.stderr)
        return 3

    # Optionally persist model+vectorizer
    if args.model_out:
        out_path: Path = args.model_out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vect, "classifier": clf}, out_path)
        print(f"Saved model+vectorizer to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
