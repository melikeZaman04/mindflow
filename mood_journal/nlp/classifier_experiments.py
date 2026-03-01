"""Classifier experiments using BERTurk embeddings and scikit-learn.

This module builds a tiny toy dataset from `SAMPLE_SENTENCES`, computes BERTurk
embeddings (mean-pooled), trains a simple multi-class classifier using
scikit-learn, and exposes a `predict(text: str)` helper that returns a
JSON-compatible prediction dict.

Training and demo code are behind `if __name__ == "__main__"` so importing
the module will not trigger training.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import joblib
import json
import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .labels import RiskClass, RISK_CLASS_INFO
from .sample_data import SAMPLE_SENTENCES
from .nlp_experiments import MODEL_NAME, embed_sentences, get_device


# Globals that will be loaded lazily
_TOKENIZER: Optional[AutoTokenizer] = None
_MODEL: Optional[AutoModel] = None
_DEVICE: Optional[torch.device] = None
_CLASSIFIER: Optional[LogisticRegression] = None


def _ensure_model_loaded() -> Tuple[AutoTokenizer, AutoModel]:
    """Load tokenizer/model (cached) and return them.

    The model is moved to the appropriate device.
    """
    global _TOKENIZER, _MODEL, _DEVICE
    if _TOKENIZER is None or _MODEL is None:
        _DEVICE = get_device()
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
        _MODEL = AutoModel.from_pretrained(MODEL_NAME)
        _MODEL.to(_DEVICE)
        _MODEL.eval()
    return _TOKENIZER, _MODEL


def build_toy_dataset() -> Tuple[np.ndarray, np.ndarray]:
    """Create X (embeddings) and y (label ids) from SAMPLE_SENTENCES.

    Returns:
        X: numpy array shape (n_samples, hidden_size)
        y: numpy array shape (n_samples,)
    """
    tokenizer, model = _ensure_model_loaded()

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    # For each class, embed the example sentences and collect labels
    for risk_class, texts in SAMPLE_SENTENCES.items():
        emb = embed_sentences(tokenizer, model, texts)  # torch.Tensor on CPU
        X_list.append(emb.numpy())
        y_list.extend([int(risk_class)] * emb.shape[0])

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)
    return X, y


def train_classifier(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Train a simple logistic regression classifier and store it globally.

    Prints accuracy and macro-F1 on a validation split.
    """
    global _CLASSIFIER
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average="macro")

    print("Training finished.")
    print(f"Validation accuracy: {acc:.4f}")
    print(f"Validation macro-F1: {f1:.4f}")

    _CLASSIFIER = clf
    return clf


def predict(text: str) -> Dict:
    """Predict the risk class for a single text string.

    Returns a dict with keys:
      - predicted_class_id: int
      - predicted_class_label: str (enum name)
      - predicted_class_name_tr: str
      - probabilities: Dict[str, float] mapping class label -> probability

    Raises RuntimeError if the classifier has not been trained yet.
    """
    if _CLASSIFIER is None:
        raise RuntimeError("Classifier is not trained. Call `train_classifier` first.")

    tokenizer, model = _ensure_model_loaded()
    emb = embed_sentences(tokenizer, model, [text]).numpy()  # shape (1, hidden)

    probs = _CLASSIFIER.predict_proba(emb)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = RiskClass(pred_idx).name
    pred_name_tr = RISK_CLASS_INFO[RiskClass(pred_idx)].name_tr

    # Map probabilities to class labels
    prob_map: Dict[str, float] = {}
    # classifier.classes_ gives the class order used by the classifier
    for idx, cls in enumerate(_CLASSIFIER.classes_):
        label = RiskClass(int(cls)).name
        prob_map[label] = float(probs[idx])

    return {
        "predicted_class_id": pred_idx,
        "predicted_class_label": pred_label,
        "predicted_class_name_tr": pred_name_tr,
        "probabilities": prob_map,
    }


def save_model(path: str | None = None) -> None:
    """Save the trained classifier and a small config to `path`.

    If `path` is `None`, the function saves into the repo-root
    `models/toy_classifier` directory by default. The classifier is saved using
    `joblib`. A `config.json` file containing the `MODEL_NAME` and the
    classifier's class order is written alongside it so predictions can be
    interpreted after loading.
    """
    if _CLASSIFIER is None:
        raise RuntimeError("No trained classifier available to save.")

    if path is None:
        # default to repo-root/models/toy_classifier
        default_root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "models", "toy_classifier")
        )
        path = default_root

    os.makedirs(path, exist_ok=True)
    clf_path = os.path.join(path, "classifier.joblib")
    joblib.dump(_CLASSIFIER, clf_path)

    # Save a minimal config to ensure predict() can interpret outputs later
    config = {
        "model_name": MODEL_NAME,
        "classes": _CLASSIFIER.classes_.tolist(),
        "label_map": {
            str(int(k)): RISK_CLASS_INFO[RiskClass(int(k))].name_tr
            for k in _CLASSIFIER.classes_
        },
    }
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2)


def load_model(path: str | None = None):
    """Load a classifier previously saved with `save_model`.

    If `path` is `None`, the function attempts to load from the repo-root
    `models/toy_classifier` directory by default. The loaded classifier is set
    to the module-global `_CLASSIFIER` so that `predict()` works immediately.
    The function returns the loaded classifier.
    """
    global _CLASSIFIER
    if path is None:
        path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "models", "toy_classifier")
        )

    clf_path = os.path.join(path, "classifier.joblib")
    if not os.path.exists(clf_path):
        raise FileNotFoundError(f"Classifier file not found: {clf_path}")

    clf = joblib.load(clf_path)
    _CLASSIFIER = clf

    # Optionally read config (not strictly required here, but available)
    cfg_path = os.path.join(path, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                _cfg = json.load(fh)
        except Exception:
            _cfg = None

    return clf


if __name__ == "__main__":
    # Demo training run — will not execute on import.
    print("Preparing model and dataset (this will download the model if needed)...")
    X, y = build_toy_dataset()
    print(f"Built toy dataset with {X.shape[0]} samples and embedding dim {X.shape[1]}")
    clf = train_classifier(X, y)

    # Simple demo predictions for one example per class
    print("\nDemo predictions: ")
    for risk_class, texts in SAMPLE_SENTENCES.items():
        sample = texts[0]
        pred = predict(sample)
        print(f"Input (class {risk_class.name}): {sample}")
        print(f"  -> Predicted: {pred['predicted_class_label']} ({pred['predicted_class_id']})")

    # Example: save and load the trained classifier (not executed on import)
    print("\nSaving trained classifier to default models/toy_classifier under repo root.")
    save_model()  # uses default path under repo-root/models/toy_classifier
    print("Saved. Loading back to verify from the default path...")
    loaded = load_model()
    print("Loaded classifier classes:", loaded.classes_)
    # Run one prediction with the loaded classifier
    example = next(iter(next(iter(SAMPLE_SENTENCES.values()))), "")
    if example:
        print("Example prediction after load:")
        print(predict(example))
