"""Small experiments module to embed sample Turkish diary sentences.

This script demonstrates loading a Turkish BERT tokenizer/model and creating
simple sentence embeddings for the toy `SAMPLE_SENTENCES`. It is intended as a
starting point for prototyping — not a production classifier.
"""
from __future__ import annotations

from typing import List

import torch
from transformers import AutoModel, AutoTokenizer

from .labels import RiskClass, RISK_CLASS_INFO
from .sample_data import SAMPLE_SENTENCES


MODEL_NAME = "dbmdz/bert-base-turkish-cased"


def get_device() -> torch.device:
    """Return a torch device (GPU if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def embed_sentences(tokenizer: AutoTokenizer, model: AutoModel, texts: List[str]) -> torch.Tensor:
    """Compute simple fixed-size embeddings for `texts`.

    The function tokenizes input sentences, passes them through the model,
    and returns mean-pooled token embeddings from the model's last hidden state.

    Returns:
        Tensor of shape (len(texts), hidden_size)
    """
    device = next(model.parameters()).device
    # Tokenize in a batch; truncate/pad as needed
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=128,
    )
    # Move tensors to model device
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        out = model(**encoded)
        # `last_hidden_state` shape: (batch_size, seq_len, hidden_size)
        last_hidden = out.last_hidden_state
        # mean pooling across tokens (simple baseline)
        mask = encoded.get("attention_mask")
        if mask is not None:
            mask = mask.unsqueeze(-1)
            summed = (last_hidden * mask).sum(dim=1)
            lengths = mask.sum(dim=1).clamp(min=1)
            embeddings = summed / lengths
        else:
            embeddings = last_hidden.mean(dim=1)

    return embeddings.cpu()


def run_demo() -> None:
    """Load model/tokenizer and compute embeddings for the toy dataset.

    Prints a short summary per class and the embedding tensor shape.
    """
    device = get_device()
    print(f"Using device: {device}")

    print(f"Loading tokenizer/model: {MODEL_NAME} (this may take a while) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    # For each risk class, embed the example sentences and print a summary.
    for risk_class, texts in SAMPLE_SENTENCES.items():
        info = RISK_CLASS_INFO[risk_class]
        embeddings = embed_sentences(tokenizer, model, texts)
        print("------------------------------------------------------------")
        print(f"Class {info.label} ({info.name_tr}) — {len(texts)} samples")
        print(f"Description (tr): {info.description_tr}")
        print(f"Embeddings shape: {embeddings.shape}")


if __name__ == "__main__":
    # Simple runnable demo: compute embeddings for the toy samples.
    run_demo()
