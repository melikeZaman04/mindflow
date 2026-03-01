#!/usr/bin/env python3
"""Extract misclassified clinical test examples and save a small error-analysis table."""
from pathlib import Path
import json
import csv
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import torch.nn.functional as F

import train_multitask_severity as tms


def short(text, n=200):
    s = text.replace('\n', ' ').strip()
    return s if len(s) <= n else s[: n-1] + '…'


def main():
    config = tms.MultiTaskConfig()
    config.SEVERITY_MODE = "3class"
    config.__post_init__()
    config.OUTPUT_DIR = Path("models/multitask-severity-3class")

    # Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(config.OUTPUT_DIR))
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, local_files_only=True)

    # Load model
    try:
        model = tms.MultiTaskMoodClassifier.from_pretrained(str(config.OUTPUT_DIR))
    except Exception:
        # fallback: load base and attempt to load weights
        model = tms.MultiTaskMoodClassifier.from_pretrained_base(
            config.BASE_MODEL,
            num_mood_labels=len(config.MOOD_LABELS),
            num_severity_labels=len(config.SEVERITY_LABELS),
            lambda_sev=config.LAMBDA_SEV,
        )
        ckpt = config.OUTPUT_DIR / "pytorch_model.bin"
        if ckpt.exists():
            state = torch.load(str(ckpt), map_location='cpu')
            model.load_state_dict(state, strict=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Load data splits
    train_df, val_df, test_df = tms.load_combined_data(config)

    # Filter clinical in test
    clinical_test = test_df[test_df['source'] == 'clinical'].reset_index(drop=True)
    print(f"Clinical test samples: {len(clinical_test)}")

    rows = []
    count = 0
    for i, row in clinical_test.iterrows():
        text = str(row['text'])
        encoding = tokenizer(text, truncation=True, max_length=config.MAX_LENGTH, padding=True, return_tensors='pt')
        encoding = {k: v.to(device) for k, v in encoding.items()}
        with torch.no_grad():
            out = model(**encoding)
        logits = out.mood_logits[0].cpu()
        probs = F.softmax(logits, dim=0).cpu().numpy()
        pred = int(np.argmax(probs))
        true = int(row['mood_label_id'])
        if pred != true:
            conf = float(probs[pred])
            rows.append({
                'text': short(text, n=200),
                'true_label': config.MOOD_LABELS[true],
                'pred_label': config.MOOD_LABELS[pred],
                'confidence': round(conf, 4),
                'comment': f"Confused: {config.MOOD_LABELS[true]} vs {config.MOOD_LABELS[pred]}"
            })
            count += 1
        if count >= 10:
            break

    # Save CSV and JSON
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "clinical_misclassifications.csv"
    json_path = out_dir / "clinical_misclassifications.json"
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['text','true_label','pred_label','confidence','comment'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(rows)} misclassifications to {csv_path}")

    # Short write-up
    summary = []
    summary.append("Error analysis: clinical test set misclassifications (sample)")
    summary.append("")
    summary.append("Limitations:")
    summary.append("- Clinical data is small (≈850 clinical samples total, ≈690 test combined; clinical subset smaller).")
    summary.append("- Part of the training data is synthetic; distribution mismatch risk exists.")
    summary.append("- Gray cases (borderline expressions) are under-represented.")
    summary.append("- High in-metrics do not guarantee robustness to different real-world distributions.")
    summary.append("")
    summary.append("Suggested next steps:")
    summary.append("- Manually review more misclassified clinical examples to build a hard-negative set.")
    summary.append("- Collect more labeled clinical examples focusing on borderline/ambiguous cases.")
    summary.append("- Evaluate model on external clinical datasets if available.")

    summary_path = out_dir / "error_analysis_summary.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary))

    print(f"Saved summary to {summary_path}")


if __name__ == '__main__':
    main()
