"""
Clinical Mood Dataset V1 & V2 Deduplicate ve Birleştir

Bu script clinical_mood_dataset_backup.csv (V1) ve clinical_mood_dataset_v2.csv (V2)
dosyalarını normalize edip dedup ederek birleştirir.

Dedup stratejisi:
- Text normalizasyonu: lowercase, strip, multiple spaces → single space
- Dedup key: normalized_text + label (farklı label ise ikisini de koru)
- Output: clinical_mood_clinical_v1v2_dedup.csv
"""

import pandas as pd
import re
from pathlib import Path

def normalize_text(text):
    """Text normalizasyonu: lower, strip, multiple spaces to single."""
    if pd.isna(text):
        return ""
    
    # String'e çevir
    text = str(text)
    
    # Lowercase
    text = text.lower()
    
    # Strip
    text = text.strip()
    
    # Multiple spaces to single space
    text = re.sub(r'\s+', ' ', text)
    
    return text

def main():
    print("=" * 80)
    print("📦 CLINICAL MOOD DATASET V1 & V2 DEDUPLICATION")
    print("=" * 80)
    
    # Paths
    data_dir = Path("data")
    v1_path = data_dir / "clinical_mood_dataset_backup.csv"
    v2_path = data_dir / "clinical_mood_dataset_v2.csv"
    output_path = data_dir / "clinical_mood_clinical_v1v2_dedup.csv"
    
    # Load V1
    print(f"\n📁 Loading V1: {v1_path}")
    v1_df = pd.read_csv(v1_path)
    print(f"   ✅ V1 loaded: {len(v1_df)} rows")
    
    # Load V2
    print(f"\n📁 Loading V2: {v2_path}")
    v2_df = pd.read_csv(v2_path)
    print(f"   ✅ V2 loaded: {len(v2_df)} rows")
    
    # Combine
    print(f"\n🔄 Combining V1 + V2...")
    combined_df = pd.concat([v1_df, v2_df], ignore_index=True)
    print(f"   Total before dedup: {len(combined_df)} rows")
    
    # Normalize text
    print(f"\n🔍 Normalizing text...")
    combined_df['normalized_text'] = combined_df['text'].apply(normalize_text)
    
    # Create dedup key: normalized_text + label
    combined_df['dedup_key'] = combined_df['normalized_text'] + '|||' + combined_df['label']
    
    # Count duplicates
    duplicate_count = combined_df.duplicated(subset=['dedup_key']).sum()
    print(f"   ❌ Found {duplicate_count} duplicates")
    
    # Remove duplicates
    print(f"\n🗑️  Removing duplicates (keeping first occurrence)...")
    dedup_df = combined_df.drop_duplicates(subset=['dedup_key'], keep='first').copy()
    
    # Drop helper columns
    dedup_df = dedup_df.drop(columns=['normalized_text', 'dedup_key'])
    
    print(f"   ✅ After dedup: {len(dedup_df)} unique rows")
    
    # Save
    print(f"\n💾 Saving to: {output_path}")
    dedup_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"   ✅ Saved successfully!")
    
    # Report
    print(f"\n{'=' * 80}")
    print("📊 DEDUPLICATION REPORT")
    print("=" * 80)
    print(f"\n📈 Row Counts:")
    print(f"   V1 (backup):        {len(v1_df):4d} rows")
    print(f"   V2:                 {len(v2_df):4d} rows")
    print(f"   Combined (before):  {len(combined_df):4d} rows")
    print(f"   Duplicates found:   {duplicate_count:4d} rows")
    print(f"   Final (after):      {len(dedup_df):4d} unique rows")
    print(f"   Dedup rate:         {duplicate_count / len(combined_df) * 100:.1f}%")
    
    # Class distribution
    print(f"\n📊 Class Distribution (Final Dataset):")
    class_dist = dedup_df['label'].value_counts().sort_index()
    print(f"   {'Class':<15} {'Count':>6}  {'Percentage':>10}")
    print(f"   {'-' * 35}")
    for label, count in class_dist.items():
        percentage = count / len(dedup_df) * 100
        print(f"   {label:<15} {count:6d}  {percentage:9.1f}%")
    
    # Imbalance ratio
    max_count = class_dist.max()
    min_count = class_dist.min()
    imbalance_ratio = max_count / min_count
    print(f"\n   ⚖️  Imbalance ratio: {imbalance_ratio:.2f}x (max/min)")
    
    # Sample texts
    print(f"\n📝 Sample Texts from Final Dataset:")
    for label in dedup_df['label'].unique()[:5]:
        sample = dedup_df[dedup_df['label'] == label]['text'].iloc[0]
        sample_short = sample[:60] + '...' if len(sample) > 60 else sample
        print(f"   [{label:10s}] {sample_short}")
    
    print(f"\n{'=' * 80}")
    print("✅ DEDUPLICATION COMPLETE!")
    print("=" * 80)
    print(f"\n💡 Next steps:")
    print(f"   1. Verify output: {output_path}")
    print(f"   2. Use this dataset for training:")
    print(f"      - Update train script to use: data/clinical_mood_clinical_v1v2_dedup.csv")
    print(f"      - {len(dedup_df)} unique, high-quality clinical samples")
    print()

if __name__ == "__main__":
    main()
