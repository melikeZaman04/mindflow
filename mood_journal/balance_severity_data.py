#!/usr/bin/env python3
"""
🎯 SEVERITY VERİ SETİ DENGELEME SCRIPTİ

Amaç: Dengesiz severity verisinden balanced training seti oluşturmak.

Mevcut dağılım:
- minimal (0): 2587 örnek (72.8%)  ← Çok fazla
- hafif   (1): 290 örnek  (8.2%)   ← Az
- orta    (2): 394 örnek  (11.1%)  ← Az
- agir    (3): 282 örnek  (7.9%)   ← Az

Hedef dağılım (4-sınıf):
- minimal: ~1400 (downsampling)
- hafif:   ~500  (upsampling)
- orta:    ~500  (upsampling)
- agir:    ~500  (upsampling)

Opsiyonel 3-sınıf versiyon:
- minimal (0): ~1400
- hafif   (1): ~500
- orta_agir (2): ~700 (orta + ağır birleşik)

Kullanım:
    python balance_severity_data.py
    python balance_severity_data.py --three_class
"""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.utils import resample

# =============================================================================
# KONFİGÜRASYON
# =============================================================================

INPUT_FILE = Path("data/depression_severity_turkish.csv")
OUTPUT_4CLASS = Path("data/depression_severity_balanced.csv")
OUTPUT_3CLASS = Path("data/depression_severity_balanced_3class.csv")

# Hedef örnek sayıları (4-sınıf)
TARGET_COUNTS_4CLASS = {
    0: 1400,  # minimal - downsample
    1: 500,   # hafif - upsample
    2: 500,   # orta - upsample
    3: 500,   # agir - upsample
}

# Hedef örnek sayıları (3-sınıf)
TARGET_COUNTS_3CLASS = {
    0: 1400,  # minimal
    1: 500,   # hafif
    2: 700,   # orta + agir birleşik
}

RANDOM_STATE = 42


# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================

def load_data(filepath: Path) -> pd.DataFrame:
    """Veri setini yükle ve temel kontrolleri yap."""
    print(f"📂 Veri yükleniyor: {filepath}")
    
    if not filepath.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Gerekli kolonlar
    required_cols = ['text', 'label', 'severity']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")
    
    # Temizlik
    df['text'] = df['text'].astype(str).str.strip()
    df['severity'] = df['severity'].astype(int)
    
    print(f"   Toplam örnek: {len(df)}")
    return df


def show_distribution(df: pd.DataFrame, title: str = "Dağılım"):
    """Veri dağılımını göster."""
    print(f"\n📊 {title}:")
    print("-" * 40)
    
    # Label dağılımı
    print("\nLabel (kategorik):")
    for label, count in df['label'].value_counts().items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"   {label:8s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    # Severity dağılımı
    print("\nSeverity (numerik):")
    for sev in sorted(df['severity'].unique()):
        count = (df['severity'] == sev).sum()
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"   {sev}: {count:5d} ({pct:5.1f}%) {bar}")
    
    print(f"\n   TOPLAM: {len(df)}")


def resample_class(df: pd.DataFrame, severity: int, target_count: int) -> pd.DataFrame:
    """
    Belirli bir severity sınıfını hedef sayıya resample et.
    
    - Mevcut sayı > hedef: Downsampling (random seçim)
    - Mevcut sayı < hedef: Upsampling (tekrarlı seçim)
    - Mevcut sayı == hedef: Değişiklik yok
    """
    class_df = df[df['severity'] == severity].copy()
    current_count = len(class_df)
    
    if current_count == target_count:
        return class_df
    
    # Resample (hem up hem down için çalışır)
    replace = current_count < target_count  # Upsample için replace=True
    
    resampled = resample(
        class_df,
        n_samples=target_count,
        replace=replace,
        random_state=RANDOM_STATE
    )
    
    action = "↑ upsample" if replace else "↓ downsample"
    print(f"   Severity {severity}: {current_count:5d} → {target_count:5d} ({action})")
    
    return resampled


# =============================================================================
# ANA FONKSİYONLAR
# =============================================================================

def create_balanced_4class(df: pd.DataFrame) -> pd.DataFrame:
    """
    4-sınıf dengeli veri seti oluştur.
    
    Strateji:
    - minimal (0): 2587 → 1400 (downsample)
    - hafif   (1): 290  → 500  (upsample)
    - orta    (2): 394  → 500  (upsample)
    - agir    (3): 282  → 500  (upsample)
    """
    print("\n" + "=" * 60)
    print("🔄 4-SINIF DENGELİ VERİ SETİ OLUŞTURULUYOR")
    print("=" * 60)
    
    balanced_dfs = []
    
    for severity, target in TARGET_COUNTS_4CLASS.items():
        resampled = resample_class(df, severity, target)
        balanced_dfs.append(resampled)
    
    # Birleştir ve karıştır
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    
    return balanced_df


def create_balanced_3class(df: pd.DataFrame) -> pd.DataFrame:
    """
    3-sınıf dengeli veri seti oluştur.
    
    Strateji:
    - minimal  (0): 2587 → 1400 (downsample)
    - hafif    (1): 290  → 500  (upsample)
    - orta+agir(2): 394+282=676 → 700 (hafif upsample)
    
    Bu yaklaşımın avantajları:
    - Orta ve ağır vakalar arasında belirsizlik varsa birleştirmek mantıklı
    - "Riskli" (orta+ağır) vs "minimal" vs "hafif" şeklinde 3 seviye
    - Daha dengeli sınıf dağılımı
    """
    print("\n" + "=" * 60)
    print("🔄 3-SINIF DENGELİ VERİ SETİ OLUŞTURULUYOR")
    print("=" * 60)
    
    # Önce orta ve ağır'ı birleştir
    df_3class = df.copy()
    df_3class['severity_3class'] = df_3class['severity'].map({
        0: 0,  # minimal → minimal
        1: 1,  # hafif → hafif
        2: 2,  # orta → orta_agir
        3: 2,  # agir → orta_agir
    })
    
    # Label'ı da güncelle
    df_3class['label_3class'] = df_3class['severity_3class'].map({
        0: 'minimal',
        1: 'hafif',
        2: 'orta_agir',
    })
    
    print("\n   Birleştirme sonrası dağılım:")
    for sev in [0, 1, 2]:
        count = (df_3class['severity_3class'] == sev).sum()
        print(f"   Severity {sev}: {count}")
    
    balanced_dfs = []
    
    for severity, target in TARGET_COUNTS_3CLASS.items():
        class_df = df_3class[df_3class['severity_3class'] == severity].copy()
        current_count = len(class_df)
        
        replace = current_count < target
        
        resampled = resample(
            class_df,
            n_samples=target,
            replace=replace,
            random_state=RANDOM_STATE
        )
        
        action = "↑ upsample" if replace else "↓ downsample"
        print(f"   Severity {severity}: {current_count:5d} → {target:5d} ({action})")
        
        balanced_dfs.append(resampled)
    
    # Birleştir ve karıştır
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    
    # Kolon düzenleme
    balanced_df['label'] = balanced_df['label_3class']
    balanced_df['severity'] = balanced_df['severity_3class']
    balanced_df = balanced_df[['text', 'label', 'severity']]
    
    return balanced_df


def save_balanced(df: pd.DataFrame, output_path: Path, version: str):
    """Dengeli veri setini kaydet."""
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n💾 {version} veri seti kaydedildi: {output_path}")
    print(f"   Toplam örnek: {len(df)}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Severity Veri Seti Dengeleme")
    parser.add_argument("--three_class", action="store_true", 
                        help="3-sınıf versiyon da oluştur (orta+ağır birleşik)")
    parser.add_argument("--only_three", action="store_true",
                        help="Sadece 3-sınıf versiyon oluştur")
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("🎯 SEVERITY VERİ SETİ DENGELEME")
    print("=" * 60)
    
    # Veri yükle
    df = load_data(INPUT_FILE)
    
    # Orijinal dağılımı göster
    show_distribution(df, "ORİJİNAL DAĞILIM")
    
    # 4-sınıf dengeli veri seti
    if not args.only_three:
        balanced_4class = create_balanced_4class(df)
        show_distribution(balanced_4class, "DENGELİ DAĞILIM (4-SINIF)")
        save_balanced(balanced_4class, OUTPUT_4CLASS, "4-sınıf")
    
    # 3-sınıf dengeli veri seti (opsiyonel)
    if args.three_class or args.only_three:
        balanced_3class = create_balanced_3class(df)
        show_distribution(balanced_3class, "DENGELİ DAĞILIM (3-SINIF)")
        save_balanced(balanced_3class, OUTPUT_3CLASS, "3-sınıf")
    
    # Özet
    print("\n" + "=" * 60)
    print("✅ İŞLEM TAMAMLANDI")
    print("=" * 60)
    
    if not args.only_three:
        print(f"\n📁 4-sınıf dosya: {OUTPUT_4CLASS}")
        print("   Kullanım: Severity 0-3 tahmini için")
    
    if args.three_class or args.only_three:
        print(f"\n📁 3-sınıf dosya: {OUTPUT_3CLASS}")
        print("   Kullanım: Minimal/Hafif/Orta+Ağır risk kategorileri için")
    
    print("\n💡 Sonraki adım:")
    print("   python train_multitask_severity.py --severity_file data/depression_severity_balanced.csv")


if __name__ == "__main__":
    main()
