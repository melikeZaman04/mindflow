#!/usr/bin/env python3
"""
AŞAMA 2: Veri Artırma (Data Augmentation)

Bu script veri artırma teknikleri uygular:
1. Synonym Replacement (Eş anlamlı kelime değiştirme)
2. Random Insertion (Rastgele ekleme)
3. Random Swap (Rastgele yer değiştirme)
4. Random Deletion (Rastgele silme)
5. Back Translation (Geri çeviri - opsiyonel)
6. Paraphrase with LLM (LLM ile yeniden ifade - opsiyonel)

NOT: Bu script SADECE Aşama 1'de tavan yapıldığında kullanılmalı!

Kullanım:
    python augment_data.py --method eda --factor 2
    python augment_data.py --method synonym --factor 3
    python augment_data.py --method all --factor 2
"""

from __future__ import annotations

import argparse
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# =============================================================================
# TÜRKÇE RESOURCES
# =============================================================================

# Türkçe eş anlamlı kelimeler (psikolojik terimler odaklı)
TURKISH_SYNONYMS = {
    # Depresyon ilişkili
    'üzgün': ['mutsuz', 'kederli', 'hüzünlü', 'mahzun'],
    'mutsuz': ['üzgün', 'kederli', 'neşesiz', 'keyifsiz'],
    'umutsuz': ['çaresiz', 'ümitsiz', 'karamsarr'],
    'yorgun': ['bitkin', 'halsiz', 'tükenmiş', 'dermansız'],
    'değersiz': ['önemsiz', 'işe yaramaz', 'boşuna'],
    'anlamsız': ['boş', 'manasız', 'gereksiz'],
    'yalnız': ['yapayalnız', 'kimsesiz', 'tek başına'],
    
    # Anksiyete ilişkili
    'endişeli': ['kaygılı', 'tasalı', 'meraklı'],
    'kaygılı': ['endişeli', 'tedirgin', 'huzursuz'],
    'korkuyorum': ['ürküyorum', 'çekiniyorum', 'tedirginim'],
    'gergin': ['sinirli', 'asabi', 'stresli'],
    'tedirgin': ['huzursuz', 'rahatsız', 'kaygılı'],
    'panik': ['telaş', 'korku', 'dehşet'],
    
    # Stres ilişkili
    'stresli': ['gergin', 'bunalmış', 'sıkışmış'],
    'bunalmış': ['boğulmuş', 'sıkışmış', 'ezilmiş'],
    'yoğun': ['ağır', 'fazla', 'çok'],
    'acele': ['telaş', 'koşuşturma', 'hız'],
    
    # Bipolar ilişkili
    'enerjik': ['dinamik', 'canlı', 'hareketli'],
    'hızlı': ['çabuk', 'süratli', 'ani'],
    'yavaş': ['ağır', 'durgun', 'hareketsiz'],
    
    # Normal/pozitif
    'iyi': ['güzel', 'hoş', 'olumlu'],
    'mutlu': ['sevinçli', 'neşeli', 'keyifli'],
    'huzurlu': ['sakin', 'rahat', 'dingin'],
    'rahat': ['huzurlu', 'dinlenmiş', 'ferah'],
    
    # Fiiller
    'hissediyorum': ['duyuyorum', 'yaşıyorum'],
    'düşünüyorum': ['sanıyorum', 'zannediyorum'],
    'yapamıyorum': ['beceremiyorum', 'edemiyorum'],
    'istemiyorum': ['arzu etmiyorum', 'reddediyorum'],
    'kalkamıyorum': ['çıkamıyorum', 'ayağa duramıyorum'],
    'uyuyamıyorum': ['uyku tutmuyor', 'gözüme uyku girmiyor'],
    'odaklanamıyorum': ['konsantre olamıyorum', 'dikkatimi toplayamıyorum'],
}

# Türkçe stopwords (silinmemesi gerekenler)
TURKISH_STOPWORDS = {
    'bir', 'bu', 'şu', 'o', 've', 'ile', 'için', 'gibi', 'kadar',
    'de', 'da', 'mi', 'mı', 'mu', 'mü', 'ne', 'nasıl', 'neden',
    'ama', 'fakat', 'ancak', 'lakin', 'oysa', 'halbuki',
    'çok', 'az', 'daha', 'en', 'bile',
}


# =============================================================================
# EDA (Easy Data Augmentation) FUNCTIONS
# =============================================================================

def get_synonyms(word: str) -> List[str]:
    """Kelime için eş anlamlıları getir."""
    word_lower = word.lower()
    return TURKISH_SYNONYMS.get(word_lower, [])


def synonym_replacement(text: str, n: int = 1) -> str:
    """N adet kelimeyi eş anlamlısıyla değiştir."""
    words = text.split()
    new_words = words.copy()
    
    # Değiştirilebilir kelimeler
    replaceable = [(i, w) for i, w in enumerate(words) 
                   if w.lower() in TURKISH_SYNONYMS]
    
    if not replaceable:
        return text
    
    random.shuffle(replaceable)
    
    for i, word in replaceable[:n]:
        synonyms = get_synonyms(word)
        if synonyms:
            # Orijinal kelimenin büyük/küçük harf durumunu koru
            new_word = random.choice(synonyms)
            if word[0].isupper():
                new_word = new_word.capitalize()
            new_words[i] = new_word
    
    return ' '.join(new_words)


def random_insertion(text: str, n: int = 1) -> str:
    """Rastgele n adet eş anlamlı kelime ekle."""
    words = text.split()
    
    for _ in range(n):
        # Eş anlamlısı olan bir kelime bul
        candidates = [w for w in words if w.lower() in TURKISH_SYNONYMS]
        if not candidates:
            break
        
        word = random.choice(candidates)
        synonyms = get_synonyms(word)
        if synonyms:
            synonym = random.choice(synonyms)
            # Rastgele bir konuma ekle
            insert_pos = random.randint(0, len(words))
            words.insert(insert_pos, synonym)
    
    return ' '.join(words)


def random_swap(text: str, n: int = 1) -> str:
    """N adet kelime çiftinin yerini değiştir."""
    words = text.split()
    
    if len(words) < 2:
        return text
    
    for _ in range(n):
        idx1 = random.randint(0, len(words) - 1)
        idx2 = random.randint(0, len(words) - 1)
        words[idx1], words[idx2] = words[idx2], words[idx1]
    
    return ' '.join(words)


def random_deletion(text: str, p: float = 0.1) -> str:
    """Her kelimeyi p olasılıkla sil (stopwords hariç)."""
    words = text.split()
    
    if len(words) <= 3:
        return text
    
    new_words = []
    for word in words:
        # Stopwords'leri silme
        if word.lower() in TURKISH_STOPWORDS:
            new_words.append(word)
        elif random.random() > p:
            new_words.append(word)
    
    # En az 3 kelime kalsın
    if len(new_words) < 3:
        return text
    
    return ' '.join(new_words)


def eda_augment(
    text: str, 
    alpha_sr: float = 0.1,  # Synonym replacement oranı
    alpha_ri: float = 0.1,  # Random insertion oranı
    alpha_rs: float = 0.1,  # Random swap oranı
    p_rd: float = 0.1,      # Random deletion olasılığı
    num_aug: int = 4        # Üretilecek augmented örnek sayısı
) -> List[str]:
    """EDA (Easy Data Augmentation) ile veri artırma."""
    words = text.split()
    num_words = len(words)
    
    n_sr = max(1, int(alpha_sr * num_words))
    n_ri = max(1, int(alpha_ri * num_words))
    n_rs = max(1, int(alpha_rs * num_words))
    
    augmented = []
    
    for _ in range(num_aug):
        # Rastgele bir teknik seç
        choice = random.randint(0, 3)
        
        if choice == 0:
            aug_text = synonym_replacement(text, n_sr)
        elif choice == 1:
            aug_text = random_insertion(text, n_ri)
        elif choice == 2:
            aug_text = random_swap(text, n_rs)
        else:
            aug_text = random_deletion(text, p_rd)
        
        # Orijinalden farklıysa ekle
        if aug_text != text and aug_text not in augmented:
            augmented.append(aug_text)
    
    return augmented


# =============================================================================
# PSYCHOLOGICAL CONTEXT AUGMENTATION
# =============================================================================

# Mood-specific templates
MOOD_TEMPLATES = {
    'depresyon': [
        "{text} Hiçbir şey eskisi gibi değil.",
        "Her gün aynı şekilde hissediyorum: {text}",
        "{text} Bu döngüden çıkamıyorum.",
        "Uzun süredir böyle hissediyorum: {text}",
        "{text} Kimse anlamıyor.",
    ],
    'anksiyete': [
        "{text} Bu düşüncelerden kurtulamıyorum.",
        "Ya bir şey olursa diye sürekli düşünüyorum. {text}",
        "{text} Sakinleşemiyorum.",
        "Her an tetikte hissediyorum. {text}",
        "{text} Kontrol edemiyorum.",
    ],
    'stres': [
        "{text} Yetişemiyorum hiçbir şeye.",
        "Her şey üstüme geliyor. {text}",
        "{text} Nefes almaya vaktim yok.",
        "Bitmek bilmiyor. {text}",
        "{text} Tükenmek üzereyim.",
    ],
    'bipolar': [
        "Dün {text}, bugün tam tersi.",
        "Bazen öyle bazen böyle. {text}",
        "{text} Kendimi tanıyamıyorum.",
        "Mod değişimlerim çok hızlı. {text}",
        "{text} Kararsızım sürekli.",
    ],
    'normal': [
        "{text} Genel olarak iyiyim.",
        "Her şey yolunda gidiyor. {text}",
        "{text} Şükür problemim yok.",
        "Dengeli hissediyorum. {text}",
        "{text} Kendimle barışığım.",
    ],
}


def template_augment(text: str, label: str, num_aug: int = 2) -> List[str]:
    """Label-specific template ile augmentation."""
    templates = MOOD_TEMPLATES.get(label, [])
    if not templates:
        return []
    
    augmented = []
    selected = random.sample(templates, min(num_aug, len(templates)))
    
    for template in selected:
        # Metni kısalt (template'e sığması için)
        short_text = ' '.join(text.split()[:20])
        aug_text = template.format(text=short_text)
        augmented.append(aug_text)
    
    return augmented


# =============================================================================
# NOISE INJECTION
# =============================================================================

def add_typos(text: str, p: float = 0.05) -> str:
    """Gerçekçi yazım hataları ekle (Türkçe karakterler için)."""
    # Türkçe karakter hataları
    typo_map = {
        'ı': 'i',
        'i': 'ı',
        'ö': 'o',
        'o': 'ö',
        'ü': 'u',
        'u': 'ü',
        'ş': 's',
        's': 'ş',
        'ğ': 'g',
        'g': 'ğ',
        'ç': 'c',
        'c': 'ç',
    }
    
    result = []
    for char in text:
        if random.random() < p and char.lower() in typo_map:
            new_char = typo_map[char.lower()]
            if char.isupper():
                new_char = new_char.upper()
            result.append(new_char)
        else:
            result.append(char)
    
    return ''.join(result)


# =============================================================================
# MAIN AUGMENTATION PIPELINE
# =============================================================================

def augment_dataset(
    df: pd.DataFrame,
    augmentation_factor: int = 2,
    methods: List[str] = ['eda', 'template'],
    balance_classes: bool = True
) -> pd.DataFrame:
    """Veri setini artır."""
    
    logger.info(f"Original dataset size: {len(df)}")
    logger.info(f"Augmentation factor: {augmentation_factor}")
    logger.info(f"Methods: {methods}")
    
    augmented_rows = []
    
    # Sınıf dengesizliği için hedef sayı
    if balance_classes:
        max_count = df['label'].value_counts().max()
        target_counts = {label: max_count * augmentation_factor 
                        for label in df['label'].unique()}
    else:
        target_counts = {label: count * augmentation_factor 
                        for label, count in df['label'].value_counts().items()}
    
    for label in df['label'].unique():
        label_df = df[df['label'] == label]
        current_count = len(label_df)
        target = target_counts[label]
        needed = target - current_count
        
        logger.info(f"\n{label.upper()}: {current_count} → {target} (need {needed})")
        
        if needed <= 0:
            continue
        
        generated = 0
        attempts = 0
        max_attempts = needed * 10
        
        while generated < needed and attempts < max_attempts:
            # Rastgele bir örnek seç
            row = label_df.sample(1).iloc[0]
            text = row['text']
            
            # Augmentation metodlarından birini uygula
            method = random.choice(methods)
            
            if method == 'eda':
                aug_texts = eda_augment(text, num_aug=1)
            elif method == 'template':
                aug_texts = template_augment(text, label, num_aug=1)
            elif method == 'synonym':
                aug_text = synonym_replacement(text, n=2)
                aug_texts = [aug_text] if aug_text != text else []
            elif method == 'typo':
                aug_text = add_typos(text, p=0.05)
                aug_texts = [aug_text] if aug_text != text else []
            else:
                aug_texts = []
            
            for aug_text in aug_texts:
                if generated >= needed:
                    break
                
                augmented_rows.append({
                    'text': aug_text,
                    'label': label,
                    'source': f'augmented_{method}',
                    'original_text': text,
                })
                generated += 1
            
            attempts += 1
        
        logger.info(f"  Generated: {generated}")
    
    # Birleştir
    aug_df = pd.DataFrame(augmented_rows)
    
    # Orijinal veriyi de source ile işaretle
    df_copy = df.copy()
    if 'source' not in df_copy.columns:
        df_copy['source'] = 'original'
    
    combined = pd.concat([df_copy, aug_df], ignore_index=True)
    
    # Tekrarları kaldır
    combined = combined.drop_duplicates(subset=['text']).reset_index(drop=True)
    
    logger.info(f"\nFinal dataset size: {len(combined)}")
    logger.info(f"Label distribution:\n{combined['label'].value_counts()}")
    
    return combined


def load_data() -> pd.DataFrame:
    """Veriyi yükle."""
    dfs = []
    
    clinical_path = Path("data/clinical_mood_dataset.csv")
    if clinical_path.exists():
        df = pd.read_csv(clinical_path)
        df['source'] = 'clinical'
        dfs.append(df[['text', 'label', 'source']])
    
    synthetic_path = Path("data/synthetic_mood_dataset.csv")
    if synthetic_path.exists():
        df = pd.read_csv(synthetic_path)
        df = df.rename(columns={'label_5class': 'label'})
        df['source'] = 'synthetic'
        dfs.append(df[['text', 'label', 'source']])
    
    if not dfs:
        raise ValueError("No data found!")
    
    combined = pd.concat(dfs, ignore_index=True)
    combined['label'] = combined['label'].str.strip().str.lower()
    
    return combined


def main():
    parser = argparse.ArgumentParser(description="Data Augmentation for Mood Classification")
    parser.add_argument(
        "--method",
        type=str,
        choices=["eda", "synonym", "template", "typo", "all"],
        default="eda",
        help="Augmentation method"
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=2,
        help="Augmentation factor (multiply dataset by this)"
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        default=True,
        help="Balance classes"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/augmented_mood_dataset.csv"),
        help="Output path"
    )
    args = parser.parse_args()
    
    # Load data
    df = load_data()
    
    # Set methods
    if args.method == "all":
        methods = ["eda", "synonym", "template"]
    else:
        methods = [args.method]
    
    # Augment
    augmented = augment_dataset(
        df,
        augmentation_factor=args.factor,
        methods=methods,
        balance_classes=args.balance
    )
    
    # Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(args.output, index=False)
    logger.info(f"\nSaved to {args.output}")
    
    # Summary
    print("\n" + "="*60)
    print("AUGMENTATION SUMMARY")
    print("="*60)
    print(f"Original: {len(df)} samples")
    print(f"Augmented: {len(augmented)} samples")
    print(f"Increase: {len(augmented) / len(df):.1f}x")
    print("\nLabel distribution:")
    for label, count in augmented['label'].value_counts().items():
        orig = len(df[df['label'] == label])
        print(f"  {label}: {orig} → {count} (+{count - orig})")


if __name__ == "__main__":
    main()
