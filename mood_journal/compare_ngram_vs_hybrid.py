#!/usr/bin/env python3
"""
N-gram Baseline vs Hibrit Model Karşılaştırması

Bu script iki yaklaşımı karşılaştırır:
1. N-gram + TF-IDF + Logistic Regression (Geleneksel)
2. DistilBERTurk + Keywords (Hibrit - Modern)

N-gram Nasıl Çalışır?
- Unigram (n=1): Tek kelimeler → ["bugün", "çok", "üzgünüm"]
- Bigram (n=2): İkili diziler → ["bugün_çok", "çok_üzgünüm"]
- Trigram (n=3): Üçlü diziler → ["bugün_çok_üzgünüm"]

TF-IDF: Kelimenin önemini hesaplar
- TF (Term Frequency): Kelime metinde kaç kez geçiyor
- IDF (Inverse Document Frequency): Kelime tüm metinlerde ne kadar nadir
"""

import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# =============================================================================
# VERİ YÜKLEME
# =============================================================================

def load_data() -> pd.DataFrame:
    """Mood verisini yükle."""
    dfs = []
    
    # Sentetik veri
    syn_path = Path("data/synthetic_mood_dataset.csv")
    if syn_path.exists():
        df = pd.read_csv(syn_path)
        df = df.rename(columns={'label_5class': 'label'})
        dfs.append(df[['text', 'label']])
        print(f"✅ Sentetik veri: {len(df)} örnek")
    
    # Manual veri
    man_path = Path("mood_nlp_dataset_template.csv")
    if man_path.exists():
        try:
            df = pd.read_csv(man_path)
            if 'code_switching' in df.columns:
                df = df[df['code_switching'] == 0]
            if 'clean_text' in df.columns and 'label_5class' in df.columns:
                df['text'] = df['clean_text'].fillna(df.get('raw_text', ''))
                df['label'] = df['label_5class']
                dfs.append(df[['text', 'label']])
                print(f"✅ Manual veri: {len(df)} örnek")
        except Exception as e:
            print(f"⚠️ Manual veri yüklenemedi: {e}")
    
    if not dfs:
        raise ValueError("Veri bulunamadı!")
    
    data = pd.concat(dfs, ignore_index=True)
    data['label'] = data['label'].str.strip().str.lower()
    
    return data

# =============================================================================
# N-GRAM MODELLERİ
# =============================================================================

class NGramClassifier:
    """N-gram tabanlı sınıflandırıcı."""
    
    def __init__(
        self, 
        ngram_range: Tuple[int, int] = (1, 3),
        max_features: int = 10000,
        classifier: str = "logistic"
    ):
        self.ngram_range = ngram_range
        self.max_features = max_features
        
        # Classifier seçimi
        if classifier == "logistic":
            clf = LogisticRegression(max_iter=1000, class_weight='balanced')
        elif classifier == "svm":
            clf = LinearSVC(class_weight='balanced', max_iter=2000)
        elif classifier == "naive_bayes":
            clf = MultinomialNB()
        elif classifier == "random_forest":
            clf = RandomForestClassifier(n_estimators=100, class_weight='balanced')
        else:
            raise ValueError(f"Unknown classifier: {classifier}")
        
        # Pipeline: TF-IDF + Classifier
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=max_features,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,  # Log scaling
            )),
            ('clf', clf)
        ])
        
        self.label_encoder = None
        self.labels = None
    
    def fit(self, texts: List[str], labels: List[str]):
        """Model eğit."""
        # Label encoding
        self.labels = sorted(set(labels))
        self.label_encoder = {label: i for i, label in enumerate(self.labels)}
        
        y = [self.label_encoder[label] for label in labels]
        self.pipeline.fit(texts, y)
        
        return self
    
    def predict(self, texts: List[str]) -> List[str]:
        """Tahmin yap."""
        y_pred = self.pipeline.predict(texts)
        return [self.labels[i] for i in y_pred]
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Olasılık tahmini."""
        if hasattr(self.pipeline.named_steps['clf'], 'predict_proba'):
            return self.pipeline.named_steps['clf'].predict_proba(
                self.pipeline.named_steps['tfidf'].transform(texts)
            )
        else:
            # SVM için decision function'ı olasılığa çevir
            decision = self.pipeline.decision_function(texts)
            # Softmax benzeri normalizasyon
            exp_decision = np.exp(decision - np.max(decision, axis=1, keepdims=True))
            return exp_decision / exp_decision.sum(axis=1, keepdims=True)
    
    def get_feature_importance(self, top_n: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """Her sınıf için en önemli n-gramları göster."""
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        
        clf = self.pipeline.named_steps['clf']
        if hasattr(clf, 'coef_'):
            coef = clf.coef_
        else:
            return {}
        
        importance = {}
        for i, label in enumerate(self.labels):
            if len(coef.shape) == 1:
                # Binary classification
                scores = coef
            else:
                scores = coef[i]
            
            top_indices = np.argsort(scores)[-top_n:][::-1]
            importance[label] = [
                (feature_names[idx], scores[idx]) 
                for idx in top_indices
            ]
        
        return importance

# =============================================================================
# KEYWORD BAZLI MODEL (Baseline)
# =============================================================================

class KeywordClassifier:
    """Sadece anahtar kelime bazlı sınıflandırıcı."""
    
    KEYWORDS = {
        'depresyon': [
            'umutsuz', 'anlamsız', 'değersiz', 'yalnız', 'mutsuz', 'üzgün',
            'boş', 'karanlık', 'çaresiz', 'tükenmiş', 'bitkin', 'yorgun',
            'istemiyorum', 'yapamıyorum', 'zevk almıyorum', 'enerji yok',
            'kalkamıyorum', 'yataktan', 'hiçbir şey'
        ],
        'anksiyete': [
            'kaygı', 'endişe', 'korku', 'panik', 'tedirgin', 'huzursuz',
            'gergin', 'titreme', 'nefes alamıyorum', 'kalbim çarpıyor',
            'ya olursa', 'korkuyorum', 'telaş', 'senaryolar'
        ],
        'stres': [
            'stres', 'baskı', 'yoğun', 'yetişmiyor', 'bunaldım', 'sıkıştım',
            'başım ağrıyor', 'uyuyamıyorum', 'zaman yok', 'acele', 'koştur',
            'teslim', 'deadline', 'iş yoğun'
        ],
        'bipolar': [
            'bir gün', 'ertesi gün', 'bazen çok', 'bazen hiç', 'dalgalanma',
            'inişli çıkışlı', 'enerjik sonra', 'mutlu sonra üzgün', 'uçlar',
            'mod değişiyor', 'aynı gün'
        ],
        'normal': [
            'iyi', 'güzel', 'normal', 'dengeli', 'sakin', 'huzurlu',
            'rahat', 'keyifli', 'memnun', 'yolunda', 'güzel geçti'
        ]
    }
    
    def predict(self, text: str) -> Tuple[str, Dict[str, float]]:
        """Keyword bazlı tahmin."""
        text_lower = text.lower()
        
        scores = {}
        for label, keywords in self.KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            scores[label] = count
        
        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        else:
            # Hiç eşleşme yoksa "normal" varsay
            scores = {k: 0.2 for k in self.KEYWORDS.keys()}
        
        predicted = max(scores, key=scores.get)
        return predicted, scores

# =============================================================================
# KARŞILAŞTIRMA
# =============================================================================

def compare_models(data: pd.DataFrame):
    """Tüm modelleri karşılaştır."""
    
    print("\n" + "="*70)
    print("MODEL KARŞILAŞTIRMASI")
    print("="*70)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'].tolist(),
        data['label'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=data['label']
    )
    
    print(f"\n📊 Veri Dağılımı:")
    print(f"   Train: {len(X_train)} örnek")
    print(f"   Test: {len(X_test)} örnek")
    print(f"   Sınıflar: {sorted(set(y_train))}")
    
    results = []
    
    # 1. Keyword Baseline
    print("\n" + "-"*50)
    print("1️⃣ KEYWORD BASELINE")
    print("-"*50)
    
    kw_clf = KeywordClassifier()
    y_pred_kw = [kw_clf.predict(text)[0] for text in X_test]
    
    kw_acc = accuracy_score(y_test, y_pred_kw)
    kw_f1 = f1_score(y_test, y_pred_kw, average='macro')
    
    print(f"   Accuracy: {kw_acc:.2%}")
    print(f"   Macro F1: {kw_f1:.2%}")
    
    results.append({
        'Model': 'Keyword Baseline',
        'N-gram Range': '-',
        'Accuracy': kw_acc,
        'Macro F1': kw_f1
    })
    
    # 2. N-gram modelleri
    ngram_configs = [
        ((1, 1), "Unigram (1-gram)"),
        ((1, 2), "Unigram + Bigram (1-2)"),
        ((1, 3), "Unigram + Bigram + Trigram (1-3)"),
        ((2, 3), "Bigram + Trigram (2-3)"),
    ]
    
    classifiers = [
        ("logistic", "Logistic Regression"),
        ("svm", "Linear SVM"),
        ("naive_bayes", "Naive Bayes"),
    ]
    
    print("\n" + "-"*50)
    print("2️⃣ N-GRAM MODELLERİ")
    print("-"*50)
    
    best_model = None
    best_f1 = 0
    
    for ngram_range, ngram_name in ngram_configs:
        for clf_type, clf_name in classifiers:
            try:
                model = NGramClassifier(
                    ngram_range=ngram_range,
                    max_features=5000,
                    classifier=clf_type
                )
                
                start = time.time()
                model.fit(X_train, y_train)
                train_time = time.time() - start
                
                y_pred = model.predict(X_test)
                
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='macro')
                
                model_name = f"{ngram_name} + {clf_name}"
                
                results.append({
                    'Model': model_name,
                    'N-gram Range': str(ngram_range),
                    'Accuracy': acc,
                    'Macro F1': f1,
                    'Train Time': f"{train_time:.2f}s"
                })
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_model = (model, model_name)
                
            except Exception as e:
                print(f"   ⚠️ {ngram_name} + {clf_name}: {e}")
    
    # Sonuçları göster
    print("\n" + "="*70)
    print("📊 SONUÇ TABLOSU")
    print("="*70)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Macro F1', ascending=False)
    
    print("\n" + results_df.to_string(index=False))
    
    # En iyi modelin detaylı raporu
    if best_model:
        model, model_name = best_model
        print("\n" + "="*70)
        print(f"🏆 EN İYİ MODEL: {model_name}")
        print("="*70)
        
        y_pred = model.predict(X_test)
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        importance = model.get_feature_importance(top_n=5)
        if importance:
            print("\n📌 Her Sınıf İçin En Önemli N-gramlar:")
            for label, features in importance.items():
                print(f"\n   {label.upper()}:")
                for feat, score in features:
                    print(f"      • {feat}: {score:.3f}")
    
    # Örnek tahminler
    print("\n" + "="*70)
    print("🔍 ÖRNEK TAHMİNLER")
    print("="*70)
    
    test_sentences = [
        "Bugün kendimi çok değersiz ve anlamsız hissettim",
        "Yarınki sınav için çok endişeliyim, kalbim çarpıyor",
        "İş yoğunluğundan başım çatlıyor, yetişemiyorum",
        "Dün çok enerjiktim ama bugün hiç gücüm yok",
        "Güzel bir gün geçirdim, arkadaşlarla buluştuk",
    ]
    
    if best_model:
        model, model_name = best_model
        kw_clf = KeywordClassifier()
        
        print(f"\nModel: {model_name}")
        print("-"*50)
        
        for text in test_sentences:
            ngram_pred = model.predict([text])[0]
            kw_pred, kw_scores = kw_clf.predict(text)
            
            proba = model.predict_proba([text])[0]
            ngram_conf = max(proba)
            
            print(f"\n📝 \"{text[:50]}...\"")
            print(f"   N-gram: {ngram_pred.upper()} ({ngram_conf:.1%})")
            print(f"   Keyword: {kw_pred.upper()} ({max(kw_scores.values()):.1%})")
    
    return results_df

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("="*70)
    print("N-GRAM vs HİBRİT MODEL KARŞILAŞTIRMASI")
    print("="*70)
    
    # Veri yükle
    data = load_data()
    print(f"\n📊 Toplam veri: {len(data)} örnek")
    print(f"📋 Sınıf dağılımı:\n{data['label'].value_counts()}")
    
    # Karşılaştır
    results = compare_models(data)
    
    print("\n" + "="*70)
    print("💡 SONUÇ VE ÖNERİ")
    print("="*70)
    print("""
    N-gram modeli:
    ✅ Hızlı eğitim (saniyeler)
    ✅ Açıklanabilir (hangi kelimeler önemli)
    ✅ Az veri ile çalışır
    ❌ Bağlam anlamaz ("çok iyi değil" = "iyi" + "değil")
    ❌ Kelime sırası önemli değil
    
    Hibrit (Transformer) modeli:
    ✅ Bağlamı anlar
    ✅ Semantik benzerlik yakalar
    ✅ Transfer learning ile güçlü
    ❌ Yavaş eğitim (dakikalar-saatler)
    ❌ Daha fazla veri/kaynak gerektirir
    
    ÖNERİ: N-gram'ı baseline olarak kullan, 
           Hibrit model ile karşılaştır!
    """)
