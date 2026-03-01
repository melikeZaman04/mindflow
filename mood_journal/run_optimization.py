#!/usr/bin/env python3
"""
🚀 NLP Model Optimizasyon Orchestrator

Bu script tüm optimizasyon sürecini otomatik yönetir:
1. Baseline model eğit ve değerlendir
2. Sonuçlara göre hangi aşamaya geçileceğine karar ver
3. Gerekirse veri artırma uygula
4. En iyi modeli seç ve kaydet

Kullanım:
    python run_optimization.py                    # Tam pipeline
    python run_optimization.py --quick            # Hızlı test (1 epoch)
    python run_optimization.py --stage 1          # Sadece Aşama 1
    python run_optimization.py --stage 2          # Sadece Aşama 2
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, accuracy_score, f1_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Thresholds
STAGE1_TARGET_F1 = 0.75  # Aşama 1 hedefi
STAGE2_TARGET_F1 = 0.80  # Aşama 2 hedefi
FINAL_TARGET_F1 = 0.85   # Final hedef


class OptimizationOrchestrator:
    """Optimizasyon sürecini yöneten ana sınıf."""
    
    def __init__(self, quick_mode: bool = False):
        self.quick_mode = quick_mode
        self.results_dir = Path("optimization_results")
        self.results_dir.mkdir(exist_ok=True)
        self.results: List[Dict[str, Any]] = []
        
    def run_command(self, cmd: List[str]) -> bool:
        """Komutu çalıştır ve sonucu döndür."""
        logger.info(f"Running: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Command failed: {e}")
            return False
    
    def evaluate_model(self, model_path: Path) -> Dict[str, float]:
        """Modeli değerlendir."""
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            return {'accuracy': 0, 'macro_f1': 0}
        
        logger.info(f"Evaluating model: {model_path}")
        
        # Load model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        model.to(device)
        model.eval()
        
        # Load test data
        clinical_path = Path("data/clinical_mood_dataset.csv")
        if not clinical_path.exists():
            return {'accuracy': 0, 'macro_f1': 0}
        
        df = pd.read_csv(clinical_path)
        
        # Quick mode: sadece 100 örnek
        if self.quick_mode:
            df = df.sample(min(100, len(df)), random_state=42)
        
        labels = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']
        label2id = {l: i for i, l in enumerate(labels)}
        
        predictions = []
        actuals = []
        
        for _, row in df.iterrows():
            inputs = tokenizer(
                row['text'], 
                return_tensors='pt', 
                truncation=True, 
                max_length=256
            ).to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                pred_idx = outputs.logits.argmax(dim=-1).item()
            
            predictions.append(pred_idx)
            actuals.append(label2id.get(row['label'].lower(), 3))
        
        accuracy = accuracy_score(actuals, predictions)
        macro_f1 = f1_score(actuals, predictions, average='macro')
        
        return {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
        }
    
    def run_stage1(self) -> Dict[str, Any]:
        """Aşama 1: Mevcut veriden maksimum performans."""
        logger.info("="*60)
        logger.info("AŞAMA 1: Mevcut Veriden Maksimum Performans")
        logger.info("="*60)
        
        experiments = [
            ("baseline", ["python", "optimize_model_v1.py", "--experiment", "baseline"]),
            ("focal_loss", ["python", "optimize_model_v1.py", "--experiment", "focal"]),
            ("weighted", ["python", "optimize_model_v1.py", "--experiment", "weighted"]),
        ]
        
        if not self.quick_mode:
            experiments.append(
                ("kfold", ["python", "optimize_model_v1.py", "--experiment", "kfold"])
            )
        
        best_f1 = 0
        best_experiment = None
        best_model_path = None
        
        for name, cmd in experiments:
            logger.info(f"\n--- Experiment: {name} ---")
            
            success = self.run_command(cmd)
            if not success:
                logger.warning(f"Experiment {name} failed, skipping...")
                continue
            
            # Evaluate
            model_path = Path(f"models/optimized-mood/{name}")
            if name == "kfold":
                model_path = Path("models/optimized-mood/kfold/fold_0")
            
            metrics = self.evaluate_model(model_path)
            
            result = {
                'experiment': name,
                'accuracy': metrics['accuracy'],
                'macro_f1': metrics['macro_f1'],
                'model_path': str(model_path),
            }
            self.results.append(result)
            
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
            logger.info(f"  Macro F1: {metrics['macro_f1']:.3f}")
            
            if metrics['macro_f1'] > best_f1:
                best_f1 = metrics['macro_f1']
                best_experiment = name
                best_model_path = model_path
        
        return {
            'stage': 1,
            'best_experiment': best_experiment,
            'best_f1': best_f1,
            'best_model_path': str(best_model_path) if best_model_path else None,
            'target_reached': best_f1 >= STAGE1_TARGET_F1,
        }
    
    def run_stage2(self) -> Dict[str, Any]:
        """Aşama 2: Veri artırma."""
        logger.info("="*60)
        logger.info("AŞAMA 2: Veri Artırma")
        logger.info("="*60)
        
        # Veri artır
        factor = 2 if self.quick_mode else 3
        cmd = ["python", "augment_data.py", "--method", "all", "--factor", str(factor), "--balance"]
        success = self.run_command(cmd)
        
        if not success:
            return {'stage': 2, 'success': False, 'error': 'Augmentation failed'}
        
        # TODO: Artırılmış veri ile model eğit
        # Bu aşamada optimize_model_v1.py'ı augmented veriyi kullanacak şekilde
        # güncellemek gerekiyor
        
        logger.info("Veri artırma tamamlandı!")
        logger.info("Artırılmış veri ile model eğitimi için optimize_model_v1.py'ı güncelleyin.")
        
        return {
            'stage': 2,
            'success': True,
            'augmented_data': 'data/augmented_mood_dataset.csv',
        }
    
    def save_final_report(self):
        """Final raporu kaydet."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.results_dir / f"optimization_report_{timestamp}.json"
        
        report = {
            'timestamp': timestamp,
            'experiments': self.results,
            'best_model': max(self.results, key=lambda x: x.get('macro_f1', 0)) if self.results else None,
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Report saved: {report_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("OPTİMİZASYON SONUÇ ÖZETİ")
        print("="*60)
        
        if self.results:
            print(f"\n{'Experiment':<20} {'Accuracy':<12} {'Macro F1':<12}")
            print("-"*44)
            for r in sorted(self.results, key=lambda x: -x.get('macro_f1', 0)):
                print(f"{r['experiment']:<20} {r.get('accuracy', 0):.3f}        {r.get('macro_f1', 0):.3f}")
            
            best = max(self.results, key=lambda x: x.get('macro_f1', 0))
            print(f"\n🏆 En iyi model: {best['experiment']}")
            print(f"   Macro F1: {best.get('macro_f1', 0):.3f}")
            print(f"   Path: {best.get('model_path', 'N/A')}")
    
    def run(self, stage: int = 0):
        """Ana çalıştırma fonksiyonu."""
        print("\n" + "="*60)
        print("🚀 NLP MODEL OPTİMİZASYON BAŞLATILIYOR")
        print("="*60)
        print(f"   Quick Mode: {self.quick_mode}")
        print(f"   Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        print(f"   Stage: {'All' if stage == 0 else stage}")
        print("="*60 + "\n")
        
        if stage == 0 or stage == 1:
            stage1_result = self.run_stage1()
            
            if stage1_result['target_reached']:
                logger.info(f"✅ Aşama 1 hedefi ({STAGE1_TARGET_F1:.0%}) aşıldı!")
                logger.info("Aşama 2'ye gerek olmayabilir.")
            else:
                logger.info(f"⚠️ Aşama 1 hedefi ({STAGE1_TARGET_F1:.0%}) aşılamadı.")
                logger.info("Aşama 2 (veri artırma) önerilir.")
        
        if stage == 0 or stage == 2:
            if stage == 0:
                # Check if we need stage 2
                if self.results:
                    best_f1 = max(r.get('macro_f1', 0) for r in self.results)
                    if best_f1 >= STAGE1_TARGET_F1:
                        logger.info("Aşama 1 yeterli, Aşama 2 atlanıyor.")
                    else:
                        self.run_stage2()
                else:
                    self.run_stage2()
            else:
                self.run_stage2()
        
        self.save_final_report()
        
        print("\n" + "="*60)
        print("✅ OPTİMİZASYON TAMAMLANDI")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="NLP Model Optimization Orchestrator")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode for testing (1 epoch, smaller data)"
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Which stage to run (0=all, 1=optimization, 2=augmentation)"
    )
    args = parser.parse_args()
    
    orchestrator = OptimizationOrchestrator(quick_mode=args.quick)
    orchestrator.run(stage=args.stage)


if __name__ == "__main__":
    main()
