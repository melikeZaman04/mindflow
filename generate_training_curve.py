# -*- coding: utf-8 -*-
"""
Training Loss ve Epoch Grafiği Oluşturma
Akademik Rapor için Görselleştirme
"""

import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np
import os

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Trainer state dosyasını yükle
trainer_state_path = r"c:\Users\zaman\OneDrive\Desktop\2209-B\models\multitask-severity-3class\checkpoints\checkpoint-2529\trainer_state.json"

with open(trainer_state_path, 'r', encoding='utf-8') as f:
    trainer_state = json.load(f)

log_history = trainer_state['log_history']

# Verileri ayıkla
train_steps = []
train_losses = []
eval_epochs = []
eval_losses = []
eval_f1_scores = []
mood_losses = []
severity_losses = []
mood_steps = []

for entry in log_history:
    # Training loss (grad_norm içeren kayıtlar - training step)
    if 'loss' in entry and 'grad_norm' in entry:
        train_steps.append(entry['step'])
        train_losses.append(entry['loss'])
    
    # Mood ve Severity loss
    if 'loss_mood' in entry and 'loss_severity' in entry:
        mood_losses.append(entry['loss_mood'])
        severity_losses.append(entry['loss_severity'])
        mood_steps.append(entry['step'])
    
    # Evaluation sonuçları
    if 'eval_loss' in entry:
        eval_epochs.append(entry['epoch'])
        eval_losses.append(entry['eval_loss'])
        eval_f1_scores.append(entry.get('eval_macro_f1', 0))

# Output klasörü
output_dir = r"c:\Users\zaman\OneDrive\Desktop\2209-B\outputs"
os.makedirs(output_dir, exist_ok=True)

# ==================== GÖRSEL 1: Training Loss Eğrisi ====================
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(train_steps, train_losses, 'b-', linewidth=2, label='Training Loss', alpha=0.8)
ax.scatter(train_steps[::5], train_losses[::5], c='blue', s=30, alpha=0.6)

ax.set_xlabel('Training Step', fontsize=12, fontweight='bold')
ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
ax.set_title('Model Eğitim Süreci - Training Loss Eğrisi', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, max(train_losses) * 1.1)

# Annotate başlangıç ve bitiş değerleri
ax.annotate(f'Başlangıç: {train_losses[0]:.3f}', 
            xy=(train_steps[0], train_losses[0]), 
            xytext=(train_steps[0]+200, train_losses[0]+0.1),
            fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate(f'Son: {train_losses[-1]:.3f}', 
            xy=(train_steps[-1], train_losses[-1]), 
            xytext=(train_steps[-1]-400, train_losses[-1]+0.3),
            fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_loss_curve.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ training_loss_curve.png kaydedildi")

# ==================== GÖRSEL 2: Epoch vs Loss (Train & Validation) ====================
fig, ax1 = plt.subplots(figsize=(10, 6))

# Training loss (step bazlı, epoch'a çevir)
train_epochs_approx = [s / (2529/9) for s in train_steps]  # Yaklaşık epoch

ax1.plot(train_epochs_approx, train_losses, 'b-', linewidth=2, label='Training Loss', alpha=0.7)
ax1.plot(eval_epochs, eval_losses, 'r-o', linewidth=2.5, markersize=8, label='Validation Loss')

ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
ax1.set_title('Training vs Validation Loss - Epoch Bazlı Karşılaştırma', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 9.5)

# Overfitting analizi için gap göster
for i, (epoch, v_loss) in enumerate(zip(eval_epochs, eval_losses)):
    if i > 0:
        ax1.axvline(x=epoch, color='gray', linestyle='--', alpha=0.2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'train_vs_val_loss.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ train_vs_val_loss.png kaydedildi")

# ==================== GÖRSEL 3: Multitask Loss Bileşenleri ====================
fig, ax = plt.subplots(figsize=(10, 6))

# Her step için değil, unique step değerleri için
unique_steps = []
unique_mood = []
unique_severity = []

for i, step in enumerate(mood_steps):
    if step not in unique_steps:
        unique_steps.append(step)
        unique_mood.append(mood_losses[i])
        unique_severity.append(severity_losses[i])

ax.plot(unique_steps, unique_mood, 'g-', linewidth=2, label='Mood Loss', alpha=0.8)
ax.plot(unique_steps, unique_severity, 'orange', linewidth=2, label='Severity Loss', alpha=0.8)

ax.set_xlabel('Training Step', fontsize=12, fontweight='bold')
ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
ax.set_title('Multitask Model - Görev Bazlı Loss Değişimi', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'multitask_loss_components.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ multitask_loss_components.png kaydedildi")

# ==================== GÖRSEL 4: Macro F1 Score Gelişimi ====================
fig, ax = plt.subplots(figsize=(10, 6))

colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(eval_epochs)))
bars = ax.bar(range(1, len(eval_epochs)+1), eval_f1_scores, color=colors, edgecolor='black', linewidth=1.2)

ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax.set_ylabel('Macro F1 Score', fontsize=12, fontweight='bold')
ax.set_title('Epoch Bazlı Model Performansı (Macro F1)', fontsize=14, fontweight='bold')
ax.set_xticks(range(1, len(eval_epochs)+1))
ax.set_ylim(0, 1.0)
ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='Hedef (0.90)')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Bar üzerine değer yaz
for bar, score in zip(bars, eval_f1_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
            f'{score:.2f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'epoch_f1_progress.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ epoch_f1_progress.png kaydedildi")

# ==================== GÖRSEL 5: Kapsamlı Dashboard ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Sol üst: Training Loss
ax1 = axes[0, 0]
ax1.plot(train_steps, train_losses, 'b-', linewidth=2)
ax1.fill_between(train_steps, train_losses, alpha=0.3)
ax1.set_xlabel('Step')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss Eğrisi', fontweight='bold')
ax1.grid(True, alpha=0.3)

# Sağ üst: Train vs Val Loss
ax2 = axes[0, 1]
ax2.plot(train_epochs_approx, train_losses, 'b-', linewidth=1.5, alpha=0.6, label='Train')
ax2.plot(eval_epochs, eval_losses, 'r-o', linewidth=2, markersize=8, label='Val')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title('Training vs Validation Loss', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Sol alt: Multitask Losses
ax3 = axes[1, 0]
ax3.plot(unique_steps, unique_mood, 'g-', linewidth=2, label='Mood')
ax3.plot(unique_steps, unique_severity, 'orange', linewidth=2, label='Severity')
ax3.set_xlabel('Step')
ax3.set_ylabel('Loss')
ax3.set_title('Görev Bazlı Loss (Multitask)', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Sağ alt: F1 Score
ax4 = axes[1, 1]
ax4.bar(range(1, len(eval_epochs)+1), eval_f1_scores, color='steelblue', edgecolor='navy')
ax4.axhline(y=eval_f1_scores[-1], color='green', linestyle='--', label=f'Final: {eval_f1_scores[-1]:.3f}')
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Macro F1')
ax4.set_title('Epoch Bazlı F1 Score', fontweight='bold')
ax4.set_ylim(0, 1.0)
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.suptitle('Model Eğitim Süreci - Kapsamlı Analiz Dashboard', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_dashboard.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ training_dashboard.png kaydedildi")

# ==================== Özet İstatistikler ====================
print("\n" + "="*60)
print("EĞİTİM SÜRECİ ÖZET İSTATİSTİKLERİ")
print("="*60)
print(f"Toplam Epoch: {trainer_state['num_train_epochs']}")
print(f"Toplam Step: {trainer_state['global_step']}")
print(f"Başlangıç Training Loss: {train_losses[0]:.4f}")
print(f"Son Training Loss: {train_losses[-1]:.4f}")
print(f"Loss Azalma Oranı: {((train_losses[0]-train_losses[-1])/train_losses[0]*100):.1f}%")
print(f"\nValidation Loss (ilk → son): {eval_losses[0]:.4f} → {eval_losses[-1]:.4f}")
print(f"Macro F1 (ilk → son): {eval_f1_scores[0]:.4f} → {eval_f1_scores[-1]:.4f}")
print(f"En İyi Macro F1: {max(eval_f1_scores):.4f} (Epoch {eval_f1_scores.index(max(eval_f1_scores))+1})")
print("="*60)
print(f"\n✓ Tüm görseller kaydedildi: {output_dir}")
