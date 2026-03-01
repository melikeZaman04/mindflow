#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Academic Report Visualizations
===============================
Generate comprehensive performance visualizations for academic report
"""

import sys
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

# Windows Unicode fix
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300

# Paths
BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "results"
METRICS_FILE = RESULTS_DIR / "conditionB_final_metrics.json"

# Load metrics
print("Loading metrics...")
with open(METRICS_FILE, 'r', encoding='utf-8') as f:
    metrics = json.load(f)

# Class labels
CLASSES = ['anksiyete', 'bipolar', 'depresyon', 'normal', 'stres']
CLASS_LABELS_TR = ['Anksiyete', 'Bipolar', 'Depresyon', 'Normal', 'Stres']

# Colors
COLORS = {
    'anksiyete': '#FF6B6B',  # Red
    'bipolar': '#4ECDC4',     # Teal
    'depresyon': '#45B7D1',   # Blue
    'normal': '#96CEB4',      # Green
    'stres': '#FFEAA7'        # Yellow
}

# Extract data
per_class = metrics['per_class']
precision = [per_class[cls]['precision'] * 100 for cls in CLASSES]
recall = [per_class[cls]['recall'] * 100 for cls in CLASSES]
f1 = [per_class[cls]['f1'] * 100 for cls in CLASSES]
support = [per_class[cls]['support'] for cls in CLASSES]

print(f"Overall Accuracy: {metrics['accuracy']*100:.2f}%")
print(f"Macro F1: {metrics['macro_f1']:.4f}")

# =============================================================================
# FIGURE 1: Per-Class Performance (Bar Chart)
# =============================================================================
print("\n[1/5] Creating per-class performance bar chart...")

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(CLASSES))
width = 0.25

bars1 = ax.bar(x - width, precision, width, label='Precision', color='#FF6B6B', alpha=0.8)
bars2 = ax.bar(x, recall, width, label='Recall', color='#4ECDC4', alpha=0.8)
bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#45B7D1', alpha=0.8)

# Add value labels on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xlabel('Mood Classes', fontsize=12, fontweight='bold')
ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_title('Per-Class Performance Metrics: Precision, Recall, F1-Score', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(CLASS_LABELS_TR, fontsize=11)
ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax.set_ylim(0, 105)
ax.grid(axis='y', alpha=0.3)

# Add horizontal line for 80% threshold
ax.axhline(y=80, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='80% Threshold')

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig1_per_class_metrics.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# FIGURE 2: Performance Heatmap
# =============================================================================
print("[2/5] Creating performance heatmap...")

fig, ax = plt.subplots(figsize=(10, 6))

# Create data matrix
data = np.array([precision, recall, f1])
df = pd.DataFrame(data, 
                  columns=CLASS_LABELS_TR,
                  index=['Precision (%)', 'Recall (%)', 'F1-Score (%)'])

# Create heatmap
sns.heatmap(df, annot=True, fmt='.1f', cmap='RdYlGn', center=85, 
            vmin=75, vmax=100, cbar_kws={'label': 'Score (%)'},
            linewidths=1, linecolor='white', ax=ax)

ax.set_title('Performance Heatmap: All Metrics by Class', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('Mood Classes', fontsize=12, fontweight='bold')
ax.set_ylabel('Metrics', fontsize=12, fontweight='bold')

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig2_performance_heatmap.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# FIGURE 3: Radar Chart (Spider Plot)
# =============================================================================
print("[3/5] Creating radar chart...")

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

# Number of variables
categories = CLASS_LABELS_TR
N = len(categories)

# Compute angle for each axis
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # Complete the circle

# Plot data
precision_plot = precision + [precision[0]]
recall_plot = recall + [recall[0]]
f1_plot = f1 + [f1[0]]

ax.plot(angles, precision_plot, 'o-', linewidth=2, label='Precision', color='#FF6B6B')
ax.fill(angles, precision_plot, alpha=0.15, color='#FF6B6B')

ax.plot(angles, recall_plot, 'o-', linewidth=2, label='Recall', color='#4ECDC4')
ax.fill(angles, recall_plot, alpha=0.15, color='#4ECDC4')

ax.plot(angles, f1_plot, 'o-', linewidth=2, label='F1-Score', color='#45B7D1')
ax.fill(angles, f1_plot, alpha=0.15, color='#45B7D1')

# Fix axis to go in the right order
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

# Set y-axis limits
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=9)

ax.set_title('Performance Radar Chart: All Classes', 
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig3_radar_chart.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# FIGURE 4: F1-Score Comparison with Error Bars
# =============================================================================
print("[4/5] Creating F1-score comparison with confidence intervals...")

fig, ax = plt.subplots(figsize=(10, 6))

# Sort by F1 score
sorted_indices = np.argsort(f1)
sorted_classes = [CLASS_LABELS_TR[i] for i in sorted_indices]
sorted_f1 = [f1[i] for i in sorted_indices]
sorted_colors = [list(COLORS.values())[i] for i in sorted_indices]

# Create horizontal bar chart
bars = ax.barh(sorted_classes, sorted_f1, color=sorted_colors, alpha=0.7, edgecolor='black')

# Add value labels
for i, (bar, value) in enumerate(zip(bars, sorted_f1)):
    # Determine color category
    if value >= 90:
        status = "Excellent"
        status_color = 'darkgreen'
    elif value >= 85:
        status = "Very Good"
        status_color = 'green'
    elif value >= 80:
        status = "Good"
        status_color = 'orange'
    else:
        status = "Needs Improvement"
        status_color = 'red'
    
    ax.text(value + 1, i, f'{value:.1f}% ({status})', 
            va='center', fontsize=10, fontweight='bold', color=status_color)

# Add reference lines
ax.axvline(x=80, color='red', linestyle='--', linewidth=1.5, alpha=0.5, label='Good Threshold (80%)')
ax.axvline(x=90, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label='Excellent Threshold (90%)')

# Add overall macro F1
macro_f1_pct = metrics['macro_f1'] * 100
ax.axvline(x=macro_f1_pct, color='blue', linestyle='-', linewidth=2, alpha=0.7, 
           label=f'Macro F1: {macro_f1_pct:.1f}%')

ax.set_xlabel('F1-Score (%)', fontsize=12, fontweight='bold')
ax.set_ylabel('Mood Classes', fontsize=12, fontweight='bold')
ax.set_title('F1-Score Ranking: Performance Comparison Across Classes', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(0, 100)
ax.legend(loc='lower right', fontsize=10)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig4_f1_comparison.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# FIGURE 5: Comprehensive Metrics Table (Visual)
# =============================================================================
print("[5/5] Creating comprehensive metrics table visualization...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('tight')
ax.axis('off')

# Prepare table data
table_data = []
for i, cls in enumerate(CLASSES):
    row = [
        CLASS_LABELS_TR[i],
        f"{precision[i]:.2f}%",
        f"{recall[i]:.2f}%",
        f"{f1[i]:.2f}%",
        f"{support[i]}",
        f"{precision[i]:.1f}/{recall[i]:.1f}"
    ]
    table_data.append(row)

# Add summary rows
table_data.append(['', '', '', '', '', ''])  # Separator
table_data.append([
    'MACRO AVG',
    f"{np.mean(precision):.2f}%",
    f"{np.mean(recall):.2f}%",
    f"{metrics['macro_f1']*100:.2f}%",
    f"{sum(support)}",
    '-'
])
table_data.append([
    'ACCURACY',
    '-',
    '-',
    f"{metrics['accuracy']*100:.2f}%",
    f"{sum(support)}",
    '-'
])

# Column headers
columns = ['Class', 'Precision', 'Recall', 'F1-Score', 'Support', 'P/R Ratio']

# Create table
table = ax.table(cellText=table_data, colLabels=columns,
                cellLoc='center', loc='center',
                colWidths=[0.15, 0.12, 0.12, 0.12, 0.10, 0.12])

# Style table
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Color header
for i in range(len(columns)):
    table[(0, i)].set_facecolor('#4ECDC4')
    table[(0, i)].set_text_props(weight='bold', color='white', fontsize=12)

# Color data rows
for i in range(1, len(CLASSES) + 1):
    # Alternate row colors
    bg_color = '#f0f0f0' if i % 2 == 0 else 'white'
    for j in range(len(columns)):
        table[(i, j)].set_facecolor(bg_color)
    
    # Highlight class name
    table[(i, 0)].set_text_props(weight='bold')
    
    # Color-code F1 scores
    f1_val = f1[i-1]
    if f1_val >= 90:
        table[(i, 3)].set_facecolor('#96CEB4')  # Green
    elif f1_val >= 85:
        table[(i, 3)].set_facecolor('#FFEAA7')  # Yellow
    elif f1_val >= 80:
        table[(i, 3)].set_facecolor('#FFD699')  # Orange
    else:
        table[(i, 3)].set_facecolor('#FF9999')  # Red

# Color summary rows
for i in range(len(table_data) - 2, len(table_data)):
    for j in range(len(columns)):
        table[(i + 1, j)].set_facecolor('#E8F4F8')
        table[(i + 1, j)].set_text_props(weight='bold')

# Add title
ax.text(0.5, 0.95, 'Comprehensive Performance Metrics Table', 
        horizontalalignment='center', verticalalignment='top',
        transform=ax.transAxes, fontsize=16, fontweight='bold')

# Add subtitle with key findings
subtitle = (
    f"Overall Accuracy: {metrics['accuracy']*100:.2f}% | "
    f"Macro F1: {metrics['macro_f1']:.4f} | "
    f"Weighted F1: {metrics['weighted_f1']:.4f}\n"
    f"Best Class: Normal (F1={max(f1):.2f}%) | "
    f"Improvement Area: Depresyon (F1={min(f1):.2f}%)"
)
ax.text(0.5, 0.90, subtitle,
        horizontalalignment='center', verticalalignment='top',
        transform=ax.transAxes, fontsize=10, style='italic', color='gray')

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig5_metrics_table.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# FIGURE 6: Precision-Recall Trade-off
# =============================================================================
print("[6/6] Creating precision-recall scatter plot...")

fig, ax = plt.subplots(figsize=(10, 8))

# Scatter plot
for i, cls in enumerate(CLASSES):
    ax.scatter(recall[i], precision[i], 
              s=support[i]*10,  # Size based on support
              c=[list(COLORS.values())[i]], 
              alpha=0.6, 
              edgecolors='black',
              linewidth=2,
              label=f"{CLASS_LABELS_TR[i]} (n={support[i]})")
    
    # Add class labels
    ax.annotate(CLASS_LABELS_TR[i], 
               (recall[i], precision[i]),
               xytext=(5, 5), textcoords='offset points',
               fontsize=10, fontweight='bold')

# Add diagonal line (precision = recall)
ax.plot([0, 100], [0, 100], 'k--', alpha=0.3, linewidth=1, label='P=R line')

# Add F1 iso-curves
for f1_iso in [0.5, 0.7, 0.85, 0.95]:
    recall_vals = np.linspace(1, 100, 100)
    precision_vals = (f1_iso * recall_vals) / (2 * recall_vals - f1_iso * recall_vals)
    valid_mask = (precision_vals > 0) & (precision_vals <= 100)
    ax.plot(recall_vals[valid_mask], precision_vals[valid_mask], 
           'gray', alpha=0.2, linewidth=1, linestyle=':')

# Add quadrants
ax.axhline(y=85, color='green', linestyle='--', linewidth=1, alpha=0.3)
ax.axvline(x=85, color='green', linestyle='--', linewidth=1, alpha=0.3)
ax.text(92, 92, 'Excellent\nZone', fontsize=10, ha='center', 
       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

ax.set_xlabel('Recall (%)', fontsize=12, fontweight='bold')
ax.set_ylabel('Precision (%)', fontsize=12, fontweight='bold')
ax.set_title('Precision-Recall Trade-off Analysis\n(Bubble size = class support)', 
            fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(75, 105)
ax.set_ylim(75, 105)
ax.legend(loc='lower left', fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_file = RESULTS_DIR / "academic_fig6_precision_recall_tradeoff.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: {output_file}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "="*60)
print("VISUALIZATION GENERATION COMPLETE")
print("="*60)
print(f"\nGenerated 6 academic-quality figures in: {RESULTS_DIR}")
print("\nFigures:")
print("  1. Per-Class Performance Bar Chart")
print("  2. Performance Heatmap")
print("  3. Radar Chart (Spider Plot)")
print("  4. F1-Score Comparison")
print("  5. Comprehensive Metrics Table")
print("  6. Precision-Recall Trade-off")
print("\nAll figures saved at 300 DPI for publication quality.")
print("="*60)
