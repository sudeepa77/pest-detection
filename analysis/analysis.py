# analysis.py — Run each block or paste all together

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, os

os.makedirs("plots", exist_ok=True)

# ── Load training history ────────────────────────────────
df = pd.read_csv("data/training_history.csv")
print(df.columns.tolist())
print(df.head())

# ── Plot ─────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(df['epoch'], df['accuracy'],     'b-o', label='Train Accuracy', markersize=3)
ax1.plot(df['epoch'], df['val_accuracy'], 'r-o', label='Val Accuracy',   markersize=3)
ax1.set_title('Model Accuracy over Epochs', fontsize=13, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(df['epoch'], df['loss'],     'b-o', label='Train Loss', markersize=3)
ax2.plot(df['epoch'], df['val_loss'], 'r-o', label='Val Loss',   markersize=3)
ax2.set_title('Model Loss over Epochs', fontsize=13, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('MobileNetV2 — Pest Detection Training', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("plots/training_curves.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ training_curves.png saved")

# ── Load confusion matrix ────────────────────────────────
cm_df = pd.read_csv("data/confusion_matrix.csv", index_col=0)
class_names = cm_df.columns.tolist()

# ── Plot ─────────────────────────────────────────────────
plt.figure(figsize=(13, 10))
sns.heatmap(
    cm_df,
    annot=True,
    fmt='d',
    cmap='Blues',
    linewidths=0.5,
    annot_kws={"size": 9}
)
plt.title('Confusion Matrix — Pest Detection', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Predicted Label', fontsize=11)
plt.ylabel('True Label', fontsize=11)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ confusion_matrix.png saved")

# ── Load per-class accuracy ──────────────────────────────
acc_df = pd.read_csv("data/per_class_accuracy.csv")
acc_df = acc_df.sort_values('accuracy', ascending=False)

# ── Plot ─────────────────────────────────────────────────
plt.figure(figsize=(13, 6))
colors = ['#2ecc71' if a >= 0.9 else '#f39c12' if a >= 0.75 else '#e74c3c'
          for a in acc_df['accuracy']]
bars = plt.bar(acc_df['class'], acc_df['accuracy'] * 100,
               color=colors, edgecolor='black', linewidth=0.7)

mean_acc = acc_df['accuracy'].mean() * 100
plt.axhline(y=mean_acc, color='navy', linestyle='--', linewidth=1.5,
            label=f'Mean Accuracy: {mean_acc:.1f}%')

for bar, acc in zip(bars, acc_df['accuracy']):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.5,
             f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=8.5)

plt.title('Per-Class Accuracy — Pest Detection', fontsize=14, fontweight='bold')
plt.xlabel('Pest Class', fontsize=11)
plt.ylabel('Accuracy (%)', fontsize=11)
plt.ylim(0, 110)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.legend()
plt.tight_layout()
plt.savefig("plots/per_class_accuracy.png", dpi=150, bbox_inches='tight')
plt.show()
# Color legend: Green ≥90%, Orange ≥75%, Red <75%
print("✅ per_class_accuracy.png saved")

# ── Load classification report ───────────────────────────
cr_df = pd.read_csv("data/classification_report.csv", index_col=0)

# Keep only class rows (drop accuracy/macro/weighted rows)
class_metrics = cr_df.loc[class_names, ['precision', 'recall', 'f1-score']]

# ── Plot ─────────────────────────────────────────────────
x     = np.arange(len(class_names))
width = 0.25

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - width, class_metrics['precision'], width, label='Precision', color='#3498db', edgecolor='black', linewidth=0.5)
ax.bar(x,         class_metrics['recall'],    width, label='Recall',    color='#2ecc71', edgecolor='black', linewidth=0.5)
ax.bar(x + width, class_metrics['f1-score'],  width, label='F1-Score',  color='#e74c3c', edgecolor='black', linewidth=0.5)

ax.set_xlabel('Pest Class', fontsize=11)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Precision, Recall & F1-Score per Class', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("plots/precision_recall_f1.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ precision_recall_f1.png saved")

# ── Load predictions ─────────────────────────────────────
pred_df = pd.read_csv("data/predictions.csv")

# ── Plot ─────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Overall confidence histogram
ax1.hist(pred_df['confidence'], bins=30, color='#3498db',
         edgecolor='black', linewidth=0.5)
ax1.set_title('Prediction Confidence Distribution', fontsize=12, fontweight='bold')
ax1.set_xlabel('Confidence Score')
ax1.set_ylabel('Number of Images')
ax1.axvline(pred_df['confidence'].mean(), color='red', linestyle='--',
            label=f"Mean: {pred_df['confidence'].mean():.2f}")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Confidence split: correct vs wrong predictions
correct   = pred_df[pred_df['correct'] == True]['confidence']
incorrect = pred_df[pred_df['correct'] == False]['confidence']

ax2.hist(correct,   bins=25, alpha=0.7, color='#2ecc71',
         label=f'Correct ({len(correct)})',   edgecolor='black', linewidth=0.4)
ax2.hist(incorrect, bins=25, alpha=0.7, color='#e74c3c',
         label=f'Incorrect ({len(incorrect)})', edgecolor='black', linewidth=0.4)
ax2.set_title('Confidence: Correct vs Incorrect', fontsize=12, fontweight='bold')
ax2.set_xlabel('Confidence Score')
ax2.set_ylabel('Number of Images')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plots/confidence_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ confidence_distribution.png saved")

# ── Count samples per class from predictions ─────────────
class_counts = pred_df['true_label'].value_counts().reset_index()
class_counts.columns = ['class', 'count']

# ── Plot ─────────────────────────────────────────────────
plt.figure(figsize=(12, 5))
bars = plt.bar(class_counts['class'], class_counts['count'],
               color='#9b59b6', edgecolor='black', linewidth=0.6)
for bar, count in zip(bars, class_counts['count']):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.5,
             str(count), ha='center', va='bottom', fontsize=8.5)

plt.title('Validation Sample Count per Pest Class', fontsize=13, fontweight='bold')
plt.xlabel('Pest Class')
plt.ylabel('Number of Images')
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.tight_layout()
plt.savefig("plots/class_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ class_distribution.png saved")


# ── Final Summary ─────────────────────────────────────────
print("\n" + "="*50)
print("   PEST DETECTION MODEL — FINAL RESULTS")
print("="*50)

df = pd.read_csv("data/training_history.csv")
print(f"  Best Val Accuracy : {df['val_accuracy'].max()*100:.2f}%")
print(f"  Best Val Loss     : {df['val_loss'].min():.4f}")
print(f"  Total Epochs Run  : {len(df)}")

acc_df = pd.read_csv("data/per_class_accuracy.csv")
print(f"\n  Per-Class Accuracy:")
for _, row in acc_df.iterrows():
    bar = "█" * int(row['accuracy'] * 20)
    print(f"    {row['class']:<18} {bar:<20} {row['accuracy']*100:.1f}%")

pred_df = pd.read_csv("data/predictions.csv")
overall = pred_df['correct'].mean() * 100
print(f"\n  Overall Accuracy  : {overall:.2f}%")
print("="*50)