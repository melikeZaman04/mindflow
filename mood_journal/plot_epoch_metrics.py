import json
import matplotlib.pyplot as plt

with open("c:/Users/zaman/OneDrive/Desktop/2209-B/results/epoch_history.json", "r", encoding="utf-8") as f:
    history = json.load(f)

# Epoch, train_loss, val_loss, val_macro_f1, val_macro_recall, val_macro_auc
epochs = []
train_loss = []
val_loss = []
val_macro_f1 = []
val_macro_recall = []
val_macro_auc = []

for rec in history:
    if rec["epoch"] is not None:
        epochs.append(rec["epoch"])
        train_loss.append(rec["train_loss"])
        val_loss.append(rec["val_loss"])
        val_macro_f1.append(rec["val_macro_f1"])
        val_macro_recall.append(rec["val_macro_recall"])
        val_macro_auc.append(rec["val_macro_auc"])

plt.figure(figsize=(12, 6))
plt.plot(epochs, train_loss, label="Train Loss", marker="o")
plt.plot(epochs, val_loss, label="Val Loss", marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(epochs, val_macro_f1, label="Val Macro F1", marker="o")
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.title("Validation Macro F1 vs Epoch")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(epochs, val_macro_recall, label="Val Macro Recall", marker="o")
plt.xlabel("Epoch")
plt.ylabel("Macro Recall")
plt.title("Validation Macro Recall vs Epoch")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(epochs, val_macro_auc, label="Val Macro AUC", marker="o")
plt.xlabel("Epoch")
plt.ylabel("Macro AUC")
plt.title("Validation Macro AUC vs Epoch")
plt.legend()
plt.grid(True)
plt.show()
