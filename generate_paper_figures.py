# -*- coding: utf-8 -*-
"""
generate_paper_figures.py
Generates all research paper figures from the REAL trained model + test data.
Saves to figures/ directory.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    classification_report, accuracy_score, f1_score,
    precision_score, recall_score
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from collections import defaultdict

# ── project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DEVICE, MODEL_SAVE_PATH, TEST_CSV, MODEL_NAME,
    MAX_LENGTH, TARGET_ID2LABEL, HATE_LABELS,
    BIO_ID2TAG, SPAN_IGNORE_INDEX, NUM_BIO_TAGS
)
from model import MultiTaskHateModel
from dataset import HateSpeechDataset

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

PALETTE = {
    "blue":   "#2563EB",
    "teal":   "#0D9488",
    "red":    "#E63946",
    "amber":  "#F59E0B",
    "grey":   "#6B7280",
    "navy":   "#1E3A5F",
    "light":  "#F1F5F9",
}

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")

print("=" * 60)
print("  GENERATING REAL PROJECT FIGURES")
print("=" * 60)

# ── Load model ────────────────────────────────────────────────────────────────
print("\n[1/6] Loading model...")
if not os.path.exists(MODEL_SAVE_PATH):
    print(f"ERROR: Model not found at {MODEL_SAVE_PATH}"); sys.exit(1)

model = MultiTaskHateModel().to(DEVICE)
state_dict = torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=False)

# Fix fusion-layer shape mismatch (text-only ckpt vs audio+text model)
key = "fusion_layer.0.weight"
if key in state_dict:
    ckpt_shape  = state_dict[key].shape
    model_shape = model.fusion_layer[0].weight.shape
    if ckpt_shape != model_shape and ckpt_shape == (768, 768) and model_shape == (768, 1536):
        print("  → Adapting text-only checkpoint (padding audio features)...")
        new_w = torch.zeros(model_shape, dtype=state_dict[key].dtype)
        new_w[:, :768] = state_dict[key]
        state_dict[key] = new_w

model.load_state_dict(state_dict, strict=False)
model.eval()
print("  [OK] Model loaded")

# ── Load test data ────────────────────────────────────────────────────────────
print("\n[2/6] Loading test data...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
test_ds   = HateSpeechDataset(TEST_CSV, tokenizer)
loader    = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

all_hate_preds, all_hate_labels, all_hate_probs = [], [], []
all_target_preds, all_target_labels = [], []
all_span_preds,   all_span_labels   = [], []

print("  Running inference on test set...")
with torch.no_grad():
    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        hate_labels    = batch["hate_label"].to(DEVICE)
        target_labels  = batch["target_label"].to(DEVICE)
        span_labels    = batch["span_labels"].to(DEVICE)

        hate_logits, target_logits, span_logits = model(input_ids, attention_mask)

        probs = torch.softmax(hate_logits, dim=-1)[:, 1]
        hate_preds   = torch.argmax(hate_logits, dim=-1)
        target_preds = torch.argmax(target_logits, dim=-1)

        all_hate_preds.extend(hate_preds.cpu().numpy())
        all_hate_labels.extend(hate_labels.cpu().numpy())
        all_hate_probs.extend(probs.cpu().numpy())

        all_target_preds.extend(target_preds.cpu().numpy())
        all_target_labels.extend(target_labels.cpu().numpy())

        # Span tags
        span_preds_batch = torch.argmax(span_logits, dim=-1)
        for i in range(span_preds_batch.size(0)):
            pred_tags, true_tags = [], []
            for j in range(span_preds_batch.size(1)):
                lbl = span_labels[i, j].item()
                if lbl == SPAN_IGNORE_INDEX:
                    continue
                pred_tags.append(BIO_ID2TAG[span_preds_batch[i, j].item()])
                true_tags.append(BIO_ID2TAG[lbl])
            all_span_preds.append(pred_tags)
            all_span_labels.append(true_tags)

print("  [OK] Inference complete")

# ── (A) Confusion Matrix ──────────────────────────────────────────────────────
print("\n[3/6] Figure 1: Confusion Matrix...")
cm = confusion_matrix(all_hate_labels, all_hate_preds)
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=["Not Hateful", "Hateful"],
    yticklabels=["Not Hateful", "Hateful"],
    linewidths=0.5, linecolor="#CBD5E1",
    annot_kws={"size": 16, "weight": "bold"}
)
ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
ax.set_ylabel("True Label", fontsize=13, labelpad=10)
ax.set_title("Confusion Matrix — Hate Speech Detection\n(Test Set, Real Model Output)", fontsize=13, fontweight="bold", pad=14)
ax.tick_params(labelsize=12)
plt.tight_layout()
path = os.path.join(OUT, "confusion_matrix.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  [OK] Saved {path}")

# ── (B) ROC Curve ─────────────────────────────────────────────────────────────
print("\n[4/6] Figure 2: ROC Curve...")
fpr_arr, tpr_arr, _ = roc_curve(all_hate_labels, all_hate_probs)
roc_auc = auc(fpr_arr, tpr_arr)

fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.plot(fpr_arr, tpr_arr, color=PALETTE["red"], lw=2.5,
        label=f"ROC Curve (AUC = {roc_auc:.3f})")
ax.fill_between(fpr_arr, tpr_arr, alpha=0.08, color=PALETTE["red"])
ax.plot([0, 1], [0, 1], "--", color=PALETTE["grey"], lw=1.5, label="Random Baseline")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=13)
ax.set_ylabel("True Positive Rate", fontsize=13)
ax.set_title("Receiver Operating Characteristic (ROC)\nReal Model — Binary Hate Classification", fontsize=13, fontweight="bold", pad=14)
ax.legend(loc="lower right", fontsize=11)
clean_axes(ax)
plt.tight_layout()
path = os.path.join(OUT, "roc_curve.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  [OK] Saved {path}")

# ── (C) Performance Metrics Bar Chart ────────────────────────────────────────
print("\n[5/6] Figure 3: Performance Metrics...")
report = classification_report(all_hate_labels, all_hate_preds, output_dict=True, zero_division=0)
metrics = ["Precision", "Recall", "F1-Score"]
hateful_scores     = [report["1"]["precision"], report["1"]["recall"], report["1"]["f1-score"]]
not_hateful_scores = [report["0"]["precision"], report["0"]["recall"], report["0"]["f1-score"]]
acc = accuracy_score(all_hate_labels, all_hate_preds)

x, w = np.arange(len(metrics)), 0.32
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor("white")
b1 = ax.bar(x - w/2, hateful_scores,     w, label="Hateful",     color=PALETTE["red"],  alpha=0.87)
b2 = ax.bar(x + w/2, not_hateful_scores, w, label="Not Hateful", color=PALETTE["blue"], alpha=0.87)

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., h + 0.012, f"{h:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_ylabel("Score", fontsize=13)
ax.set_title(f"Classification Performance by Class\n(Real Model — Overall Accuracy: {acc:.3f})", fontsize=13, fontweight="bold", pad=14)
ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=11, framealpha=0.9)
clean_axes(ax)
plt.tight_layout()
path = os.path.join(OUT, "performance_metrics.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  [OK] Saved {path}")

# ── (D) Bias Analysis - FPR / FNR per target group ───────────────────────────
print("\n[6/6] Figure 4: Bias Analysis by Target Group...")
group_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "TN": 0, "FN": 0})
for pred, label, t_idx in zip(all_hate_preds, all_hate_labels, all_target_labels):
    group = TARGET_ID2LABEL.get(int(t_idx), "unknown")
    if label == 1 and pred == 1:   group_stats[group]["TP"] += 1
    elif label == 0 and pred == 1: group_stats[group]["FP"] += 1
    elif label == 0 and pred == 0: group_stats[group]["TN"] += 1
    elif label == 1 and pred == 0: group_stats[group]["FN"] += 1

groups_list, fpr_list, fnr_list = [], [], []
for g, s in sorted(group_stats.items()):
    fpr_val = s["FP"] / (s["FP"] + s["TN"]) if (s["FP"] + s["TN"]) > 0 else 0
    fnr_val = s["FN"] / (s["FN"] + s["TP"]) if (s["FN"] + s["TP"]) > 0 else 0
    groups_list.append(g); fpr_list.append(fpr_val); fnr_list.append(fnr_val)

x2, w2 = np.arange(len(groups_list)), 0.32
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("white")
b3 = ax.bar(x2 - w2/2, fpr_list, w2, label="FPR (False Positive Rate)", color=PALETTE["red"],  alpha=0.87)
b4 = ax.bar(x2 + w2/2, fnr_list, w2, label="FNR (False Negative Rate)", color=PALETTE["blue"], alpha=0.87)

for bar in list(b3) + list(b4):
    h = bar.get_height()
    if h > 0.005:
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.005, f"{h:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xlabel("Target Group", fontsize=13)
ax.set_ylabel("Rate", fontsize=13)
ax.set_title("Bias Analysis: FPR & FNR per Target Group\n(Fairness Evaluation — Real Model)", fontsize=13, fontweight="bold", pad=14)
ax.set_xticks(x2); ax.set_xticklabels(groups_list, fontsize=11, rotation=15, ha="right")
ax.set_ylim(0, max(fpr_list + fnr_list) * 1.4 + 0.05)
ax.legend(fontsize=11, framealpha=0.9)
clean_axes(ax)
plt.tight_layout()
path = os.path.join(OUT, "bias_analysis.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  [OK] Saved {path}")

# ── Print final metrics summary ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("  REAL MODEL METRICS SUMMARY")
print("=" * 60)
print(f"  Accuracy          : {acc:.4f}")
print(f"  Hate F1 (macro)   : {f1_score(all_hate_labels, all_hate_preds, average='macro', zero_division=0):.4f}")
print(f"  Hate Precision    : {precision_score(all_hate_labels, all_hate_preds, average='macro', zero_division=0):.4f}")
print(f"  Hate Recall       : {recall_score(all_hate_labels, all_hate_preds, average='macro', zero_division=0):.4f}")
print(f"  ROC AUC           : {roc_auc:.4f}")
print("=" * 60)
print(f"\n  All figures saved to: figures/")
