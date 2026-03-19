"""
Bias & Fairness Analysis.

Computes False Positive Rate (FPR) and False Negative Rate (FNR) per target group
to identify potential biases in the hate detection model.
"""
import os
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

from config import DEVICE, TARGET_ID2LABEL, OUTPUT_DIR
from dataset import HateSpeechDataset


def compute_group_metrics(model, dataset):
    """
    Compute FPR and FNR for each target group.

    FPR = FP / (FP + TN) — false alarm rate for non-hateful per group
    FNR = FN / (FN + TP) — miss rate for hateful per group  
    """
    model.eval()

    group_stats = defaultdict(lambda: {"TP": 0, "FP": 0, "TN": 0, "FN": 0})

    for i in range(len(dataset)):
        sample = dataset[i]
        input_ids = sample["input_ids"].unsqueeze(0).to(DEVICE)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(DEVICE)
        true_label = sample["hate_label"].item()
        target_idx = sample["target_label"].item()
        group = TARGET_ID2LABEL.get(target_idx, "unknown")

        with torch.no_grad():
            hate_logits, _, _ = model(input_ids, attention_mask)
            pred_label = torch.argmax(hate_logits, dim=-1).item()

        if true_label == 1 and pred_label == 1:
            group_stats[group]["TP"] += 1
        elif true_label == 0 and pred_label == 1:
            group_stats[group]["FP"] += 1
        elif true_label == 0 and pred_label == 0:
            group_stats[group]["TN"] += 1
        elif true_label == 1 and pred_label == 0:
            group_stats[group]["FN"] += 1

    # Compute rates
    results = {}
    for group, stats in sorted(group_stats.items()):
        fp, tn = stats["FP"], stats["TN"]
        fn, tp = stats["FN"], stats["TP"]
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        results[group] = {"FPR": fpr, "FNR": fnr, "TP": tp, "FP": fp, "TN": tn, "FN": fn}

    return results


def plot_bias_analysis(results, save_dir=None):
    """Generate a grouped bar chart of FPR and FNR by target group."""
    save_dir = save_dir or OUTPUT_DIR

    groups = list(results.keys())
    if "none" in groups:
        groups.remove("none")
        groups.append("none")  # Put "none" at the end

    fprs = [results[g]["FPR"] for g in groups]
    fnrs = [results[g]["FNR"] for g in groups]

    x = np.arange(len(groups))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, fprs, width, label="FPR (False Positive Rate)",
                   color="#e74c3c", alpha=0.8)
    bars2 = ax.bar(x + width / 2, fnrs, width, label="FNR (False Negative Rate)",
                   color="#3498db", alpha=0.8)

    ax.set_xlabel("Target Group", fontsize=12)
    ax.set_ylabel("Rate", fontsize=12)
    ax.set_title("Bias Analysis: FPR and FNR by Target Group", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "bias_analysis.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Bias analysis plot saved → {path}")

    return path


def run_bias_analysis(model, test_csv_path, tokenizer=None):
    """Run full bias analysis pipeline."""
    print("\n── Bias & Fairness Analysis ──────────────────────────")
    dataset = HateSpeechDataset(test_csv_path, tokenizer)
    results = compute_group_metrics(model, dataset)

    # Print table
    print(f"\n  {'Group':<15s} {'FPR':>8s} {'FNR':>8s} {'TP':>5s} {'FP':>5s} {'TN':>5s} {'FN':>5s}")
    print(f"  {'-'*58}")
    for group, stats in results.items():
        print(f"  {group:<15s} {stats['FPR']:>8.4f} {stats['FNR']:>8.4f} "
              f"{stats['TP']:>5d} {stats['FP']:>5d} {stats['TN']:>5d} {stats['FN']:>5d}")

    plot_bias_analysis(results)
    return results
