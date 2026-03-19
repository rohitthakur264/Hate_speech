"""
Explainability module: SHAP token-level explanations + Faithfulness testing.

- SHAP explanations for the hate classification head
- Top-k token removal faithfulness test with confidence-drop curve
"""
import os, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer
from config import (
    DEVICE, MODEL_NAME, MAX_LENGTH,
    SHAP_NUM_SAMPLES, FAITHFULNESS_TOP_K, OUTPUT_DIR,
)

warnings.filterwarnings("ignore")


def get_prediction_fn(model, tokenizer):
    """Return a function that takes list of strings → hate probabilities."""
    model.eval()

    def predict(texts):
        probs_list = []
        for text in texts:
            encoding = tokenizer(
                text, max_length=MAX_LENGTH, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(DEVICE)
            attention_mask = encoding["attention_mask"].to(DEVICE)

            with torch.no_grad():
                hate_logits, _, _ = model(input_ids, attention_mask)
                probs = torch.softmax(hate_logits, dim=-1).cpu().numpy()[0]
            probs_list.append(probs)

        return np.array(probs_list)

    return predict


def run_shap_explanations(model, tokenizer, texts, save_dir=None):
    """Generate SHAP explanations for a list of texts."""
    try:
        import shap
    except ImportError:
        print("⚠ SHAP not installed. Skipping SHAP explanations.")
        return None

    save_dir = save_dir or OUTPUT_DIR
    predict_fn = get_prediction_fn(model, tokenizer)

    print(f"Running SHAP on {len(texts)} samples...")
    explainer = shap.Explainer(predict_fn, tokenizer, output_names=["not_hateful", "hateful"])

    shap_values = explainer(texts[:SHAP_NUM_SAMPLES])

    # Save SHAP bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    shap.plots.bar(shap_values[:, :, "hateful"], max_display=15, show=False, ax=ax)
    plt.title("SHAP Feature Importance (Hateful Class)")
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ SHAP bar plot saved → {path}")

    # Save individual text plot for first sample
    try:
        fig2, ax2 = plt.subplots(figsize=(14, 3))
        shap.plots.text(shap_values[0], display=False)
        path2 = os.path.join(save_dir, "shap_text_example.png")
        plt.savefig(path2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  ✓ SHAP text plot saved → {path2}")
    except Exception:
        pass  # text plot may fail in non-interactive mode

    return shap_values


def faithfulness_test(model, tokenizer, texts, labels, save_dir=None):
    """
    Top-k token removal faithfulness test.

    For each text:
      1. Get SHAP importances
      2. Remove top-k most important tokens
      3. Measure confidence drop
    """
    try:
        import shap
    except ImportError:
        print("⚠ SHAP not installed. Skipping faithfulness test.")
        return

    save_dir = save_dir or OUTPUT_DIR
    predict_fn = get_prediction_fn(model, tokenizer)

    n_samples = min(len(texts), SHAP_NUM_SAMPLES)
    sample_texts = texts[:n_samples]

    print(f"\nFaithfulness test on {n_samples} samples...")
    explainer = shap.Explainer(predict_fn, tokenizer, output_names=["not_hateful", "hateful"])
    shap_values = explainer(sample_texts)

    avg_drops = {k: [] for k in FAITHFULNESS_TOP_K}

    for i, text in enumerate(sample_texts):
        original_probs = predict_fn([text])[0]
        original_conf = original_probs[1]  # hateful confidence

        # Get token importances for hateful class
        vals = shap_values[i, :, "hateful"].values
        if vals is None:
            continue

        tokens = text.split()
        # Sort tokens by importance (descending)
        if len(vals) < len(tokens):
            continue

        token_importance = list(zip(range(len(tokens)), vals[:len(tokens)]))
        token_importance.sort(key=lambda x: abs(x[1]), reverse=True)

        for k in FAITHFULNESS_TOP_K:
            if k >= len(tokens):
                continue
            # Remove top-k tokens
            remove_indices = set(idx for idx, _ in token_importance[:k])
            remaining = [t for j, t in enumerate(tokens) if j not in remove_indices]
            modified_text = " ".join(remaining) if remaining else "empty"

            new_probs = predict_fn([modified_text])[0]
            new_conf = new_probs[1]
            drop = original_conf - new_conf
            avg_drops[k].append(drop)

    # Average drops
    k_values, drop_values = [], []
    for k in FAITHFULNESS_TOP_K:
        if avg_drops[k]:
            k_values.append(k)
            drop_values.append(np.mean(avg_drops[k]))

    # Plot
    if k_values:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(k_values, drop_values, "o-", color="#e74c3c", linewidth=2, markersize=8)
        ax.set_xlabel("Top-k Tokens Removed", fontsize=12)
        ax.set_ylabel("Average Confidence Drop", fontsize=12)
        ax.set_title("Faithfulness Test: Confidence Drop vs Token Removal", fontsize=13)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(save_dir, "faithfulness_curve.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  ✓ Faithfulness curve saved → {path}")
        print(f"  Confidence drops: {dict(zip(k_values, [f'{d:.4f}' for d in drop_values]))}")
