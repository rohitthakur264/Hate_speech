"""
Master script: runs the entire hate speech detection pipeline end-to-end.

Phases:
  1. Create synthetic dataset
  2. Train multi-task model
  3. Evaluate model
  4. SHAP explainability
  5. Faithfulness test
  6. Bias analysis
  7. Ablation study
  8. Baseline comparison
"""
import os, sys, time
import torch
import pandas as pd
from transformers import AutoTokenizer

from config import DEVICE, DATA_DIR, OUTPUT_DIR, MODEL_SAVE_PATH, MODEL_NAME


def main():
    start = time.time()

    print("╔" + "═" * 58 + "╗")
    print("║  Multi-Task Hate Speech Detection — Full Pipeline       ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Device: {str(DEVICE):<48s} ║")
    print("╚" + "═" * 58 + "╝\n")

    # ── Phase 1: Dataset ───────────────────────────────────────────────────
    print("\n▶ Phase 1: Creating synthetic dataset...")
    from create_dataset import create_dataset
    create_dataset()

    # ── Phase 2: Training ──────────────────────────────────────────────────
    print("\n▶ Phase 2: Training multi-task model...")
    from train import train
    model, train_metrics = train()

    # ── Phase 3: Final Evaluation ──────────────────────────────────────────
    print("\n▶ Phase 3: Final evaluation...")
    from evaluate import evaluate_model, print_metrics
    from dataset import get_dataloaders
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Reload best model
    from model import MultiTaskHateModel
    model = MultiTaskHateModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    _, test_loader = get_dataloaders(train_path, test_path, tokenizer)
    final_metrics = evaluate_model(model, test_loader)
    print_metrics(final_metrics, header="Final Model Evaluation")

    # ── Phase 4 & 5: Explainability + Faithfulness ─────────────────────────
    print("\n▶ Phase 4: SHAP explanations...")
    from explain import run_shap_explanations, faithfulness_test
    test_df = pd.read_csv(test_path)
    test_texts = test_df["text"].tolist()
    test_labels = test_df["hate_label"].tolist()

    run_shap_explanations(model, tokenizer, test_texts)

    print("\n▶ Phase 5: Faithfulness test...")
    faithfulness_test(model, tokenizer, test_texts, test_labels)

    # ── Phase 6: Bias Analysis ─────────────────────────────────────────────
    print("\n▶ Phase 6: Bias & fairness analysis...")
    from bias_analysis import run_bias_analysis
    run_bias_analysis(model, test_path, tokenizer)

    # ── Phase 7: Ablation Study ────────────────────────────────────────────
    print("\n▶ Phase 7: Ablation study...")
    from ablation import run_ablation_study
    run_ablation_study(epochs=3)

    # ── Phase 8: Baseline Comparison ───────────────────────────────────────
    print("\n▶ Phase 8: Baseline comparison...")
    from baseline import run_baseline
    baseline_metrics = run_baseline()

    # ── Summary ────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON: Multi-Task XLM-R vs Baseline")
    print("=" * 60)
    print(f"  {'Model':<30s} {'Accuracy':>12s} {'Macro F1':>12s}")
    print(f"  {'-'*55}")
    print(f"  {'Multi-Task XLM-R':<30s} {final_metrics['hate_accuracy']:>12.4f} {final_metrics['hate_f1_macro']:>12.4f}")
    print(f"  {'TF-IDF + LR (Baseline)':<30s} {baseline_metrics['baseline_accuracy']:>12.4f} {baseline_metrics['baseline_f1_macro']:>12.4f}")
    print(f"\n  Total pipeline time: {elapsed:.1f}s")
    print("=" * 60)

    # Save summary
    summary_path = os.path.join(OUTPUT_DIR, "results_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Multi-Task Hate Speech Detection — Results Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("Final Model Metrics:\n")
        for k, v in final_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write(f"\nBaseline Metrics:\n")
        for k, v in baseline_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write(f"\nTotal pipeline time: {elapsed:.1f}s\n")
    print(f"\n  ✓ Results summary saved → {summary_path}")


if __name__ == "__main__":
    main()
