"""
Ablation Study: systematically remove task heads to measure contribution.

Variants:
  1. Hate head only (no target, no span loss)
  2. Hate + Target (no span loss)
  3. Hate + Span (no target loss)
  4. Full model (all 3 heads)
"""
import os, time
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer

from config import (
    DEVICE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MODEL_NAME,
    DATA_DIR, OUTPUT_DIR, LAMBDA_TARGET, LAMBDA_SPAN,
    NUM_BIO_TAGS, SPAN_IGNORE_INDEX,
)
from dataset import get_dataloaders
from model import MultiTaskHateModel
from evaluate import evaluate_model


ABLATION_VARIANTS = [
    {"name": "Hate Only",         "use_target": False, "use_span": False},
    {"name": "Hate + Target",     "use_target": True,  "use_span": False},
    {"name": "Hate + Span",       "use_target": False, "use_span": True},
    {"name": "Full (All Heads)",  "use_target": True,  "use_span": True},
]


def compute_ablation_loss(model, hate_logits, target_logits, span_logits,
                           hate_labels, target_labels, span_labels,
                           use_target=True, use_span=True):
    """Compute loss with optional head removal."""
    loss_hate = nn.CrossEntropyLoss()(hate_logits, hate_labels)
    total = loss_hate

    if use_target:
        loss_target = nn.CrossEntropyLoss()(target_logits, target_labels)
        total = total + LAMBDA_TARGET * loss_target

    if use_span:
        loss_span = nn.CrossEntropyLoss(ignore_index=SPAN_IGNORE_INDEX)(
            span_logits.view(-1, NUM_BIO_TAGS), span_labels.view(-1)
        )
        total = total + LAMBDA_SPAN * loss_span

    return total


def train_variant(variant, train_loader, test_loader, epochs=None):
    """Train a single ablation variant."""
    epochs = epochs or max(EPOCHS, 3)
    name = variant["name"]
    print(f"\n{'─'*50}")
    print(f"  Ablation: {name}")
    print(f"{'─'*50}")

    model = MultiTaskHateModel().to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_f1 = 0.0
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"  [{name}] Epoch {epoch}", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            hate_labels = batch["hate_label"].to(DEVICE)
            target_labels = batch["target_label"].to(DEVICE)
            span_labels = batch["span_labels"].to(DEVICE)

            optimizer.zero_grad()
            hate_logits, target_logits, span_logits = model(input_ids, attention_mask)
            loss = compute_ablation_loss(
                model, hate_logits, target_logits, span_logits,
                hate_labels, target_labels, span_labels,
                use_target=variant["use_target"], use_span=variant["use_span"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        metrics = evaluate_model(model, test_loader)
        if metrics["hate_f1_macro"] > best_f1:
            best_f1 = metrics["hate_f1_macro"]
            best_metrics = metrics.copy()

    print(f"  Best F1: {best_f1:.4f}")
    return best_metrics


def run_ablation_study(epochs=None):
    """Run the full ablation study across all variants."""
    print("\n" + "=" * 60)
    print("  ABLATION STUDY")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    train_loader, test_loader = get_dataloaders(train_path, test_path, tokenizer)

    results = {}
    for variant in ABLATION_VARIANTS:
        metrics = train_variant(variant, train_loader, test_loader, epochs=epochs)
        results[variant["name"]] = metrics

    # Print comparison table
    print(f"\n{'='*80}")
    print(f"  ABLATION RESULTS COMPARISON")
    print(f"{'='*80}")
    print(f"  {'Variant':<20s} {'Hate Acc':>10s} {'Hate F1':>10s} {'Target F1':>10s} {'Span F1':>10s}")
    print(f"  {'-'*62}")
    for name, m in results.items():
        print(f"  {name:<20s} {m.get('hate_accuracy',0):>10.4f} {m.get('hate_f1_macro',0):>10.4f} "
              f"{m.get('target_f1_macro',0):>10.4f} {m.get('span_f1',0):>10.4f}")
    print(f"{'='*80}\n")

    return results


if __name__ == "__main__":
    run_ablation_study()
