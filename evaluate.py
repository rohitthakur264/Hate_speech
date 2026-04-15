"""
Evaluation metrics for all three task heads.

- Hate:   Accuracy, Macro F1, Precision, Recall
- Target: Accuracy, Macro F1
- Span:   Entity-level F1 via seqeval
"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
)
from seqeval.metrics import f1_score as seqeval_f1
from seqeval.scheme import IOB2

from config import BIO_ID2TAG, SPAN_IGNORE_INDEX, DEVICE


def evaluate_model(model, dataloader):
    """
    Run evaluation on a dataloader and return a dict of metrics.
    """
    model.eval()

    all_hate_preds, all_hate_labels = [], []
    all_target_preds, all_target_labels = [], []
    all_span_preds, all_span_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            audio_values = batch.get("audio_values", None)
            if audio_values is not None:
                audio_values = audio_values.to(DEVICE)
            hate_labels = batch["hate_label"].to(DEVICE)
            target_labels = batch["target_label"].to(DEVICE)
            span_labels = batch["span_labels"].to(DEVICE)

            hate_logits, target_logits, span_logits = model(input_ids, attention_mask, audio_values)

            # Hate
            hate_preds = torch.argmax(hate_logits, dim=-1)
            all_hate_preds.extend(hate_preds.cpu().numpy())
            all_hate_labels.extend(hate_labels.cpu().numpy())

            # Target
            target_preds = torch.argmax(target_logits, dim=-1)
            all_target_preds.extend(target_preds.cpu().numpy())
            all_target_labels.extend(target_labels.cpu().numpy())

            # Span (convert to BIO tag sequences, filtering out IGNORE tokens)
            span_preds = torch.argmax(span_logits, dim=-1)  # (B, seq_len)
            for i in range(span_preds.size(0)):
                pred_tags = []
                true_tags = []
                for j in range(span_preds.size(1)):
                    lbl = span_labels[i, j].item()
                    if lbl == SPAN_IGNORE_INDEX:
                        continue
                    pred_tags.append(BIO_ID2TAG[span_preds[i, j].item()])
                    true_tags.append(BIO_ID2TAG[lbl])
                all_span_preds.append(pred_tags)
                all_span_labels.append(true_tags)

    # ── Compute metrics ────────────────────────────────────────────────────
    metrics = {}

    # Hate
    metrics["hate_accuracy"] = accuracy_score(all_hate_labels, all_hate_preds)
    metrics["hate_f1_macro"] = f1_score(all_hate_labels, all_hate_preds, average="macro", zero_division=0)
    metrics["hate_precision"] = precision_score(all_hate_labels, all_hate_preds, average="macro", zero_division=0)
    metrics["hate_recall"] = recall_score(all_hate_labels, all_hate_preds, average="macro", zero_division=0)

    # Target
    metrics["target_accuracy"] = accuracy_score(all_target_labels, all_target_preds)
    metrics["target_f1_macro"] = f1_score(all_target_labels, all_target_preds, average="macro", zero_division=0)

    # Span (entity-level F1)
    try:
        metrics["span_f1"] = seqeval_f1(all_span_labels, all_span_preds,
                                         mode="strict", scheme=IOB2, zero_division=0)
    except Exception:
        # Fallback: token-level
        flat_true = [t for seq in all_span_labels for t in seq]
        flat_pred = [t for seq in all_span_preds for t in seq]
        metrics["span_f1"] = f1_score(
            flat_true, flat_pred, average="macro", zero_division=0
        )

    return metrics


def print_metrics(metrics: dict, header: str = "Evaluation Metrics"):
    """Pretty-print metrics."""
    print(f"\n{'='*50}")
    print(f"  {header}")
    print(f"{'='*50}")
    for key, val in metrics.items():
        print(f"  {key:<25s}: {val:.4f}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    from config import TEST_CSV, MODEL_SAVE_PATH, MODEL_NAME
    from dataset import get_dataloaders
    from model import MultiTaskHateModel
    from transformers import AutoTokenizer
    import os

    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model not found at {MODEL_SAVE_PATH}")
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        # Use dummy train path as we only need test_loader
        _, test_loader = get_dataloaders(TEST_CSV, TEST_CSV, tokenizer)
        
        model = MultiTaskHateModel().to(DEVICE)
        state_dict = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
        
        # Check for fusion layer shape mismatch (768 from text-only vs 1536 textual+audio model)
        if "fusion_layer.0.weight" in state_dict:
            ckpt_shape = state_dict["fusion_layer.0.weight"].shape
            model_shape = model.fusion_layer[0].weight.shape
            
            if ckpt_shape != model_shape and ckpt_shape == (768, 768) and model_shape == (768, 1536):
                print("  ↳ Adapting text-only checkpoint for fusion layer (padding audio features with zeroes)...")
                new_weight = torch.zeros(model_shape, dtype=state_dict["fusion_layer.0.weight"].dtype)
                new_weight[:, :768] = state_dict["fusion_layer.0.weight"]
                state_dict["fusion_layer.0.weight"] = new_weight

        model.load_state_dict(state_dict, strict=False)
        
        metrics = evaluate_model(model, test_loader)
        print_metrics(metrics, "Final Evaluation on Synthetic Test Set")
