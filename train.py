"""
Training loop for the multi-task hate speech detection model.

- AdamW optimizer with linear warmup
- Joint loss backpropagation
- Per-epoch evaluation
- Saves best model by hate Macro-F1
"""
import os, sys, time
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer

from config import (
    DEVICE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE,
    DATA_DIR, MODEL_SAVE_PATH, MODEL_NAME,
    USE_AMP, GRADIENT_ACCUMULATION_STEPS, NUM_BIO_TAGS,
    TRAIN_CSV, TEST_CSV
)
from dataset import get_dataloaders
from model import MultiTaskHateModel
from evaluate import evaluate_model, print_metrics


def train(epochs=None, save_path=None):
    """Train the multi-task model and return the best model + metrics."""
    epochs = epochs or EPOCHS
    save_path = save_path or MODEL_SAVE_PATH

    print(f"Device: {DEVICE}")
    print(f"Epochs: {epochs}")

    # ── Data ───────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_path = TRAIN_CSV
    test_path = TEST_CSV
    train_loader, test_loader = get_dataloaders(train_path, test_path, tokenizer)
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    # ── Model ──────────────────────────────────────────────────────────────
    model = MultiTaskHateModel().to(DEVICE)
    
    # ── Class Weights ──────────────────────────────────────────────────────
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    import pandas as pd
    
    print("Computing class weights...")
    df_train = pd.read_csv(train_path)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=df_train["hate_label"].values
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    from config import LABEL_SMOOTHING
    model.hate_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    print(f"  ✓ Class weights: {class_weights.cpu().numpy()} (Label Smoothing: {LABEL_SMOOTHING})")

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    from transformers import get_linear_schedule_with_warmup
    # Correctly calculating steps considering gradient accumulation
    total_steps = (len(train_loader) // GRADIENT_ACCUMULATION_STEPS) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=int(0.1 * total_steps), 
        num_training_steps=total_steps
    )

    # Mixed Precision Scaling
    scaler = torch.cuda.amp.GradScaler() if USE_AMP else None

    best_f1 = 0.0
    best_metrics = {}

    print(f"Starting training on {DEVICE} (AMP={'Enabled' if USE_AMP else 'Disabled'})...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        start = time.time()

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)
        optimizer.zero_grad() # Move outside to handle accumulation correctly
        
        for i, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            audio_values = batch.get("audio_values", None)
            if audio_values is not None:
                audio_values = audio_values.to(DEVICE)
            hate_labels = batch["hate_label"].to(DEVICE)
            target_labels = batch["target_label"].to(DEVICE)
            span_labels = batch["span_labels"].to(DEVICE)

            # Use AMP autocast
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                hate_logits, target_logits, span_logits = model(input_ids, attention_mask, audio_values)
                loss, l_h, l_t, l_s = model.compute_loss(
                    hate_logits, target_logits, span_logits,
                    hate_labels, target_labels, span_labels,
                )
                # Normalize loss for accumulation
                loss = loss / GRADIENT_ACCUMULATION_STEPS

            # Backward pass with scaling
            if USE_AMP:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Step optimizer every N steps
            if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                if USE_AMP:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                optimizer.zero_grad()
                scheduler.step()

            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            progress.set_postfix(loss=f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.4f}")

        avg_loss = total_loss / len(train_loader)
        elapsed = time.time() - start

        # ── Evaluate ───────────────────────────────────────────────────────
        metrics = evaluate_model(model, test_loader)
        print_metrics(metrics, header=f"Epoch {epoch} (loss={avg_loss:.4f}, time={elapsed:.1f}s)")

        # Save best
        if metrics["hate_f1_macro"] > best_f1:
            best_f1 = metrics["hate_f1_macro"]
            best_metrics = metrics.copy()
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (F1={best_f1:.4f}) → {save_path}")

    print(f"\n{'='*50}")
    print(f"  Training complete. Best Hate F1: {best_f1:.4f}")
    print(f"{'='*50}\n")

    return model, best_metrics


if __name__ == "__main__":
    train()
