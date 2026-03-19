import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from tqdm import tqdm
import os
import warnings

from model import MultiTaskHateModel
from dataset import get_dataloaders
from config import (
    MODEL_SAVE_PATH, DEVICE, TEST_CSV, TRAIN_CSV
)

def main():
    # Setup output directory
    VIS_DIR = "research_visualizations"
    os.makedirs(VIS_DIR, exist_ok=True)

    print("Loading model and data for visualization...")
    model = MultiTaskHateModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE), strict=False)
    model.eval()

    # Manual dataloader to avoid multiprocessing issues on Windows
    from dataset import HateSpeechDataset
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoFeatureExtractor
    from config import MODEL_NAME, AUDIO_MODEL_NAME, BATCH_SIZE

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(AUDIO_MODEL_NAME, local_files_only=True)
    test_ds = HateSpeechDataset(TEST_CSV, tokenizer, feature_extractor)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []
    all_probs = []

    print("Running inference on test set (this may take a minute)...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            audio_values = batch["audio_values"].to(DEVICE) if "audio_values" in batch else None
            labels = batch["hate_label"].to(DEVICE)
            
            hate_logits, _, _ = model(input_ids, attention_mask, audio_values)
            probs = torch.softmax(hate_logits, dim=-1)[:, 1]
            preds = torch.argmax(hate_logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Hateful', 'Hateful'], yticklabels=['Not Hateful', 'Hateful'])
    plt.title('Confusion Matrix - Hate Speech Detection')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(os.path.join(VIS_DIR, "confusion_matrix.png"), dpi=300)
    print(f"✓ Saved confusion_matrix.png")

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(VIS_DIR, "roc_curve.png"), dpi=300)
    print(f"✓ Saved roc_curve.png")

    # 3. Precision-Recall / Metrics Summary Bar Chart
    report = classification_report(all_labels, all_preds, output_dict=True)
    metrics = ['precision', 'recall', 'f1-score']
    hateful_scores = [report['1'][m] for m in metrics]
    not_hateful_scores = [report['0'][m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, hateful_scores, width, label='Hateful', color='#E63946')
    rects2 = ax.bar(x + width/2, not_hateful_scores, width, label='Not Hateful', color='#457B9D')

    ax.set_ylabel('Scores')
    ax.set_title('Performance Metrics by Class')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    plt.ylim(0, 1.1)
    plt.savefig(os.path.join(VIS_DIR, "performance_metrics.png"), dpi=300)
    print(f"✓ Saved performance_metrics.png")

    print("\nFinal Metrics (Out of 100):")
    print(f"Accuracy: {report['accuracy']*100:.2f}%")
    print(f"Hate Precision: {report['1']['precision']*100:.2f}%")
    print(f"Hate Recall: {report['1']['recall']*100:.2f}%")
    print(f"Hate F1-Score: {report['1']['f1-score']*100:.2f}%")

if __name__ == "__main__":
    main()
