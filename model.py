"""
Multi-Task Hate Speech Detection Model.

Architecture:
    XLM-RoBERTa (text encoder) + Wav2Vec2 (audio encoder, frozen)
        ├─ Fusion Layer (text + audio → fused)
        ├─ [CLS] → Hate Head (binary)
        ├─ [CLS] → Target Head (multi-class)
        └─ [all]  → Span Head (token BIO)
"""
import torch
import torch.nn as nn
from transformers import AutoModel

from config import (
    MODEL_NAME, DROPOUT,
    NUM_HATE_LABELS, NUM_TARGET_LABELS, NUM_BIO_TAGS,
    LAMBDA_TARGET, LAMBDA_SPAN, SPAN_IGNORE_INDEX,
    AUDIO_MODEL_NAME,
)


class MultiTaskHateModel(nn.Module):
    """Multi-task XLM-RoBERTa + Wav2Vec2 model for hate detection."""

    def __init__(self):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(MODEL_NAME)
        text_hidden_size = self.text_encoder.config.hidden_size  # 768

        try:
            self.audio_encoder = AutoModel.from_pretrained(AUDIO_MODEL_NAME)
            audio_hidden_size = self.audio_encoder.config.hidden_size  # 768
            
            # FIX 4: Freeze audio encoder — no audio training data exists
            # This prevents the untrained audio branch from adding noise
            for param in self.audio_encoder.parameters():
                param.requires_grad = False
            print("  ✓ Audio encoder loaded and FROZEN (no audio training data)")
            
        except Exception as e:
            print(f"Warning: could not load audio encoder. Error: {e}")
            self.audio_encoder = None
            audio_hidden_size = 0
            
        combined_hidden_size = text_hidden_size + (audio_hidden_size if self.audio_encoder else 0)
        
        # Fusion Layer: project combined (1536) → text_hidden_size (768)
        self.fusion_layer = nn.Sequential(
            nn.Linear(combined_hidden_size, text_hidden_size),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(text_hidden_size, text_hidden_size),
            nn.LayerNorm(text_hidden_size)
        )

        # Task heads
        self.hate_head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(text_hidden_size, NUM_HATE_LABELS),
        )
        self.target_head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(text_hidden_size, NUM_TARGET_LABELS),
        )
        self.span_head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(text_hidden_size, NUM_BIO_TAGS),
        )

        # Loss functions
        self.hate_loss_fn = nn.CrossEntropyLoss()
        self.target_loss_fn = nn.CrossEntropyLoss()
        self.span_loss_fn = nn.CrossEntropyLoss(ignore_index=SPAN_IGNORE_INDEX)

    def forward(self, input_ids, attention_mask, audio_values=None):
        """
        Returns:
            hate_logits:   (B, 2)
            target_logits: (B, N_target)
            span_logits:   (B, seq_len, 3)
        """
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (B, seq_len, 768)
        cls_output = sequence_output[:, 0, :]         # (B, 768)

        if self.audio_encoder is not None:
            if audio_values is not None:
                with torch.no_grad():  # Audio encoder is frozen
                    audio_outputs = self.audio_encoder(audio_values)
                audio_embedding = audio_outputs.last_hidden_state.mean(dim=1)  # (B, 768)
            else:
                batch_size = cls_output.size(0)
                audio_embedding = torch.zeros(batch_size, self.audio_encoder.config.hidden_size).to(cls_output.device)
            
            combined_output = torch.cat((cls_output, audio_embedding), dim=1)  # (B, 1536)
        else:
            combined_output = cls_output

        # Fusion
        fused_output = self.fusion_layer(combined_output)

        hate_logits = self.hate_head(fused_output)       # (B, 2)
        target_logits = self.target_head(fused_output)   # (B, N_target)
        span_logits = self.span_head(sequence_output)    # (B, seq_len, 3)

        return hate_logits, target_logits, span_logits

    def compute_loss(self, hate_logits, target_logits, span_logits,
                     hate_labels, target_labels, span_labels):
        """Joint multi-task loss: L = L_hate + λ₁·L_target + λ₂·L_span."""
        loss_hate = self.hate_loss_fn(hate_logits, hate_labels)
        loss_target = self.target_loss_fn(target_logits, target_labels)
        loss_span = self.span_loss_fn(
            span_logits.view(-1, NUM_BIO_TAGS), span_labels.view(-1)
        )
        total_loss = loss_hate + LAMBDA_TARGET * loss_target + LAMBDA_SPAN * loss_span
        return total_loss, loss_hate, loss_target, loss_span
