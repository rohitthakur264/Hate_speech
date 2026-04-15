import torch
import argparse
from transformers import AutoTokenizer

from config import (
    MODEL_NAME, MAX_LENGTH, DEVICE, MODEL_SAVE_PATH,
    TARGET_ID2LABEL, BIO_ID2TAG, HATE_LABELS
)
from model import MultiTaskHateModel


def predict(text):
    print(f"Loading model and tokenizer... ({MODEL_NAME})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = MultiTaskHateModel()
    
    # Load model weights
    try:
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
        print("Model weights loaded successfully.")
    except FileNotFoundError:
        print(f"\nError: Model weights not found at {MODEL_SAVE_PATH}.")
        print("Please train the model first by running train.py or run_all.py.\n")
        return

    model.to(DEVICE)
    model.eval()

    encoding = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        hate_logits, target_logits, span_logits = model(input_ids, attention_mask)

    # Hate prediction with threshold
    hate_probs = torch.softmax(hate_logits, dim=-1)
    hate_prob_hateful = hate_probs[0][1].item()
    
    threshold = 0.50
    if hate_prob_hateful > threshold:
        hate_pred = 1
    else:
        hate_pred = 0
        
    hate_label = HATE_LABELS[hate_pred]

    # Target prediction
    target_pred = torch.argmax(target_logits, dim=-1).item()
    target_label = TARGET_ID2LABEL[target_pred]

    # Span prediction
    span_preds = torch.argmax(span_logits, dim=-1).squeeze(0).cpu().numpy()
    
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
    spans = []
    
    for i, tag_id in enumerate(span_preds):
        tag = BIO_ID2TAG[tag_id]
        if tag != "O":
            # Avoid showing special tokens like <s>, </s>, <pad> if any were predicted
            if tokens[i] not in tokenizer.all_special_tokens:
                # remove the subword prefix typical in sentencepiece
                token_clean = tokens[i].replace(" ", "") if tokens[i].startswith(" ") else tokens[i]
                if token_clean.strip():
                    spans.append((token_clean, tag))

    print("\n" + "="*50)
    print("  Prediction Results")
    print("="*50)
    print(f"Input Text   : {text}")
    print(f"Raw Prob.    : {hate_prob_hateful:.4f}")
    print(f"Hate Class   : {hate_label}")
    print(f"Target Type  : {target_label}")
    
    if spans:
        print(f"Toxic Spans  : {spans}")
    else:
        print(f"Toxic Spans  : None detected")
    print("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Hate Speech Detection CLI")
    parser.add_argument("--text", type=str, help="Single text snippet to classify")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive prediction loop")
    
    args = parser.parse_args()
    
    if args.interactive:
        print("="*50)
        print(" Interactive Hate Speech Detection")
        print(" Type 'exit' or 'quit' to stop.")
        print("="*50)
        
        while True:
            try:
                user_input = input("\nEnter text >> ")
                if user_input.strip().lower() in ['exit', 'quit']:
                    break
                if user_input.strip():
                    predict(user_input)
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error during prediction: {e}")
                
    elif args.text:
        predict(args.text)
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
