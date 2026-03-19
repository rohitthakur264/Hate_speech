import torch
import os
from model import MultiTaskHateModel
from config import MODEL_SAVE_PATH

def check():
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: {MODEL_SAVE_PATH} does not exist.")
        return

    print(f"Loading state_dict from {MODEL_SAVE_PATH}...")
    try:
        sd = torch.load(MODEL_SAVE_PATH, map_location="cpu")
    except Exception as e:
        print(f"Failed to load file: {e}")
        return

    print(f"Total keys in state_dict: {len(sd)}")
    
    model = MultiTaskHateModel()
    model_sd = model.state_dict()
    print(f"Total keys in model: {len(model_sd)}")

    missing = []
    unexpected = []
    mismatch = []

    for k in model_sd.keys():
        if k not in sd:
            missing.append(k)
        else:
            if model_sd[k].shape != sd[k].shape:
                mismatch.append((k, model_sd[k].shape, sd[k].shape))

    for k in sd.keys():
        if k not in model_sd:
            unexpected.append(k)

    print(f"\nMissing keys ({len(missing)}):")
    if missing:
        for k in missing[:10]: print(f"  - {k}")
        if len(missing) > 10: print("  ...")

    print(f"\nUnexpected keys ({len(unexpected)}):")
    if unexpected:
        for k in unexpected[:10]: print(f"  - {k}")
        if len(unexpected) > 10: print("  ...")

    print(f"\nShape mismatches ({len(mismatch)}):")
    if mismatch:
        for k, s1, s2 in mismatch:
            print(f"  - {k}: model={s1}, saved={s2}")

    print("\nAttempting load_state_dict(strict=False)...")
    try:
        msg = model.load_state_dict(sd, strict=False)
        print("Success!")
        print(f"Missing: {len(msg.missing_keys)}")
        print(f"Unexpected: {len(msg.unexpected_keys)}")
    except Exception as e:
        print(f"Failed load_state_dict: {e}")

if __name__ == "__main__":
    check()
