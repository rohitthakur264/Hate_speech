import torch
import os
import sys
from model import MultiTaskHateModel
from config import MODEL_SAVE_PATH

# Suppress transformers output
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

def check():
    output_file = "model_check_results.txt"
    with open(output_file, "w") as f:
        if not os.path.exists(MODEL_SAVE_PATH):
            f.write(f"Error: {MODEL_SAVE_PATH} does not exist.\n")
            return

        f.write(f"Loading state_dict from {MODEL_SAVE_PATH}...\n")
        try:
            sd = torch.load(MODEL_SAVE_PATH, map_location="cpu")
        except Exception as e:
            f.write(f"Failed to load file: {e}\n")
            return

        f.write(f"Total keys in state_dict: {len(sd)}\n")
        
        model = MultiTaskHateModel()
        model_sd = model.state_dict()
        f.write(f"Total keys in model: {len(model_sd)}\n")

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

        f.write(f"\nMissing keys ({len(missing)}):\n")
        if missing:
            for k in missing: f.write(f"  - {k}\n")

        f.write(f"\nUnexpected keys ({len(unexpected)}):\n")
        if unexpected:
            for k in unexpected: f.write(f"  - {k}\n")

        f.write(f"\nShape mismatches ({len(mismatch)}):\n")
        if mismatch:
            for k, s1, s2 in mismatch:
                f.write(f"  - {k}: model={s1}, saved={s2}\n")

        f.write("\nAttempting load_state_dict(strict=False)...\n")
        try:
            msg = model.load_state_dict(sd, strict=False)
            f.write("Success!\n")
            f.write(f"Missing keys from load_state_dict: {len(msg.missing_keys)}\n")
            f.write(f"Unexpected keys from load_state_dict: {len(msg.unexpected_keys)}\n")
        except Exception as e:
            f.write(f"Failed load_state_dict: {e}\n")

    print(f"Results written to {output_file}")

if __name__ == "__main__":
    check()
