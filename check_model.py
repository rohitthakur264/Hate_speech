import torch
from model import MultiTaskHateModel
from config import MODEL_SAVE_PATH, DEVICE

print(f"Loading {MODEL_SAVE_PATH}...")
try:
    state_dict = torch.load(MODEL_SAVE_PATH, map_location="cpu")
    print("Keys in state_dict (first 10):", list(state_dict.keys())[:10])
    
    model = MultiTaskHateModel()
    print("Model initialized.")
    
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))
    if len(unexpected) > 0:
        print("First 5 unexpected keys:", unexpected[:5])
        
    print("Model load successful with strict=False")
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()
