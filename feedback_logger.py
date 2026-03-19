import os
import pandas as pd
import shutil
import datetime

# Paths
FEEDBACK_CSV = "data/feedback_dataset.csv"
FEEDBACK_AUDIO_DIR = "data/feedback_audio"

def log_feedback(text, audio_path, corrected_label):
    """
    Logs user feedback for self-learning.
    
    Args:
        text (str): The input text.
        audio_path (str): The path to the temporary audio file.
        corrected_label (str): 'Hateful' or 'Not Hateful'.
    """
    # Ensure feedback directory exists
    os.makedirs(FEEDBACK_AUDIO_DIR, exist_ok=True)
    
    # Generate unique ID for the feedback
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    feedback_id = f"fb_{timestamp}"
    
    # Process Audio if present
    new_audio_rel_path = ""
    if audio_path and os.path.exists(audio_path):
        audio_ext = os.path.splitext(audio_path)[1]
        new_audio_filename = f"{feedback_id}{audio_ext}"
        new_audio_full_path = os.path.join(FEEDBACK_AUDIO_DIR, new_audio_filename)
        
        try:
            shutil.copy(audio_path, new_audio_full_path)
            new_audio_rel_path = os.path.join("feedback_audio", new_audio_filename)
        except Exception as e:
            print(f"Error copying feedback audio: {e}")
    
    # Map label to numeric
    hate_label = 1 if corrected_label == "Hateful" else 0
    
    # Create feedback entry
    new_entry = {
        "text": text,
        "audio_path": new_audio_rel_path,
        "hate_label": hate_label,
        "timestamp": timestamp
    }
    
    # Save to CSV
    df = pd.DataFrame([new_entry])
    if os.path.exists(FEEDBACK_CSV):
        df.to_csv(FEEDBACK_CSV, mode='a', header=False, index=False)
    else:
        df.to_csv(FEEDBACK_CSV, index=False)
    
    print(f"✓ Feedback logged successfully for ID: {feedback_id}")
    return feedback_id

if __name__ == "__main__":
    # Test
    log_feedback("Test text", None, "Hateful")
