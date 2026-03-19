import pandas as pd
import os
import json

def refine():
    train_path = r"c:\Users\Rohit\Downloads\hate_speech_detection\data\synthetic_train.csv"
    feedback_path = r"c:\Users\Rohit\Downloads\hate_speech_detection\data\feedback_dataset.csv"
    
    if not os.path.exists(feedback_path):
        print("No feedback found.")
        return

    df_train = pd.read_csv(train_path)
    df_fb = pd.read_csv(feedback_path)
    
    print(f"Original train size: {len(df_train)}")
    print(f"Feedback size: {len(df_fb)}")

    # Prepare feedback to match train columns
    # Fields: text, hate_label, target_type, toxic_spans, language, audio_path
    new_rows = []
    for _, row in df_fb.iterrows():
        new_rows.append({
            "text": row["text"],
            "hate_label": row["hate_label"],
            "target_type": "other" if row["hate_label"] == 1 else "none",
            "toxic_spans": "[]", # Could be improved with keyword matching
            "language": 3, # Default English/Multilingual
            "audio_path": row["audio_path"] if pd.notna(row["audio_path"]) else ""
        })
    
    df_new = pd.DataFrame(new_rows)
    # Append feedback multiple times to give it more weight
    df_refined = pd.concat([df_train] + [df_new]*5, ignore_index=True)
    
    df_refined.to_csv(train_path, index=False)
    print(f"Refined train size: {len(df_refined)}")

if __name__ == "__main__":
    refine()
