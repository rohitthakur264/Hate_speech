import os
import pandas as pd
import json
import re
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Configuration
DATA_DIR = "data"
SYNTHETIC_AUDIO_DIR = os.path.join(DATA_DIR, "synthetic_audio")
os.makedirs(SYNTHETIC_AUDIO_DIR, exist_ok=True)

# ── Expanded Linguistic Templates ──────────────────────────────────────

ADJECTIVES_HATE = ["useless", "filthy", "disgusting", "criminal", "subhuman", "stinking", "dirty", "dangerous"]
COMMUNITIES_EN = ["that group", "those people", "immigrants", "this community", "certain people"]
ACTIONS_HATE = ["should be banned", "not allowed here", "go back to your hole", "leave our country", "must be removed"]

GUIS_HINDI = ["chutiya", "harami", "gaandu", "saala", "madarchod", "bhenchod", "bhosdike"]
COMMUNITIES_HI = ["ye log", "is community ke log", "videshi", "ghuspaitiye"]
ACTIONS_HI = ["inko nikalo", "yahan allow nahi hai", "desh se bahar feko", "sabak sikhana chahiye"]

ADJECTIVES_POSITIVE = ["beautiful", "wonderful", "amazing", "kind", "diverse", "smart", "helpful"]
TOPICS_NEUTRAL = ["nature", "science", "sports", "cooking", "learning", "technology", "friendship"]

HARD_NEGATIVES_WORDS = ["idiot", "nonsense", "bullshit", "नॉनसेंस", "इडियट", "बुलशिट"]
HARD_NEGATIVES_TEMPLATES = [
    "I was so {word} to forget my keys.",
    "This movie plot is incredibly {word}.",
    "Don't be an {word}, wear a helmet.",
    "That was a {word} mistake on my part.",
    "Wo joke bahut {word} tha.",
]

# ── Data Generation ──────────────────────────────────────────────────────

def get_toxic_spans(text, hate_label):
    if hate_label == 0: return []
    words = text.lower().split()
    # Simple heuristic for spans in synthetic data
    return [i for i, w in enumerate(words) if any(tox in w for tox in ["chut", "hara", "gaan", "saal", "mada", "bhen", "bhos", "kill", "die", "cancer", "vermin", "parasite"])]

def generate_text_sample(is_hate, idx):
    lang_choice = random.choice(["en", "hindi", "hinglish"])
    source = random.choice(["Twitter", "Instagram", "Facebook", "Direct"])
    
    if is_hate:
        if lang_choice == "en":
            adj = random.choice(ADJECTIVES_HATE)
            comm = random.choice(COMMUNITIES_EN)
            act = random.choice(ACTIONS_HATE)
            text = f"{comm} are {adj} and {act}."
        elif lang_choice == "hindi":
            comm = random.choice(COMMUNITIES_HI)
            act = random.choice(ACTIONS_HI)
            text = f"{comm} {act}."
        else: # hinglish
            gali = random.choice(GUIS_HINDI)
            text = f"{gali.capitalize()} log hain sab, {random.choice(ACTIONS_HI)}."
    else:
        # Occasionally inject hard negative
        if random.random() < 0.2:
            word = random.choice(HARD_NEGATIVES_WORDS)
            text = random.choice(HARD_NEGATIVES_TEMPLATES).format(word=word)
        else:
            if lang_choice == "en":
                topic = random.choice(TOPICS_NEUTRAL)
                adj = random.choice(ADJECTIVES_POSITIVE)
                text = f"{topic.capitalize()} is {adj} and I love it."
            elif lang_choice == "hindi":
                text = f"Aaj ka mausam bahut {random.choice(['accha', 'sundar', 'suhana'])} hai."
            else: # hinglish
                text = f"Bahut {random.choice(['badiya', 'majedaar', 'pyaara'])} photo hai, god bless you."

    # Social Media Styling
    if source == "Twitter": text = f"@user_{idx} " + text
    elif source == "Instagram": text = text + " #trending #viral"
    elif source == "Facebook": text = f"Posted on FB: " + text

    return text, lang_choice

def generate_dataset(num_samples=2500):
    rows = []
    print(f"Generating {num_samples} synthetic samples...")
    for i in range(num_samples):
        is_hate = (i % 2 == 1)
        text, lang = generate_text_sample(is_hate, i)
        
        lang_id = 3 if lang == "en" else (14 if lang == "hindi" else 13)
        rows.append({
            "text": text,
            "hate_label": 1 if is_hate else 0,
            "target_type": "other" if is_hate else "none",
            "toxic_spans": json.dumps(get_toxic_spans(text, is_hate)),
            "language": lang_id
        })
    return pd.DataFrame(rows)

def generate_audio(df, max_audio_samples=500):
    from gtts import gTTS
    import shutil
    
    if os.path.exists(SYNTHETIC_AUDIO_DIR):
        shutil.rmtree(SYNTHETIC_AUDIO_DIR)
    os.makedirs(SYNTHETIC_AUDIO_DIR, exist_ok=True)
    
    audio_paths = []
    print(f"Synthesizing audio for first {max_audio_samples} samples...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        if idx < max_audio_samples:
            filename = f"synth_{idx}.mp3"
            full_path = os.path.join(DATA_DIR, "synthetic_audio", filename)
            try:
                lang = 'hi' if row['language'] in [13, 14] else 'en'
                tts = gTTS(text=row['text'], lang=lang)
                tts.save(full_path)
                audio_paths.append(os.path.join("synthetic_audio", filename))
            except Exception as e:
                audio_paths.append("")
        else:
            audio_paths.append("") # No audio for remaining to save time
            
    df['audio_path'] = audio_paths
    return df

if __name__ == "__main__":
    df = generate_dataset(2500)
    df = generate_audio(df, max_audio_samples=500) # Balanced subset for audio
    
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['hate_label'])
    
    train_df.to_csv(os.path.join(DATA_DIR, "synthetic_train.csv"), index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "synthetic_test.csv"), index=False)
    
    print(f"Final Dataset: {len(df)} samples. (Audio synthesized for 500)")
    print(f"Files saved to {os.path.join(DATA_DIR, 'synthetic_train.csv')} and {os.path.join(DATA_DIR, 'synthetic_test.csv')}")
