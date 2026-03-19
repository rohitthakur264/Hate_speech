import os

import pandas as pd
import pyttsx3
from tqdm import tqdm

from config import DATA_DIR

def synthesize_dataset(csv_filename, out_dir_name, rate=200, n_each=None):
    """Create audio files for texts in `csv_filename`.

    The default `rate` of 200 corresponds to a normal speaking speed.  Use
    smaller values (e.g. 80) for slow audio or larger for fast speech.  The
    earlier example used 80 to produce slow output; omit the parameter to
    keep the normal pace.

    Parameters
    ----------
    csv_filename : str
        Name of the CSV in the data directory.
    out_dir_name : str
        Directory (under DATA_DIR) where wav files will be placed.
    rate : int, optional
        Speaking rate for pyttsx3. Lower is slower. Defaults to 100.
    n_each : int or None, optional
        If specified, only take `n_each` hateful and `n_each` non‑hateful
        examples (total 2*n_each files). Useful for creating a small
        controlled subset. ``None`` keeps the entire dataset.
    """
    csv_path = os.path.join(DATA_DIR, csv_filename)
    out_dir = os.path.join(DATA_DIR, out_dir_name)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    # optionally limit to n_each hateful / n_each not-hateful examples
    if n_each is not None:
        hate = df[df.get('hate_label') == 1].head(n_each)
        not_hate = df[df.get('hate_label') == 0].head(n_each)
        df = pd.concat([hate, not_hate]).reset_index(drop=True)

    audio_paths = []

    print(f"Synthesizing {len(df)} audio files for {csv_filename}...")

    # Initialize pyttsx3 engine

    engine = pyttsx3.init()
    # Set speech rate (speed) - lower values produce slower audio
    engine.setProperty('rate', rate)

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        audio_filename = f"audio_{idx}.wav"
        audio_path = os.path.join(out_dir, audio_filename)

        text = str(row['text'])
        if not text.strip():
            text = "empty"

        if not os.path.exists(audio_path):
            engine.save_to_file(text, audio_path)
            engine.runAndWait()

        # Save relative to data dir
        audio_paths.append(os.path.join(out_dir_name, audio_filename))

    df['audio_path'] = audio_paths
    # decide where to write the csv: if we filtered to a subset we don't
    # want to overwrite the original file
    if n_each is None:
        output_csv = csv_path
    else:
        base, ext = os.path.splitext(csv_path)
        output_csv = f"{base}_subset_{len(df)}{ext}"

    df.to_csv(output_csv, index=False)
    print(f"Updated {os.path.basename(output_csv)} with audio paths.")

if __name__ == "__main__":
    # default full dataset generation (uncomment if needed)
    # synthesize_dataset("test.csv", "test_audio")
    # synthesize_dataset("train.csv", "train_audio")

    # generate a small subset of 50 files: first 25 hateful examples,
    # followed by 25 non‑hateful ones, at a reduced speaking rate
    synthesize_dataset(
        "train.csv",
        "train_audio_subset",
        # normal speed (default=200) for 50‑file subset
        rate=200,
        n_each=25,
    )
