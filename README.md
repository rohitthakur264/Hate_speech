# Hate Speech Detection & Audio Censoring App

A powerful, multimodal Machine Learning application built with **Gradio**, **PyTorch**, and **Transformers** (CodeBERT) to detect, classify, and actively censor hate speech and profanity in both English and Hindi text and audio.

![Logo](logo.png) (Assuming a logo is generated on launch)

## 🚀 Features

- **Real-Time Classification:** Detects if a given text or audio input is "HATEFUL" or "NOT HATEFUL" using a robust neural network.
- **Multilingual Support (Hindi & English):** Robustly understands and censors both English profanity and raw/Romanized Hindi profanity.
- **Advanced Heuristics & Lexicons:** Expanded toxic word dictionary configured to prevent false positives for common greetings (e.g., "hii", "hello", "namaste") while catching hard-hitters and misspellings (e.g., "racisim", "niga", "tu madarchod hai").
- **Audio Censoring Pipeline:**
  - Upload or record an audio clip directly in the browser.
  - Automatically transcribes the audio, detects profanity, and aligns it via word timestamps.
  - Replaces toxic words and long phrases (e.g., "teri maa ki chut") with a gritty, dual-tone censor beep.
  - Outputs a browser-compatible, real-time playable WAV file.
- **Multi-Task Learning Output:** Not only classifies hate, but labels the target (Race, Nationality, Gender, Religion) and highlights toxic spans.

## ⚙️ Architecture

The app uses a hybrid multi-layer approach to ensure high accuracy and low false positives:
1. **Neutral Phrase Guard:** Immediately flags known harmless phrases and greetings to bypass the neural net, solving the "hello" misclassification problem.
2. **Heuristic Keyword Matching:** Checks against `TOXIC_WORDS` and `HATE_PHRASES` in `config.py`. If matched, confidence is explicitly boosted.
3. **Neural Model (MultiTaskHateModel):** A custom transformer built on `xlm-roberta-base` fine-tuned to predict hate labels, target types, and toxic spans.

## 🛠️ Installation & Setup

Ensure you have Python 3.9+ installed.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rohitthakur264/Hate_speech.git
   cd Hate_speech
   ```

2. **Install Dependencies:**
   Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: This project relies heavily on `torch`, `transformers`, `gradio`, `librosa`, and `soundfile`)*

3. **Run the Gradio App:**
   ```bash
   python app.py
   ```
   The application will start a local web server (usually at `http://127.0.0.1:7860`). Open this link in any browser to interact with the UI.

## 🧠 Model Retraining

If you want to update the lexicon or improve the model on your own hardware, this repository includes a robust synthetic dataset generator.

1. **Configure Keywords:** Add any new words, phrases, or greetings directly into `config.py` (`TOXIC_WORDS`, `HATE_PHRASES`, `NEUTRAL_PHRASES`).
2. **Generate the Dataset:**
   ```bash
   python generate_big_dataset.py
   ```
   This generates a carefully balanced (50/50) dataset containing 15,000 samples of hate speech (racism, nationality, gender) and hard-negative harmless examples.
3. **Train the Model:**
   ```bash
   python train.py
   ```
   This will output the new `best_model.pt` in the `outputs/` folder. The app will automatically load these updated weights on the next restart.

## 🧪 Edge Case Handling included in v2.0
- **Short Texts:** Guardrails in place for inputs <= 3 words.
- **Word boundary tokenization (`\b`)** to prevent substring false positives (e.g., "ass" in "class").
- **Phrase Beeping:** If a full multi-word phrase is registered as hate, the entire duration of the phrase in the audio is continuously beeped out for maximal censoring.

---
*Built to help create safer online communities.*
