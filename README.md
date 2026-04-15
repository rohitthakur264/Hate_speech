# 🛡️ Multimedia Hate Speech Detector

A robust, multi-modal Machine Learning application designed to detect, classify, and actively censor hate speech and profanity across both English and Hindi text and audio.

Built using state-of-the-art Natural Language Processing (NLP) and Speech recognition frameworks, this project tackles the complexities of multilingual toxicity, mitigating false positives on common phrases, and providing an end-to-end audio censorship pipeline.

---

## 🚀 Key Features

*   **Multi-Modal Classification:** Seamlessly analyzes both text and voice inputs. Combines text and audio features using a weighted fusion approach (40% Text + 60% Voice) for high-accuracy predictions.
*   **Multilingual Support (English & Hindi):** Comprehends and censors English profanity, as well as raw, Devanagari, and Romanized Hindi terms.
*   **Audio Censoring Pipeline:**
    *   Accepts browser-based microphone recordings or audio file uploads.
    *   Automatically transcribes audio (using Google SpeechRecognition, with Whisper as backup).
    *   Identifies profanity and aligns it using word-level timestamps.
    *   Replaces toxic words or phrases with a standard 1000Hz censor beep.
    *   Outputs a real-time playable, censored WAV file directly in the browser interface.
*   **Multi-Task Learning Output:** Not only predicts if a statement is "HATEFUL" or "NOT HATEFUL", but also identifies the *Target Type* (Race, Religion, Gender, Nationality, etc.) and predicts *Toxic Spans* at the token level.
*   **Advanced Guardrails & Heuristics:** Employs a text-based "Neutral Phrase Guard" to explicitly whitelist common greetings (e.g., "hi", "namaste", "jai shree ram", "assalamu alaikum"). This eliminates neural misclassifications on harmless short texts.

---

## ⚙️ How It Works (Architecture & Pipeline)

The system utilizes a hybrid multi-layer approach combining hard-coded heuristics with a deep multi-task neural network:

1.  **Input Guardrails & Heuristics:**
    *   Before the deep neural network passes data, it checks against predetermined `NEUTRAL_PHRASES`, `HATE_PHRASES`, and `TOXIC_WORDS`.
    *   This catches extreme profanity immediately and bypasses the model for explicitly harmless phrases, drastically improving real-world performance.
2.  **Neural Model (`MultiTaskHateModel`):**
    *   **Text Encoder:** Fine-tuned `xlm-roberta-base` for rich cross-lingual and sentence-level text embeddings.
    *   **Audio Encoder:** Uses `facebook/wav2vec2-base` (frozen weights) to extract acoustic audio features.
    *   **Fusion Layer:** An attention-based neural linear layer natively fuses text and audio embeddings on the same plane.
    *   **Task Heads:** The fused output passes into three simultaneous sub-networks:
        *   *Hate Head:* A binary classifier predicting if the entire document/audio is hateful.
        *   *Target Head:* A multi-class classifier predicting the group being targeted.
        *   *Span Head:* A token-level BIO (Beginning, Inside, Outside) sequence tagger that explicitly targets harmful words.

---

## 🛠️ Technology Stack & Libraries Used

*   **Frontend / UI Interface:** [Gradio](https://www.gradio.app/) - Powers the interactive streaming web interface, audio recording components, and real-time dashboard analytics.
*   **Deep Learning Framework:** [PyTorch](https://pytorch.org/) - Handles the MultiTask Hate Speech multi-layered neural network modeling and GPU memory routing (`torch`, `torch.nn`).
*   **NLP & Audio Base Models:** [Transformers (Hugging Face)](https://huggingface.co/) - Supplies foundational pre-trained feature extractors and tokenizers used within our application stack.
*   **Audio Processing Engine:** `librosa` and `soundfile` - Reads standard WAV structures, creates 1000Hz bleeping synthesis overlays, and manages exact timeframes for censorship alignment.
*   **Speech-to-Text Transcribers:** `SpeechRecognition` - Used sequentially to decode user mic drops to raw word-by-word timestamps needed for censor replacement mapping.
*   **Evaluation & Data Logic:** `scikit-learn`, `seqeval`, `pandas`, `numpy`, `matplotlib` - For generating synthetic hate speech data frames, verifying confusion matrices, tracking epochs, and plotting active feedback records.

---

## 🗂️ Project Structure

*   `app.py`: The main Gradio interactive dashboard application. Handles UI routes, event mapping, audio writing, and neural integration.
*   `model.py`: Neural definitions for the `MultiTaskHateModel`, detailing XLM-R, Wav2Vec fusion rules.
*   `config.py`: Centralized rules engine tracking HATE_KEYWORDS, TOXIC_WORDS, model paths, hyperparameters, and standard batch sizes.
*   `predict.py`: Developer-friendly CLI testing script.
*   `audio_censor.py`: Contains exact Whisper fallback mappings and bleep replacement synthesis engines.
*   `train.py` / `create_dataset.py`: Python scripts allocated to synthesize thousands of lines of contextual Indian/English hate speech used to fine-tune the core PyTorch model.
*   `feedback_logger.py`: Connects Gradio's UI active user inputs into verifiable CSV formats for continuous training iterations.

---

## 💻 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rohitthakur264/Hate_speech.git
   cd Hate_speech
   ```

2. **Install Dependencies:**
   Ensure you have Python 3.9+ installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Dashboard Environment:**
   Launch the system via terminal/command line:
   ```bash
   python app.py
   ```
   Open your browser to `http://127.0.0.1:7860` to access the interactive hate speech detector UI.
