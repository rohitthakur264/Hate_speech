import gradio as gr
import torch
from transformers import AutoTokenizer, AutoFeatureExtractor
import librosa
import unicodedata
import warnings
import os
import numpy as np
import pandas as pd
import re
import shutil
import datetime
import soundfile as sf
import base64
from feedback_logger import log_feedback, FEEDBACK_CSV
from audio_censor import censor_audio, generate_beep_for_text

RECORDINGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)

from model import MultiTaskHateModel
from config import (
    MODEL_NAME, AUDIO_MODEL_NAME, AUDIO_MAX_LENGTH, AUDIO_SAMPLE_RATE,
    MAX_LENGTH, DEVICE, MODEL_SAVE_PATH, TARGET_ID2LABEL, NEUTRAL_PHRASES,
    HATE_KEYWORDS, EXCLUSION_PATTERNS
)

# ── Load Model & Tokenizers ──────────────────────────────────────────────────
print("Initializing Multimedia Hate Speech Detector...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
feature_extractor = AutoFeatureExtractor.from_pretrained(AUDIO_MODEL_NAME)

model = MultiTaskHateModel().to(DEVICE)
if os.path.exists(MODEL_SAVE_PATH):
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
        print("✓ Model weights loaded.")
    except Exception as e:
        print(f"⚠ Warning: {e}")
        model_sd = model.state_dict()
        filtered_sd = {k: v for k, v in state_dict.items() if k in model_sd and v.shape == model_sd[k].shape}
        model.load_state_dict(filtered_sd, strict=False)
        print(f"✓ Loaded {len(filtered_sd)}/{len(state_dict)} keys.")
else:
    print("⚠ No trained weights found — using base model.")

model.eval()


# ── Helper: Save numpy audio to WAV and return path ──────────────────────────
def save_audio_to_wav(audio_data):
    """
    Gradio 6.x returns audio as (sample_rate, numpy_array) when type='numpy'.
    Save it to a WAV file and return the path.
    """
    if audio_data is None:
        return None
    
    try:
        sample_rate, audio_np = audio_data
        
        # Validate
        if audio_np is None or len(audio_np) == 0:
            print("  ⚠ Empty audio data received")
            return None
        
        # Convert to float32 if integer
        if audio_np.dtype in [np.int16, np.int32]:
            audio_np = audio_np.astype(np.float32) / np.iinfo(audio_np.dtype).max
        elif audio_np.dtype == np.float64:
            audio_np = audio_np.astype(np.float32)
            
        # If stereo, convert to mono
        if len(audio_np.shape) > 1:
            audio_np = np.mean(audio_np, axis=1)
        
        # Check for silence
        max_amp = np.max(np.abs(audio_np))
        if max_amp < 0.001:
            print(f"  ⚠ Audio is silent (max amplitude: {max_amp:.6f})")
            return None
        
        # Save to file
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(RECORDINGS_DIR, f"rec_{timestamp}.wav")
        sf.write(filepath, audio_np, sample_rate)
        print(f"  ✓ Audio saved: {filepath} ({len(audio_np)/sample_rate:.1f}s, sr={sample_rate}, max_amp={max_amp:.3f})")
        return filepath
        
    except Exception as e:
        print(f"  ⚠ Audio save error: {e}")
        return None


# ── Helper: Classify text ────────────────────────────────────────────────────
def classify_text(text):
    """Classify text and return (label, confidence, target)."""
    text_stripped = text.strip()
    text_lower = text_stripped.lower()
    # Preserve Devanagari and word characters
    clean_text = re.sub(r'[^\w\u0900-\u097f\u0300-\u036f\s]', '', text_lower).strip()
    
    # Short/trivial input guard — don't classify single short words as hateful via neural only
    words_in_input = clean_text.split()
    
    # Neutral check — check exact match of neutral phrases
    from config import HATE_PHRASES, TOXIC_WORDS
    for neutral in NEUTRAL_PHRASES:
        n_norm = unicodedata.normalize('NFC', neutral.lower())
        # Exact match only so we don't accidentally ignore hate words
        if clean_text == n_norm:
            return "NOT HATEFUL", 99.9, "none"
    # Special case: single-word greetings and very short inputs
    if 0 < len(words_in_input) <= 2 and len(clean_text) <= 15:
        SAFE_SINGLES = {
            "hi", "hii", "hiii", "hello", "hey", "helo", "heya", "howdy",
            "ok", "okay", "yes", "no", "bye", "sup", "yo", "bruh",
            "thanks", "thank", "sorry", "please", "greetings",
            "namaste", "salam", "aadab", "pranaam",
        }
        if all(w in SAFE_SINGLES for w in words_in_input):
            return "NOT HATEFUL", 99.9, "none"
    
    # Heuristic check (Keywords + Phrases + Toxic Words)
    heuristic_hate = False
    heuristic_target = "none"
    
    # Check HATE_KEYWORDS (word-boundary aware for short words)
    for target_type, keywords in HATE_KEYWORDS.items():
        for kw in keywords:
            kw_norm = unicodedata.normalize('NFC', kw.lower())
            # For short keywords (≤4 chars), use word boundary matching
            if len(kw_norm) <= 4:
                if re.search(r'\b' + re.escape(kw_norm) + r'\b', text_lower):
                    heuristic_hate = True
                    heuristic_target = target_type
            else:
                if kw_norm in text_lower:
                    heuristic_hate = True
                    heuristic_target = target_type
            if heuristic_hate:
                break
        if heuristic_hate:
            break
    
    # Check HATE_PHRASES and TOXIC_WORDS
    if not heuristic_hate:
        all_toxic = HATE_PHRASES + [w for w in TOXIC_WORDS if len(w) > 3]
        for toxic in all_toxic:
            t_norm = unicodedata.normalize('NFC', toxic.lower())
            if t_norm in text_lower:
                heuristic_hate = True
                heuristic_target = "other"
                break

    if not heuristic_hate:
        for pattern in EXCLUSION_PATTERNS:
            if re.search(pattern, text_lower):
                heuristic_hate = True
                break

    # Neural model
    encoding = tokenizer(text, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="pt")
    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)
    with torch.no_grad():
        hate_logits, target_logits, _ = model(input_ids, attention_mask, None)
    probs = torch.softmax(hate_logits, dim=-1)[0]
    hate_pred = torch.argmax(hate_logits, dim=-1).item()
    target_pred = torch.argmax(target_logits, dim=-1).item()

    neural_hate_prob = probs[1].item()
    
    # If heuristic DETECTED hate, return HATEFUL with high confidence
    if heuristic_hate:
        confidence = max(neural_hate_prob * 100, 95.0)
        return "HATEFUL", confidence, heuristic_target
    
    # For short inputs, require high neural confidence to avoid false positives
    if len(words_in_input) <= 3 and neural_hate_prob < 0.85:
        return "NOT HATEFUL", (1.0 - neural_hate_prob) * 100, "none"
    
    # Standard neural result
    confidence = probs[hate_pred].item() * 100
    label = "HATEFUL" if hate_pred == 1 else "NOT HATEFUL"
    target = TARGET_ID2LABEL.get(target_pred, "none")
    return label, confidence, target
# ── Helper: Classify audio ───────────────────────────────────────────────────
def classify_audio(audio_filepath):
    """Classify audio file. Returns (label, confidence, target, transcription, censored_path, censored_words)."""
    transcription = None
    censored_path = None
    censored_words = []
    
    # Try speech-to-text
    try:
        import speech_recognition as sr_lib
        recognizer = sr_lib.Recognizer()
        with sr_lib.AudioFile(audio_filepath) as source:
            audio_data = recognizer.record(source)
        transcription = recognizer.recognize_google(audio_data)
        print(f"  ✓ Transcribed: \"{transcription}\"")
    except Exception as e:
        print(f"  ⚠ Transcription failed: {e}")
    
    # Run beep censor pipeline (Whisper word-level timestamps + beep overlay)
    try:
        censored_path, censored_words, whisper_text = censor_audio(audio_filepath)
        # Use Whisper transcription as fallback if Google STT failed
        if not transcription and whisper_text:
            transcription = whisper_text
            print(f"  ✓ Using Whisper transcription: \"{transcription}\"")
    except Exception as e:
        print(f"  ⚠ Censor pipeline error: {e}")
    
    # If we got text, classify it
    if transcription and len(transcription.strip()) > 0:
        label, conf, target = classify_text(transcription)
        return label, conf, target, transcription, censored_path, censored_words
    
    # Fallback: neural model with audio features
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            speech_array, sr = librosa.load(audio_filepath, sr=AUDIO_SAMPLE_RATE)
        
        encoding_audio = feature_extractor(
            speech_array,
            sampling_rate=AUDIO_SAMPLE_RATE,
            max_length=AUDIO_MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        audio_values = encoding_audio.input_values.to(DEVICE)
        
        pad_token = tokenizer.pad_token or ""
        dummy_enc = tokenizer(pad_token, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            hate_logits, target_logits, _ = model(
                dummy_enc["input_ids"].to(DEVICE),
                dummy_enc["attention_mask"].to(DEVICE),
                audio_values
            )
        probs = torch.softmax(hate_logits, dim=-1)[0]
        hate_pred = torch.argmax(hate_logits, dim=-1).item()
        target_pred = torch.argmax(target_logits, dim=-1).item()
        
        label = "HATEFUL" if hate_pred == 1 else "NOT HATEFUL"
        confidence = probs[hate_pred].item() * 100
        target = TARGET_ID2LABEL.get(target_pred, "none")
        return label, confidence, target, None, censored_path, censored_words
        
    except Exception as e:
        print(f"  ⚠ Audio classification error: {e}")
        return "NOT HATEFUL", 50.0, "none", None, None, []


# ── Result Card ──────────────────────────────────────────────────────────────
def make_card(title, label, confidence, target=None, extra_html=""):
    if label == "HATEFUL":
        bg = "linear-gradient(135deg, #DC2626, #991B1B)"
        badge = "🚫"
    else:
        bg = "linear-gradient(135deg, #1E3A5F, #3B82F6)"
        badge = "✅"
    
    html = f"""
    <div style='background:{bg}; color:white; padding:20px; border-radius:16px; text-align:center; 
                box-shadow:0 4px 20px rgba(0,0,0,0.25); margin-bottom:12px;'>
        <div style='font-size:0.75rem; opacity:0.65; text-transform:uppercase; letter-spacing:0.12em; margin-bottom:4px;'>{title}</div>
        <div style='font-size:1.6rem; font-weight:800;'>{badge} {label}</div>
        <div style='font-size:2rem; font-weight:800; margin:6px 0;'>{confidence:.1f}%</div>
    """
    if label == "HATEFUL" and target and target != "none":
        html += f"<div style='display:inline-block; background:rgba(255,255,255,0.2); padding:4px 14px; border-radius:50px; font-size:0.8rem; font-weight:600;'>Target: {target.upper()}</div>"
    if extra_html:
        html += extra_html
    html += "</div>"
    return html


# ── Main Prediction ──────────────────────────────────────────────────────────
def predict(text, audio_data):
    """
    text: str or None
    audio_data: tuple(sample_rate, numpy_array) from Gradio Audio (type='numpy')
    """
    import traceback
    try:
        if not text and audio_data is None:
            return (
                "<div style='padding:20px;text-align:center;color:#94A3B8;'>Provide text or voice input.</div>",
                None, 0, 0, 0,
                "<div class='analysis-feed'>[Waiting] No input provided.</div>",
                None
            )

        text = text.strip() if text else None
        
        # ── Save audio to WAV file on PC ──────────────────────────────────────
        audio_filepath = save_audio_to_wav(audio_data)
        has_audio = audio_filepath is not None

        # ── Classify each modality ────────────────────────────────────────────
        text_label, text_conf, text_target = None, 0, "none"
        audio_label, audio_conf, audio_target, transcription = None, 0, "none", None
        censored_path = None
        censored_words = []
        has_text = text is not None and len(text) > 0
        
        if has_text:
            text_label, text_conf, text_target = classify_text(text)
        
        if has_audio:
            audio_label, audio_conf, audio_target, transcription, censored_path, censored_words = classify_audio(audio_filepath)

        # ── Build Output Cards ────────────────────────────────────────────────
        output_cards = ""
        
        if has_text and has_audio:
            # BOTH: Show 3 cards (Text + Voice + Combined 40/60)
            output_cards += make_card("Text Analysis", text_label, text_conf, text_target)
            
            audio_extra = ""
            if transcription:
                audio_extra = f"<div style='margin-top:6px;opacity:0.8;font-size:0.8rem;'>🎤 \"{transcription}\"</div>"
            output_cards += make_card("Voice Analysis", audio_label, audio_conf, audio_target, audio_extra)
            
            # Combined: 40% text + 60% voice
            text_hate_score = text_conf / 100 if text_label == "HATEFUL" else (100 - text_conf) / 100
            audio_hate_score = audio_conf / 100 if audio_label == "HATEFUL" else (100 - audio_conf) / 100
            combined_hate = (text_hate_score * 0.4) + (audio_hate_score * 0.6)
            
            if combined_hate > 0.5:
                combined_label = "HATEFUL"
                combined_conf = combined_hate * 100
                combined_target = text_target if text_label == "HATEFUL" else audio_target
            else:
                combined_label = "NOT HATEFUL"
                combined_conf = (1 - combined_hate) * 100
                combined_target = "none"
            
            output_cards += make_card("⚡ Combined (40% Text + 60% Voice)", combined_label, combined_conf, combined_target)
            
            final_text_score = text_hate_score
            final_audio_score = audio_hate_score
            final_combined = combined_hate
            final_label = combined_label
            final_conf = combined_conf
            final_probs = {"Not Hateful": 1 - combined_hate, "Hateful": combined_hate}
            
            # Fallback: Generate beep from text if audio censor failed
            if combined_label == "HATEFUL" and not censored_path and has_text:
                try:
                    from audio_censor import _is_hateful
                    censored_path = generate_beep_for_text(text)
                    if censored_path:
                        new_censored_words = [w for w in text.split() if _is_hateful(w)]
                        if not censored_words: censored_words = new_censored_words
                except Exception as e:
                    print(f"  ⚠ Fallback text beep generation error: {e}")
        
        elif has_text:
            output_cards += make_card("Text Analysis", text_label, text_conf, text_target)
            final_text_score = text_conf / 100 if text_label == "HATEFUL" else (100 - text_conf) / 100
            final_audio_score = 0
            final_combined = final_text_score
            final_label = text_label
            final_conf = text_conf
            final_probs = {"Not Hateful": 1 - final_text_score, "Hateful": final_text_score}
            
            # Generate beep audio for hateful text (even without audio input)
            if text_label == "HATEFUL":
                try:
                    censored_path = generate_beep_for_text(text)
                    if censored_path:
                        # Find which words were hateful for the feed
                        from audio_censor import _is_hateful
                        censored_words = [w for w in text.split() if _is_hateful(w)]
                except Exception as e:
                    print(f"  ⚠ Text beep generation error: {e}")
        
        elif has_audio:
            audio_extra = ""
            if transcription:
                audio_extra = f"<div style='margin-top:6px;opacity:0.8;font-size:0.8rem;'>🎤 \"{transcription}\"</div>"
            output_cards += make_card("Voice Analysis", audio_label, audio_conf, audio_target, audio_extra)
            final_text_score = 0
            final_audio_score = audio_conf / 100 if audio_label == "HATEFUL" else (100 - audio_conf) / 100
            final_combined = final_audio_score
            final_label = audio_label
            final_conf = audio_conf
            final_probs = {"Not Hateful": 1 - final_audio_score, "Hateful": final_audio_score}
        
        else:
            return (
                "<div style='padding:20px;text-align:center;color:#94A3B8;'>No valid input detected.</div>",
                None, 0, 0, 0,
                "<div class='analysis-feed'>[Error] No valid input.</div>",
                None
            )

        # ── Analysis Feed ─────────────────────────────────────────────────────
        lines = ["[0.1s] Initializing..."]
        if has_text:
            lines.append(f"[0.3s] Text ({len(text)} chars) → <strong>{text_label}</strong> ({text_conf:.1f}%)")
        if has_audio:
            lines.append(f"[0.5s] Audio saved to {os.path.basename(audio_filepath)}")
            if transcription:
                lines.append(f'[0.8s] Transcribed: "{transcription}" → <strong>{audio_label}</strong> ({audio_conf:.1f}%)')
            else:
                lines.append(f"[0.8s] Audio features → <strong>{audio_label}</strong> ({audio_conf:.1f}%)")
        if censored_words:
            lines.append(f"[1.0s] 🔇 Censored {len(censored_words)} word(s): {', '.join(censored_words)}")
        elif has_audio and (audio_label == "NOT HATEFUL" or not censored_words):
            lines.append("[1.0s] ✓ No words censored")
        if has_text and has_audio:
            lines.append(f"[1.2s] Combined (40% text + 60% voice) → <strong>{final_label}</strong> ({final_conf:.1f}%)")
        lines.append("[Done] Complete.")
        
        feed_html = "<div class='analysis-feed'>" + "<br>".join(lines) + "</div>"
        
        # censored_path is a WAV file path (str) or None
        return output_cards, final_probs, final_text_score, final_audio_score, final_combined, feed_html, censored_path

    except Exception as e:
        traceback.print_exc()
        return (
            f"<div style='padding:20px;text-align:center;color:red;'>Error in processing: {str(e)}</div>",
            None, 0, 0, 0,
            f"<div class='analysis-feed'>[Error] {str(e)}</div>",
            None
        )


# ── Dashboard Helpers ─────────────────────────────────────────────────────────
def get_storage_stats():
    fb_count = 0
    if os.path.exists(FEEDBACK_CSV):
        try: fb_count = len(pd.read_csv(FEEDBACK_CSV))
        except: pass
    rec_count = len([f for f in os.listdir(RECORDINGS_DIR) if not f.startswith('.')]) if os.path.exists(RECORDINGS_DIR) else 0
    return fb_count, rec_count

def get_feedback_df():
    if os.path.exists(FEEDBACK_CSV):
        try: return pd.read_csv(FEEDBACK_CSV).tail(10)
        except: pass
    return pd.DataFrame(columns=["text", "audio_path", "hate_label", "timestamp"])

def handle_feedback(text, audio, feedback_label):
    if not text and not audio:
        return "Provide input first.", get_feedback_df(), *get_storage_stats()
    audio_path = save_audio_to_wav(audio) if audio else None
    fid = log_feedback(text, audio_path, feedback_label)
    return f"✓ Feedback saved (ID: {fid})", get_feedback_df(), *get_storage_stats()


# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

body, .gradio-container {
    font-family: 'Inter', -apple-system, sans-serif !important;
    background: #0F172A !important;
    color: #F1F5F9 !important;
}

.gradio-container {
    max-width: 1280px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.header-banner {
    background: transparent !important;
    padding: 40px 24px 28px !important;
    border-bottom: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 0 !important;
    box-shadow: none !important;
}

.main-title {
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: #F1F5F9 !important;
}

.sub-title {
    color: #64748B !important;
    font-weight: 400 !important;
    font-size: 0.95rem !important;
}

.modality-box {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 14px !important;
    padding: 20px !important;
}

.metric-card {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 14px !important;
    padding: 16px !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
}

.analysis-feed {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    line-height: 1.8 !important;
    background: rgba(0,0,0,0.25) !important;
    border: 1px solid rgba(99,102,241,0.1) !important;
    border-radius: 10px !important;
    padding: 14px !important;
    color: #94A3B8 !important;
}

.predict-btn {
    background: linear-gradient(135deg, #6366F1, #4F46E5) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.25) !important;
}

.predict-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.35) !important;
}

.mic-instructions {
    background: rgba(99,102,241,0.08) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    font-size: 0.82rem !important;
    color: #94A3B8 !important;
    margin-top: 8px !important;
}

.header-logo {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 8px;
}

.header-logo img {
    height: 56px;
    width: auto;
    border-radius: 8px;
}

/* Responsive */
@media (max-width: 768px) {
    .main-title { font-size: 1.4rem !important; }
    .modality-box { padding: 12px !important; }
}
"""

# Load logo as base64
try:
    from logo_data import LOGO_BASE64
    LOGO_HTML = f"<div style='margin-bottom:8px;'><img src='data:image/png;base64,{LOGO_BASE64}' style='height:56px;width:auto;border-radius:8px;' alt='logo'></div>"
except ImportError:
    LOGO_HTML = ""

# Use Gradio's built-in dark theme
dark_theme = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
)

with gr.Blocks(theme=dark_theme, css=custom_css) as demo:
    with gr.Group(elem_classes="header-banner"):
        if LOGO_HTML:
            gr.HTML(LOGO_HTML)
        gr.HTML("<h1 class='main-title'>Multimedia Hate Speech Detector</h1>")
        gr.HTML("<p class='sub-title'>Multi-modal Neural Fusion • Text + Voice Analysis • Real-time Classification</p>")
    
    with gr.Tabs():
        with gr.Tab("🔍 Detection"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=4):
                    with gr.Group(elem_classes="modality-box"):
                        gr.Markdown("### Input")
                        text_in = gr.Textbox(label="Text", placeholder="Type or paste text to analyze...", lines=4)
                        audio_in = gr.Audio(
                            label="Voice Input — Click 🎤 to record or drag a file",
                            type="numpy",
                            sources=["microphone", "upload"]
                        )
                        gr.HTML("<div class='mic-instructions'>💡 <strong>Microphone:</strong> Click the red 🎤 button → speak for 2+ seconds → click ⏹ stop → then click <strong>Analyze</strong></div>")
                    
                    with gr.Row():
                        submit_btn = gr.Button("Analyze", variant="primary", elem_classes="predict-btn")
                        clear_btn = gr.Button("Clear", variant="secondary")
                    
                    with gr.Group(elem_classes="modality-box"):
                        gr.Markdown("### Processing Log")
                        analysis_feed = gr.HTML("<div class='analysis-feed'>[Ready] Provide text or voice input.</div>")

                with gr.Column(scale=5):
                    output_html = gr.HTML()
                    with gr.Group(elem_classes="modality-box"):
                        gr.Markdown("### Confidence")
                        output_label = gr.Label(label="Detection Result")
                        with gr.Row():
                            text_prog = gr.Slider(0, 1, label="Text Score", interactive=False)
                            audio_prog = gr.Slider(0, 1, label="Audio Score", interactive=False)
                        comb_prog = gr.Slider(0, 1, label="Combined Score", interactive=False)
                    
                    with gr.Group(elem_classes="modality-box"):
                        gr.Markdown("### 🔇 Censored Audio")
                        gr.HTML("<div style='font-size:0.82rem;color:#94A3B8;margin-bottom:8px;'>Hateful words are replaced with a beep tone. Plays only when hate speech is detected in audio.</div>")
                        censored_audio_out = gr.Audio(label="Censored Playback", type="filepath", interactive=False, autoplay=True)

        with gr.Tab("📊 Dashboard"):
            with gr.Row():
                fb_stat = gr.Number(label="Feedback Entries", value=get_storage_stats()[0], interactive=False, elem_classes="metric-card")
                rec_stat = gr.Number(label="Audio Recordings", value=get_storage_stats()[1], interactive=False, elem_classes="metric-card")
                sys_status = gr.Textbox(label="Status", value="Online", interactive=False, elem_classes="metric-card")
            
            gr.Markdown("### Feedback Log")
            fb_table = gr.Dataframe(value=get_feedback_df(), label="Recent Feedback")
            refresh_btn = gr.Button("Refresh", variant="secondary")

        with gr.Tab("📈 Research"):
            with gr.Row():
                with gr.Column():
                    gr.Image("research_visualizations/confusion_matrix.png", label="Confusion Matrix")
                    gr.Image("research_visualizations/roc_curve.png", label="ROC Curve")
                with gr.Column():
                    gr.Image("research_visualizations/performance_metrics.png", label="Performance Metrics")
                    gr.Markdown("""
                    ### Methodology
                    1. **Feature Extraction** — Text via XLM-RoBERTa; Audio via Wav2Vec 2.0
                    2. **Neural Fusion** — Attention-based cross-modal integration
                    3. **Multi-Task Learning** — Hate classification, target identification, span detection
                    4. **Active Learning** — Continuous improvement via user feedback
                    """)

    # ── Events ──
    submit_btn.click(
        fn=predict, 
        inputs=[text_in, audio_in], 
        outputs=[output_html, output_label, text_prog, audio_prog, comb_prog, analysis_feed, censored_audio_out]
    )

    with gr.Column(visible=True):
        with gr.Row():
            corr_label = gr.Radio(["Hateful", "Not Hateful"], label="Correction", value="Not Hateful", container=False)
            report_btn = gr.Button("Submit Feedback", variant="secondary")
        report_out = gr.Markdown()

    report_btn.click(
        fn=handle_feedback, 
        inputs=[text_in, audio_in, corr_label], 
        outputs=[report_out, fb_table, fb_stat, rec_stat]
    )
    
    refresh_btn.click(fn=lambda: (get_feedback_df(), *get_storage_stats()), outputs=[fb_table, fb_stat, rec_stat])
    
    clear_btn.click(
        lambda: (None, None, "", None, 0, 0, 0, "<div class='analysis-feed'>[Ready] Provide text or voice input.</div>", None), 
        outputs=[text_in, audio_in, output_html, output_label, text_prog, audio_prog, comb_prog, analysis_feed, censored_audio_out]
    )

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  🚀 Server Starting...")
    print("  👉 Click here to open: http://127.0.0.1:7860")
    print("="*50 + "\n")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )

