"""
Audio Censor Module — replaces hateful words with a broadcast censor beep.

Pipeline:
1. Transcribe using Google Speech Recognition (multi-language)
2. Estimate word positions proportionally within the audio duration
3. Replace each hateful word's time region with a loud censor beep tone
4. Write result as 16-bit PCM WAV (plays in ALL browsers)
"""
import os
import re
import datetime
import tempfile
import numpy as np
import librosa
import soundfile as sf

from config import (
    AUDIO_SAMPLE_RATE, BEEP_FREQUENCY, BEEP_AMPLITUDE, BEEP_WORDS,
)


import unicodedata

def _is_hateful(word: str) -> bool:
    """Check if a word should be bleeped — real profanity only."""
    # Normalize to NFC (most common for web/STT)
    word = unicodedata.normalize('NFC', word.lower())
    
    # Strip punctuation but preserve all word characters AND Devanagari range AND combining marks AND asterisks
    # [\u0900-\u097f]: Devanagari script
    # [\u0300-\u036f]: Combining diacritical marks
    clean = re.sub(r"[^\w\u0900-\u097f\u0300-\u036f\*]", "", word).strip()
    
    if not clean:
        return False
        
    # Direct match in BEEP_WORDS (which are also normalized in config.py)
    if clean in BEEP_WORDS:
        return True
    
    # Fuzzy match: check if clean is inside any BEEP_WORD or vice versa
    for bw in BEEP_WORDS:
        nbw = unicodedata.normalize('NFC', bw)
        if len(nbw) >= 2:
            if nbw == clean or nbw in clean or clean in nbw:
                return True
    return False


def _generate_beep(duration_sec: float, sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """
    Generate a loud, gritty broadcast censor beep.
    Uses dual-tone (1000Hz + 1200Hz) with a hard attack and slight white noise.
    """
    # Minimum beep duration of 0.25s for strong audibility
    duration_sec = max(duration_sec, 0.25)
    n_samples = int(sr * duration_sec)
    if n_samples <= 0:
        return np.array([], dtype=np.float32)

    t = np.linspace(0, duration_sec, n_samples, endpoint=False)

    # Aggressive dual-tone
    y = np.sin(2 * np.pi * 1000 * t) + 0.6 * np.sin(2 * np.pi * 1200 * t)
    
    # Normalize
    beep = (BEEP_AMPLITUDE * (y / np.max(np.abs(y)))).astype(np.float32)
    
    # Add 4% white noise for "broadcast grit"
    noise = np.random.uniform(-0.04, 0.04, len(beep)).astype(np.float32)
    beep = np.clip(beep + noise, -1.0, 1.0)

    # Fast 3ms attack/decay
    fade = min(int(sr * 0.003), n_samples // 8)
    if fade > 0:
        beep[:fade] *= np.linspace(0, 1, fade).astype(np.float32)
        beep[-fade:] *= np.linspace(1, 0, fade).astype(np.float32)

    return beep


def _estimate_word_timestamps(words: list[str], total_duration: float) -> list[dict]:
    """
    Estimate approximate time positions for each word.
    """
    if not words or total_duration <= 0:
        return []

    total_chars = sum(len(w) + 1 for w in words)
    if total_chars == 0:
        return []

    # Speech typically starts ~0.1s in and ends ~0.1s before end
    speech_start = 0.10
    speech_end = max(total_duration - 0.10, speech_start + 0.1)
    speech_duration = speech_end - speech_start

    char_duration = speech_duration / total_chars
    
    timestamps = []
    current_time = speech_start
    for word in words:
        word_duration = len(word) * char_duration
        # Minimum word duration of 0.2s for beeping coverage
        word_duration = max(0.2, word_duration)
        timestamps.append({
            "word": word,
            "start": current_time,
            "end": current_time + word_duration
        })
        current_time += word_duration + (char_duration * 1.0) # space

    # Scale back if we exceeded total duration
    if timestamps and timestamps[-1]["end"] > total_duration:
        scale = total_duration / timestamps[-1]["end"]
        for ts in timestamps:
            ts["start"] *= scale
            ts["end"] *= scale
            
    return timestamps


def transcribe_audio(audio_path: str) -> str | None:
    """Transcribe audio using Google Speech Recognition with multi-language support."""
    try:
        import speech_recognition as sr_lib
        recognizer = sr_lib.Recognizer()
        # Lower energy threshold for better pickup
        recognizer.energy_threshold = 200

        with sr_lib.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)

        # Try English first, then Hindi
        for lang in ["en-US", "en-IN", "hi-IN"]:
            try:
                text = recognizer.recognize_google(audio_data, language=lang)
                if text and text.strip():
                    print(f"  ✓ Transcribed ({lang}): \"{text}\"")
                    return text
            except Exception:
                continue

        # Last resort: default language
        return recognizer.recognize_google(audio_data)
    except Exception as e:
        print(f"  ⚠ Transcription for censor failed: {e}")
        return None


def generate_beep_for_text(text: str, sr: int = AUDIO_SAMPLE_RATE) -> str | None:
    """
    Generate synthetic censored TTS audio for text input so the full 
    conversation is audible alongside the bleeps.
    """
    from gtts import gTTS
    import tempfile
    
    # 1. Check if the text actually has hateful words before hitting TTS
    from config import HATE_PHRASES, TOXIC_WORDS
    text_norm = unicodedata.normalize('NFC', text.lower())
    words = text_norm.split()
    hateful_found = False
    
    for phrase in HATE_PHRASES:
        if phrase.lower() in text_norm:
            hateful_found = True
            break
            
    if not hateful_found:
        for w in words:
            if _is_hateful(w):
                hateful_found = True
                break
                
    if not hateful_found:
        return None
        
    try:
        print("  🔊 Generating full conversation TTS...")
        # Use English by default unless a lot of Devanagari is detected
        dev_count = sum(1 for c in text if '\u0900' <= c <= '\u097F')
        tts = gTTS(text=text, lang='hi' if dev_count > 5 else 'en')
        
        censored_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "censored")
        os.makedirs(censored_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        temp_mp3 = os.path.join(tempfile.gettempdir(), f"text_tts_{timestamp}.mp3")
        temp_wav = os.path.join(censored_dir, f"text_censor_{timestamp}.wav")
        
        tts.save(temp_mp3)
        
        # Convert MP3 to WAV using librosa
        y, srate = librosa.load(temp_mp3, sr=AUDIO_SAMPLE_RATE)
        sf.write(temp_wav, y, srate)
        
        # Pass the TTS audio through the official censoring pipeline for exact word bleeping
        out_path, c_words, _ = censor_audio(temp_wav)
        
        if not out_path:
            # Fallback if transcriber somehow misses it
            return temp_wav
            
        # Clean up temp
        try: os.remove(temp_mp3)
        except: pass
        
        return out_path
        
    except Exception as e:
        print(f"  ⚠ Text TTS beep generation error: {e}")
        return None


def censor_audio(audio_path: str) -> tuple[str | None, list[str], str | None]:
    """
    Full pipeline with Phrase-Based Beeping.
    """
    from config import HATE_PHRASES
    transcription = transcribe_audio(audio_path)
    if not transcription:
        return None, [], None

    words = transcription.split()
    norm_text = unicodedata.normalize('NFC', transcription.lower())
    print(f"  ✓ Censor pipeline: transcribed {len(words)} words: \"{transcription}\"")

    # 1. Identify hateful indices (Phrases then Words)
    hateful_indices = set()
    censored_words = []

    sorted_phrases = sorted(HATE_PHRASES, key=len, reverse=True)
    temp_text = norm_text
    for phrase in sorted_phrases:
        p_norm = unicodedata.normalize('NFC', phrase.lower())
        if p_norm and p_norm in temp_text:
            p_words = p_norm.split()
            for i in range(len(words) - len(p_words) + 1):
                chunk = " ".join(words[i:i+len(p_words)]).lower()
                if p_norm in chunk:
                    for j in range(i, i + len(p_words)):
                        hateful_indices.add(j)
                    censored_words.append(f"PHRASE: {p_norm}")
                    temp_text = temp_text.replace(p_norm, "*" * len(p_norm), 1)

    for i, w in enumerate(words):
        if i not in hateful_indices and _is_hateful(w):
            hateful_indices.add(i)
            censored_words.append(w)

    if not hateful_indices:
        print("  ✓ No hateful words found — no censoring needed")
        return None, [], transcription

    # 2. Process Audio
    audio, sr = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE)
    word_ts = _estimate_word_timestamps(words, len(audio) / sr)

    PADDING_SEC = 0.08 
    print(f"  🔇 Censoring {len(hateful_indices)} word(s) in context: {censored_words}")
    
    for idx in sorted(list(hateful_indices)):
        if idx >= len(word_ts): continue
        ts = word_ts[idx]
        start_sample = int((ts["start"] - PADDING_SEC) * sr)
        end_sample = int((ts["end"] + PADDING_SEC) * sr)
        start_sample, end_sample = max(0, start_sample), min(len(audio), end_sample)
        
        duration = (end_sample - start_sample) / sr
        if duration <= 0: continue
        
        beep = _generate_beep(duration, sr)
        seg_len = end_sample - start_sample
        if len(beep) > seg_len: beep = beep[:seg_len]
        elif len(beep) < seg_len: beep = np.pad(beep, (0, seg_len - len(beep)))
        
        audio[start_sample:end_sample] = beep

    censored_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "censored")
    os.makedirs(censored_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = os.path.join(censored_dir, f"censored_{timestamp}.wav")
    
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(out_path, audio, sr, subtype='PCM_16')
    
    return out_path, censored_words, transcription
