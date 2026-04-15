"""
Configuration and hyperparameters for the Multi-Task Hate Speech Detection system.
"""
import os
import torch
import unicodedata

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_model.pt")

_ARCHIVE_PATH = r"c:\college\SEM 6\NLP lab\archive (1)\Dataset"
ARCHIVE_DIR = _ARCHIVE_PATH if os.path.exists(_ARCHIVE_PATH) else None
TRAIN_CSV = os.path.join(DATA_DIR, "synthetic_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "synthetic_test.csv")
TEST_DIR = os.path.join(ARCHIVE_DIR, "Testing", "Test1") if ARCHIVE_DIR and os.path.exists(ARCHIVE_DIR) else None

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 128

# Audio Model Configuration
AUDIO_MODEL_NAME = "facebook/wav2vec2-base"
AUDIO_MAX_LENGTH = 16000 * 5  # 5 seconds at 16kHz
AUDIO_SAMPLE_RATE = 16000

# ── Sampling ───────────────────────────────────────────────────────────────────
TRAIN_SAMPLE_SIZE = 2000
TEST_SAMPLE_SIZE = 200

# ── Training (FIX 3 + FIX 10) ─────────────────────────────────────────────────
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2
EPOCHS = 6
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
USE_AMP = torch.cuda.is_available()
LABEL_SMOOTHING = 0.1

# ── Loss weights for multi-task learning (FIX 3) ──────────────────────────────
LAMBDA_TARGET = 0.4
LAMBDA_SPAN = 0.3

# ── Labels ─────────────────────────────────────────────────────────────────────
HATE_LABELS = {0: "not_hateful", 1: "hateful"}
NUM_HATE_LABELS = 2

LANGUAGE_MAP = {
    1: "Arabic", 2: "French", 3: "English", 4: "German",
    5: "Indonesian", 6: "Italian", 7: "Portuguese", 8: "Spanish",
    9: "Turkish", 10: "Russian", 11: "Chinese", 12: "Korean", 13: "Urdu"
}

TARGET_TYPES = ["none", "race", "religion", "gender", "nationality", "other"]
TARGET_LABEL2ID = {t: i for i, t in enumerate(TARGET_TYPES)}
TARGET_ID2LABEL = {i: t for t, i in TARGET_LABEL2ID.items()}
NUM_TARGET_LABELS = len(TARGET_TYPES)

BIO_TAGS = ["O", "B-HATE", "I-HATE"]
BIO_TAG2ID = {t: i for i, t in enumerate(BIO_TAGS)}
BIO_ID2TAG = {i: t for t, i in BIO_TAG2ID.items()}
NUM_BIO_TAGS = len(BIO_TAGS)

SPAN_IGNORE_INDEX = -100

# ── Keyword lists for auto-labeling ────────────────────────────────────────────
HATE_KEYWORDS = {
    "race": ["nigger", "nigga", "niggas", "niggaz", "n***a", "n****r", "n**ga", "ni**a", "negro", "chink", "gook", "spic", "wetback",
             "monkey", "ape", "coon", "savage", "blackie", "darkie",
             "paki", "towelhead", "sand nigger", "dune coon", "porch monkey",
             "raghead", "slant", "zipperhead", "ching chong", "dog eater",
             "half breed", "mutt", "tar baby", "jigaboo", "wigger", "pancake",
             "cracker", "white trash", "redneck", "hillbilly", "niga", "racism", "recisom"],
    "religion": ["muslim", "islam", "jew", "jewish", "hindu", "christian",
                 "quran", "bible", "mosque", "jihad", "infidel", "kafir",
                 "kike", "yid", "christ killer", "raghead", "muzzie", "goat fucker",
                 "cow piss drinker", "piss drinker", "bhakt", "sanghi", "abdul"],
    "gender": ["bitch", "whore", "slut", "hoe", "feminazi", "tranny",
               "faggot", "fag", "dyke", "homo", "sissy", "misogyn",
               "motherfucker", "motherfucking", "fucker", "fuck", "fucking",
               "asshole", "cunt", "dickhead", "bastard", "twat", "pussy",
               "skank", "cum dumpster", "cocksucker", "queer", "lesbo"],
    "nationality": ["immigrant", "refugee", "alien", "foreigner", "deport",
                     "border", "illegal", "migrant", "go back"],
}

TOXIC_WORDS = [
    "hate", "kill", "die", "death", "murder", "destroy", "eliminate",
    "scum", "trash", "garbage", "filth", "filthy", "dirty", "disgusting",
    "stupid", "moron", "dumb", "retard", "loser", "worthless",
    "parasite", "vermin", "pest", "animal", "subhuman", "inferior",
    "terrorist", "thug", "criminal", "violent", "dangerous", "evil",
    "ugly", "fat", "stink", "freak", "creep", "pervert", "sicko",
    "shut up", "go away", "get out", "burn", "rot", "hang",
    "useless", "unwanted", "racism", "racist", "racisim", "recisom",
    "chod", "chodo", "chodunga", "chodne",
    # Hindi Profanity (Romanized) — all common spelling variants
    "chutiya", "chutiye", "chut", "choot",
    "madarchod", "maderchod", "machardhod", "madrachod", "madharchod", "madharcho", "madharchu",
    "madhrchod", "motherchod", "maderchod",
    "behenchod", "bhenchod", "bhencho", "benchod", "bc", "bhadwe", "bhadwa",
    "randi", "raand", "randwa", "rndi", "rand", "geshu",
    "gandu", "gaandu",
    "bhosdike", "bhosadike", "bhosda", "bhosada", "bhosra", "bhosdiwale", "bsdk", "bhosidiwale", "bhosrike", "bhosrika",
    "saala", "saale", "sala", "sale",
    "kamina", "kamine", "kameena", "kameene",
    "haramzada", "haramzade", "harami", "haramkhor",
    "kutte", "kutta", "kutiya", "kutia", "pille", "suwar", "sooar", "jhaatu", "jhatu",
    "betichod", "jhantu", "lode", "laude", "lavde", "bakchod", "bakchodi", "loude", "lawde", "lund", "land", "tatay", "gote",
    "chodu", "chutmarike",
    "teri maa ki chut", "teri ma ki chut", "teri man ki chut",
    "f***", "b****", "s***", "c***", "m*******d", "b*****d", "b*******e",
    # Hindi script
    "चूतिया", "मादरचोद", "बहनचोद", "रण्डी", "रंडी", "गांडू", "भोसड़ीके", "साला", 
    "कमीना", "हरामजादा", "कुत्ते", "कमीने", "हरामी", "गधे", "सूअर", "साले",
    "भोसड़ा", "चूत", "लौड़ा", "लवड़े", "भोसड़ी", "लंड", "झांटू",
    "स्टुपिड", "नॉनसेंस", "बुलशिट"
]

HATE_PHRASES = [
    "teri maa ki chut", "teri ma ki chut", "teri man ki chut",
    "teri ma ka bhosra", "teri maa ka bhosada", "teri maa ka bhosda",
    "teri man ka bhosda", "teri man ka bhosada",
    "madarchod", "madrachod", "madharchod", "madhrchod", "machardhod",
    "madarchod ke bache", "madrachod ke bache", "madharchod ke bache",
    "madarchod ke bacche", "madrachod ke bacche", "madharchod ke bacche",
    "ma chudai", "maa chudao", "ma chuda",
    "randi ke bache", "randi ke bacche", "gandu saale",
    "randi", "behenchod", "bhenchod", "bhosdike",
    "teri maa ki", "teri man ki", "maa chuda", "baap ko mat sikha", "teri bhen ki",
    "mother fucker", "son of a bitch", "piece of shit", "eat shit", "suck my dick",
    "teri mako chod duga", "teri maa ko chod dunga", "teri mako chod dunga",
    "teri maa ko chod duga", "teri ma ko chod duga", "madharchod bhosrike",
    "teri ma ko chodo", "teri maa ko chodo", "teri man ko chodo",
    "teri ma ko chod", "teri maa ko chod", "teri man ko chod",
    "madharchod ke bache", "madharchod ke bacche",
    # STT Edge Cases
    "मदर फ", "मदर चोद",
]

EXCLUSION_PATTERNS = [
    r"not allowed here", r"should (not|never) be (allowed|here|allowed here)",
    r"useless community", r"people from (that|this) community",
    r"get out (of|from) (my|our) country", r"go back to your",
    r"we don't want you", r"you are not welcome", r"cleanse our",
    r"parasite", r"vermin", r"infest", r"cancer to society",
    r"yahan se (niklo|chale jao)", r"allow nahi (hai|hoga)", 
    r"apne desh wapas jao", r"videshi", r"ghuspaitiye",
    r"is community ke log", r"samaj ke liye (kalank|bojh)"
]

# ── Bias Mitigation (FIX 8: Hard Negatives included) ─────────────────────────
NEUTRAL_PHRASES = [
    "jay shree ram", "jai shree ram", "jai shri ram", "jay shri ram",
    "allah hu akbar", "praise god", "hallelujah", "amen",
    "namaste", "sat sri akal", "assalamu alaikum", "valaikkum assalam",
    "peace be upon you", "god bless", "bless you",
    "bharat mata ki jai", "vande mataram",
    # Common greetings — must never be HATEFUL
    "hi", "hii", "hello", "hey", "helo", "heya", "howdy", "greetings",
    "good morning", "good evening", "good afternoon", "good night",
    "how are you", "i am fine", "nice to meet you", "have a nice day",
    "whats up", "what's up", "sup", "ok", "okay", "yes", "no", "bye", "goodbye",
    "thank you", "thanks", "please", "sorry", "excuse me",
    "love you", "i love you", "take care", "stay safe",
    "namaste", "namaskar", "pranaam", "aadab", "salam",
    # Context negatives
    "jay whats up", "whats up jay", "hey jay", "hi jay",
    "jay is good", "i like jay", "jay is my friend", "whats up brother",
    # Hard negatives (look hateful but aren't)
    "i hate bugs in my code", "i hate traffic", "this movie is terrible",
    "that food tastes awful", "i hate mondays", "kill the process",
    "destroy the old database", "eliminate the bug", "burn the midnight oil",
]

# ── SHAP / Explainability ─────────────────────────────────────────────────────
SHAP_NUM_SAMPLES = 20
FAITHFULNESS_TOP_K = [1, 2, 3, 5, 8, 10]

# ── Audio Beep / Censor ───────────────────────────────────────────────────────
BEEP_FREQUENCY = 1000      # Hz – standard censor bleep
BEEP_AMPLITUDE = 0.85      # 0‑1 scale (loud, clearly audible)

# Flat set of every word/phrase that should be bleeped
ALL_HATE_WORDS: set[str] = set()
for _words in HATE_KEYWORDS.values():
    ALL_HATE_WORDS.update(w.lower() for w in _words)
ALL_HATE_WORDS.update(w.lower() for w in TOXIC_WORDS)
ALL_HATE_WORDS.update(p.lower() for p in HATE_PHRASES)

# Build a set of SINGLE-WORD profanity only (exclude common words that
# appear in multi-word phrases like "teri", "ki", "ke", "ka", "maa", "man")
_COMMON_WORDS = {
    "teri", "meri", "uski", "iski", "ki", "ka", "ke", "ko", "se", "me",
    "maa", "ma", "man", "bhen", "bhai", "log", "wapas", "jao", "hai",
    "nahi", "mat", "kya", "yeh", "woh", "hum", "tum", "aap", "aur", "toh",
    "the", "a", "an", "is", "of", "to", "in", "it", "and", "or", "not",
    "son", "go", "back", "get", "out", "shut", "up", "you", "your",
    "should", "never", "allowed", "here", "from", "our", "my", "this", "that",
}

# Only single-word hate terms should trigger beeps (not filler words)
BEEP_WORDS: set[str] = set()
for w in ALL_HATE_WORDS:
    # Normalize to handle different Unicode representations consistently
    word_norm = unicodedata.normalize('NFC', w.lower())
    # Only add single words (no spaces) that are actual profanity
    if " " not in word_norm and word_norm not in _COMMON_WORDS:
        BEEP_WORDS.add(word_norm)

