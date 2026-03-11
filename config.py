
# ─────────────────────────────────────────────────────────────────────────────
# Central configuration for the Multimodal PPT RAG Pipeline
#
# LLM     : openai/gpt-oss-20b via HuggingFace Router (groq provider)
# API     : https://router.huggingface.co/v1  (OpenAI-compatible)
# TOKEN   : reads HF_TOKEN or HUGGINGFACE_HUB_TOKEN from .env
# ─────────────────────────────────────────────────────────────────────────────

import os
from dotenv import load_dotenv

# ── Load .env file from project root ─────────────────
load_dotenv()

# ── HUGGINGFACE TOKEN ─────────────────────────────────
# Reads either HF_TOKEN or HUGGINGFACE_HUB_TOKEN from .env
# Both work — whichever you have set is fine
# Get your token at: https://huggingface.co/settings/tokens
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or ""

if not HF_TOKEN:
    print(
        "\n⚠️  WARNING: No HuggingFace token found in .env\n"
        "   Add one of these to your .env file:\n"
        "     HF_TOKEN=hf_xxxxxxxxxxxx\n"
        "   or\n"
        "     HUGGINGFACE_HUB_TOKEN=hf_xxxxxxxxxxxx\n"
        "   Get your token at: https://huggingface.co/settings/tokens\n"
    )

# ─────────────────────────────────────────────────────────────────────────────
# LLM — HuggingFace Router (OpenAI-compatible, no local download)
# ─────────────────────────────────────────────────────────────────────────────

# Model with provider suffix — :groq is fast and confirmed working
LLM_MODEL = "openai/gpt-oss-20b:groq"

# Alternative providers if groq is down:
# LLM_MODEL = "openai/gpt-oss-20b:cerebras"
# LLM_MODEL = "openai/gpt-oss-20b:fireworks-ai"
# LLM_MODEL = "openai/gpt-oss-20b:novita"

# HuggingFace Router base URL (OpenAI-compatible)
HF_BASE_URL = "https://router.huggingface.co/v1"

# ─────────────────────────────────────────────────────────────────────────────
# LOCAL MODELS (no API key needed — lightweight, run on your machine)
# ─────────────────────────────────────────────────────────────────────────────

# Embeddings — ~1.3 GB, runs on CPU
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

# Image captioning — ~1 GB, runs on CPU
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"

# Audio transcription — ~150 MB, runs on CPU
# Options: "tiny" (fastest) | "base" | "small" | "medium" | "large" (best)
WHISPER_MODEL = "base"

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────

PPT_FOLDER       = "./ppts"          # folder containing .pptx files
EXTRACTED_DIR    = "./extracted"     # extracted images / videos / frames
FAISS_INDEX_PATH = "./faiss_index"   # persisted FAISS index directory

# ─────────────────────────────────────────────────────────────────────────────
# GENERATION SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

MAX_NEW_TOKENS     = 512
TEMPERATURE        = 0.3
TOP_P              = 0.9
REPETITION_PENALTY = 1.1

# Not needed anymore — model runs on HF servers, not locally
LOAD_IN_4BIT = False
DEVICE_MAP   = "auto"

# ─────────────────────────────────────────────────────────────────────────────
# CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50

# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

TOP_K_RETRIEVAL = 6

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO
# ─────────────────────────────────────────────────────────────────────────────

KEYFRAME_INTERVAL = 5   # extract one keyframe every N seconds