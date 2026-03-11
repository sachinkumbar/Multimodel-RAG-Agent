# 🗂️ Multimodal PPT RAG Pipeline

End-to-end RAG system for `.pptx` files — handles **text, tables, images, and videos**.
Uses **HuggingFace Inference API** for text generation (no GPU required).

---

## Architecture

```
.pptx files
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  extractor.py  —  Extract all content from slides      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │  TEXT    │ │  TABLES  │ │  IMAGES  │ │  VIDEOS  │  │
│  └──────────┘ └──────────┘ └────┬─────┘ └────┬─────┘  │
│                                  │             │        │
│                             BLIP-2 (local) Whisper+CV  │
│                             captions      transcripts  │
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│  indexer.py  —  Embed + store in FAISS                 │
│  BAAI/bge-large-en-v1.5  (local, ~1.3GB)               │
│  FAISS IndexFlatL2  →  saved to ./faiss_index/         │
└────────────────────────┬────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────┐
│  agent.py  —  LangGraph Q&A Agent                      │
│                                                         │
│  router → retrieve → grade    → generate → END         │
│                   ↘ summarize            → END         │
│                                                         │
│  Text generation: HuggingFace Inference API ✅          │
│  Model: mistralai/Mistral-7B-Instruct-v0.2             │
│  (runs on HF servers — no local GPU required)          │
└─────────────────────────────────────────────────────────┘
```

---

## What runs where

| Component | Where | Needs HF Token? |
|-----------|-------|-----------------|
| Text generation (Mistral-7B) | ☁️ HF Inference API | ✅ Yes |
| Grading (relevance judge) | ☁️ HF Inference API | ✅ Yes |
| Embeddings (BAAI/bge-large) | 💻 Local | ❌ No |
| Image captioning (BLIP-2) | 💻 Local | ❌ No |
| Audio transcription (Whisper) | 💻 Local | ❌ No |
| Keyframe extraction (OpenCV) | 💻 Local | ❌ No |
| Vector search (FAISS) | 💻 Local | ❌ No |

---

## File Structure

```
ppt_rag_pipeline/
├── .env.example        ← copy to .env and add your HF token
├── config.py           ← all settings (reads .env automatically)
├── extractor.py        ← PPT → text / tables / images / videos
├── video_processor.py  ← videos → keyframes + transcripts
├── captioner.py        ← images → BLIP-2 captions + table→markdown
├── indexer.py          ← documents → BAAI/bge embeddings → FAISS
├── agent.py            ← LangGraph agent (HF Inference API)
├── utils.py            ← inspect index / debug search / eval
├── main.py             ← CLI entry point
└── requirements.txt
```

---

## Quick Start

### 1. Get your HuggingFace token
1. Go to **https://huggingface.co/settings/tokens**
2. Click **New token → Read**
3. Accept the Mistral model license:
   **https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2**

### 2. Set up the project

```bash
# Install dependencies
pip install -r requirements.txt

# Set your token
cp .env.example .env
# Edit .env → paste your token:  HUGGINGFACE_HUB_TOKEN=hf_xxxx

# Add your PPT files
mkdir ppts
cp your_presentations/*.pptx ppts/
```

### 3. Run

```bash
# Build FAISS index (one time)
python main.py --mode index

# Start chatting
python main.py --mode chat

# Or do both in one command
python main.py --mode index --chat
```

---

## Chat Usage

```
You: What was APAC revenue growth in Q3?
Bot: According to the Q3 table, APAC grew 38.9% QoQ...

You: Describe the architecture diagram
Bot: The image shows a RAG pipeline with five stages...

You: What did the presenter say about RAG?
Bot: In the video, the presenter explained that RAG pipelines are...

You: summarize the AI trends presentation
Bot: 1. Main Topic: AI in 2024...  (→ uses summarize node)

# Inline filters:
You: --ppt AI_Trends_2024 summarize the slides
You: --type table compare models by cost

# Debug commands:
You: inspect          → shows FAISS index stats
You: search <query>   → raw similarity search with scores
```

---

## CLI Modes

| Mode | Command | What it does |
|------|---------|--------------|
| Index | `python main.py --mode index` | Extract PPTs + build FAISS |
| Chat | `python main.py --mode chat` | Interactive Q&A |
| Demo | `python main.py --mode demo` | 6 preset queries |
| Eval | `python main.py --mode eval` | Run eval set + accuracy |
| Both | `python main.py --mode index --chat` | Index then chat |

---

## LangGraph Agent Nodes

| Node | What it does |
|------|-------------|
| `router` | Detects summary intent, PPT name mentions, content type hints |
| `retrieve` | FAISS similarity search with optional metadata filters |
| `grade` | HF API call: binary YES/NO relevance judge per doc |
| `generate` | HF API call: grounded answer from context |
| `summarize` | HF API call: structured summary (bullets + stats) |

---

## Configuration (`config.py`)

| Setting | Default | Notes |
|---------|---------|-------|
| `HF_TOKEN` | from `.env` | Required for LLM API calls |
| `LLM_MODEL` | `Mistral-7B-Instruct-v0.2` | Change to any HF text-gen model |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | Local embeddings |
| `CAPTION_MODEL` | `blip-image-captioning-base` | Local image captions |
| `WHISPER_MODEL` | `base` | `tiny` for speed, `small` for accuracy |
| `TOP_K_RETRIEVAL` | `6` | Docs retrieved per query |
| `CHUNK_SIZE` | `500` | Text chunk size |
| `KEYFRAME_INTERVAL` | `5` | Seconds between video frames |

---

## Swapping the LLM

To use a different model, change `LLM_MODEL` in `config.py`:

```python
# config.py
LLM_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"   # LLaMA 3
LLM_MODEL = "google/flan-t5-xxl"                     # Flan-T5
LLM_MODEL = "HuggingFaceH4/zephyr-7b-beta"           # Zephyr
```

All models must support the **text-generation** task on HF Inference API.

---

## HF Free Tier Limits

The free HuggingFace Inference API tier is rate-limited to ~10 requests/minute.
For production use, upgrade to the **Inference Endpoints** paid tier.
