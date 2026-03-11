# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Streamlit UI for the Multimodal PPT RAG Pipeline
#
# Run: streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import time
import json
import shutil
import tempfile
from pathlib import Path

import streamlit as st

# ── Page config must be FIRST ─────────────────────────────────────────────────
st.set_page_config(
    page_title="PPT Intelligence",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Add project files to path ─────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from config import PPT_FOLDER, FAISS_INDEX_PATH, LLM_MODEL, EMBEDDING_MODEL
from indexer import FAISSIndexer, DocumentBuilder
from extractor import PPTExtractor
from agent import RAGAgent, load_llm


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* ── ROOT VARS ── */
:root {
    --bg:        #0a0a0f;
    --surface:   #111118;
    --border:    #1e1e2e;
    --accent:    #6c63ff;
    --accent2:   #00d4aa;
    --accent3:   #ff6b6b;
    --text:      #e8e8f0;
    --muted:     #6b6b80;
    --card:      #14141f;
}

/* ── BASE ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp { background-color: var(--bg) !important; }

/* ── HIDE STREAMLIT CHROME ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── HEADER ── */
.app-header {
    padding: 2rem 0 1.5rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.app-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6c63ff 0%, #00d4aa 50%, #ff6b6b 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.1;
}
.app-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.4rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ── CARDS ── */
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.75rem;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: var(--accent); }
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text);
}
.metric-sub {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

/* ── CHAT MESSAGES ── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 1rem 0;
}
.msg-user {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #2a2a4a;
    border-radius: 16px 16px 4px 16px;
    padding: 1rem 1.25rem;
    margin-left: 3rem;
    position: relative;
}
.msg-user::before {
    content: "YOU";
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    color: var(--accent);
    letter-spacing: 0.15em;
    display: block;
    margin-bottom: 0.5rem;
}
.msg-bot {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px 16px 16px 4px;
    padding: 1rem 1.25rem;
    margin-right: 3rem;
    position: relative;
}
.msg-bot::before {
    content: "PPT INTELLIGENCE";
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    color: var(--accent2);
    letter-spacing: 0.15em;
    display: block;
    margin-bottom: 0.5rem;
}
.msg-text {
    font-size: 0.9rem;
    line-height: 1.7;
    color: var(--text);
}

/* ── SOURCE PILLS ── */
.sources-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--border);
}
.source-pill {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    letter-spacing: 0.05em;
}
.pill-text     { background: #1a2a1a; color: #4caf50; border: 1px solid #2a4a2a; }
.pill-table    { background: #1a1a2a; color: #6c63ff; border: 1px solid #2a2a4a; }
.pill-image    { background: #2a1a1a; color: #ff6b6b; border: 1px solid #4a2a2a; }
.pill-video    { background: #2a2a1a; color: #ffc107; border: 1px solid #4a4a2a; }

/* ── STEPS TRACE ── */
.steps-trace {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    margin-top: 0.5rem;
    padding: 0.4rem 0.75rem;
    background: #0d0d15;
    border-radius: 6px;
    border-left: 2px solid var(--accent);
}

/* ── INPUT AREA ── */
.stTextInput input, .stTextArea textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(108, 99, 255, 0.15) !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5a52d5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(108, 99, 255, 0.4) !important;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

/* ── SELECT/RADIO ── */
.stSelectbox select, [data-testid="stSelectbox"] {
    background: var(--card) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}
.stRadio label { color: var(--text) !important; }

/* ── PROGRESS ── */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--accent), var(--accent2)) !important;
}

/* ── DIVIDER ── */
hr { border-color: var(--border) !important; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── INDEX STATUS ── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    padding: 0.3rem 0.75rem;
    border-radius: 20px;
    letter-spacing: 0.05em;
}
.status-ready   { background: #0d2010; color: #4caf50; border: 1px solid #1a4020; }
.status-missing { background: #2a0d0d; color: #ff6b6b; border: 1px solid #4a1a1a; }
.status-loading { background: #1a1a2a; color: #6c63ff; border: 1px solid #2a2a4a; }

/* ── SECTION TITLES ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 0.75rem;
    margin-top: 1.5rem;
}

/* ── SUGGESTION CHIPS ── */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 1rem;
}
.chip {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    padding: 0.35rem 0.85rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    color: var(--muted);
    cursor: pointer;
    transition: all 0.15s;
}
.chip:hover {
    border-color: var(--accent);
    color: var(--accent);
}

/* ── ALERT BOXES ── */
.alert-info {
    background: #0d1020;
    border: 1px solid #1a2040;
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    color: var(--text);
    margin: 0.5rem 0;
}
.alert-success {
    background: #0d1a0d;
    border: 1px solid #1a3a1a;
    border-left: 3px solid var(--accent2);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    color: var(--text);
    margin: 0.5rem 0;
}
.alert-error {
    background: #1a0d0d;
    border: 1px solid #3a1a1a;
    border-left: 3px solid var(--accent3);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    color: var(--text);
    margin: 0.5rem 0;
}

/* ── CONTENT TYPE BADGE ── */
.type-badge {
    display: inline-block;
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-right: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════

def init_state():
    defaults = {
        "messages":    [],
        "agent":       None,
        "vectorstore": None,
        "index_stats": {},
        "indexing":    False,
        "llm_loaded":  False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def index_exists() -> bool:
    return os.path.exists(os.path.join(FAISS_INDEX_PATH, "index.faiss"))

def load_manifest() -> list:
    path = os.path.join(FAISS_INDEX_PATH, "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

def get_index_stats() -> dict:
    manifest = load_manifest()
    if not manifest:
        return {}
    from collections import Counter
    return {
        "total":   len(manifest),
        "by_type": dict(Counter(m["content_type"] for m in manifest)),
        "by_ppt":  dict(Counter(m["ppt_name"]     for m in manifest)),
    }

def pill_class(content_type: str) -> str:
    return {
        "text":             "pill-text",
        "table":            "pill-table",
        "image":            "pill-image",
        "video_transcript": "pill-video",
        "video_frame":      "pill-video",
    }.get(content_type, "pill-text")

def type_icon(content_type: str) -> str:
    return {
        "text":             "📝",
        "table":            "📊",
        "image":            "🖼️",
        "video_transcript": "🎬",
        "video_frame":      "🎞️",
    }.get(content_type, "📄")

@st.cache_resource(show_spinner=False)
def get_vectorstore():
    indexer = FAISSIndexer()
    return indexer.load()

@st.cache_resource(show_spinner=False)
def get_llm():
    return load_llm()

def get_agent():
    if st.session_state.agent is None:
        with st.spinner("🤖 Connecting to HuggingFace Router..."):
            vs  = get_vectorstore()
            llm = get_llm()
            st.session_state.agent       = RAGAgent(vectorstore=vs, llm=llm)
            st.session_state.vectorstore = vs
    return st.session_state.agent


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding: 1rem 0 1.5rem 0; border-bottom: 1px solid #1e1e2e;">
        <div style="font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 800;
                    background: linear-gradient(135deg, #6c63ff, #00d4aa);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                    background-clip: text;">
            PPT Intelligence
        </div>
        <div style="font-family: 'DM Mono', monospace; font-size: 0.65rem;
                    color: #6b6b80; letter-spacing: 0.1em; margin-top: 0.3rem;">
            MULTIMODAL RAG PIPELINE
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── INDEX STATUS ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Index Status</div>', unsafe_allow_html=True)

    if index_exists():
        stats = get_index_stats()
        st.markdown(
            '<span class="status-badge status-ready">● READY</span>',
            unsafe_allow_html=True
        )
        if stats:
            st.markdown(f"""
            <div class="metric-card" style="margin-top:0.75rem;">
                <div class="metric-label">Total Documents</div>
                <div class="metric-value">{stats['total']:,}</div>
                <div class="metric-sub">{len(stats['by_ppt'])} PPT(s) indexed</div>
            </div>
            """, unsafe_allow_html=True)

            # Content type breakdown
            type_icons = {"text":"📝","table":"📊","image":"🖼️","video_transcript":"🎬","video_frame":"🎞️"}
            for ctype, count in sorted(stats["by_type"].items(), key=lambda x: -x[1]):
                icon = type_icons.get(ctype, "📄")
                pct  = int(count / stats["total"] * 100)
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center;
                            padding: 0.3rem 0; border-bottom: 1px solid #1e1e2e;">
                    <span style="font-family:'DM Mono',monospace; font-size:0.7rem; color:#9090a0;">
                        {icon} {ctype}
                    </span>
                    <span style="font-family:'DM Mono',monospace; font-size:0.7rem; color:#6c63ff;">
                        {count}
                    </span>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="status-badge status-missing">○ NO INDEX</span>',
            unsafe_allow_html=True
        )
        st.markdown("""
        <div class="alert-info" style="margin-top:0.75rem;">
            Upload PPTs and click <strong>Build Index</strong> to get started.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── UPLOAD PPTs ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Upload PPTs</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop .pptx files here",
        type=["pptx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded:
        os.makedirs(PPT_FOLDER, exist_ok=True)
        saved = []
        for f in uploaded:
            dest = os.path.join(PPT_FOLDER, f.name)
            with open(dest, "wb") as out:
                out.write(f.read())
            saved.append(f.name)
        st.markdown(f"""
        <div class="alert-success">
            ✅ Saved {len(saved)} file(s) to <code>ppts/</code>
        </div>
        """, unsafe_allow_html=True)

    # ── BUILD INDEX ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-title">Index</div>', unsafe_allow_html=True)

    rebuild = st.checkbox("Force rebuild (re-index all PPTs)", value=False)

    if st.button("⚡ Build Index", use_container_width=True):
        ppt_files = list(Path(PPT_FOLDER).glob("*.pptx")) if os.path.exists(PPT_FOLDER) else []

        if not ppt_files:
            st.markdown("""
            <div class="alert-error">❌ No .pptx files found in <code>ppts/</code> folder.</div>
            """, unsafe_allow_html=True)
        else:
            if rebuild and os.path.exists(FAISS_INDEX_PATH):
                shutil.rmtree(FAISS_INDEX_PATH)

            progress = st.progress(0, text="Starting...")
            status   = st.empty()

            try:
                status.markdown("**📂 Extracting PPT content...**")
                progress.progress(10, text="Extracting...")
                extractor = PPTExtractor()
                slides    = extractor.extract_all(PPT_FOLDER)

                status.markdown("**🖼️ Processing images & videos...**")
                progress.progress(35, text="Captioning images...")
                builder = DocumentBuilder()
                docs    = builder.build(slides)

                status.markdown("**🔤 Embedding with BAAI/bge...**")
                progress.progress(65, text="Embedding documents...")
                indexer     = FAISSIndexer()
                vectorstore = indexer.build_and_save(docs)

                progress.progress(100, text="Done!")
                status.empty()

                # Clear cache so next query loads new index
                get_vectorstore.clear()
                get_llm.clear()
                st.session_state.agent = None

                st.markdown(f"""
                <div class="alert-success">
                    ✅ Index built! <strong>{len(docs)}</strong> documents from
                    <strong>{len(ppt_files)}</strong> PPT(s)
                </div>
                """, unsafe_allow_html=True)
                st.rerun()

            except Exception as e:
                progress.empty()
                status.empty()
                st.markdown(f"""
                <div class="alert-error">❌ Indexing failed: {e}</div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ── FILTER OPTIONS ────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Query Filters</div>', unsafe_allow_html=True)

    stats       = get_index_stats()
    ppt_options = ["All PPTs"] + list(stats.get("by_ppt", {}).keys())
    ppt_filter  = st.selectbox("PPT", ppt_options, label_visibility="collapsed")
    ppt_filter  = None if ppt_filter == "All PPTs" else ppt_filter

    type_options = ["All Types", "text", "table", "image", "video_transcript"]
    type_labels  = ["All Types", "📝 Text", "📊 Table", "🖼️ Image", "🎬 Video"]
    type_idx     = st.selectbox("Content Type", type_labels, label_visibility="collapsed")
    content_filter = None if type_idx == "All Types" else type_options[type_labels.index(type_idx)]

    st.markdown("---")

    # ── MODEL INFO ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Model</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:'DM Mono',monospace; font-size:0.65rem; color:#6b6b80; line-height:1.8;">
        <div>🤖 <span style="color:#6c63ff;">{LLM_MODEL.split(':')[0].split('/')[-1]}</span></div>
        <div>🔤 <span style="color:#00d4aa;">{EMBEDDING_MODEL.split('/')[-1]}</span></div>
        <div>☁️ <span style="color:#9090a0;">HF Router · groq</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── CLEAR CHAT ────────────────────────────────────────────────────────────
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ═══════════════════════════════════════════════════════════════════════════════

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1 class="app-title">PPT Intelligence</h1>
    <div class="app-subtitle">Multimodal RAG · Text · Tables · Images · Video · LangGraph</div>
</div>
""", unsafe_allow_html=True)

# ── NO INDEX WARNING ──────────────────────────────────────────────────────────
if not index_exists():
    st.markdown("""
    <div class="alert-info">
        <strong>👈 Getting Started</strong><br>
        1. Upload your <code>.pptx</code> files using the sidebar<br>
        2. Click <strong>Build Index</strong> to extract and embed all content<br>
        3. Come back here to chat with your presentations
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── SUGGESTION CHIPS ──────────────────────────────────────────────────────────
SUGGESTIONS = [
    "Summarize the presentation",
    "What tables are in the slides?",
    "Describe the diagrams and charts",
    "What are the key statistics?",
    "What does the video cover?",
    "Compare the data across slides",
]

if not st.session_state.messages:
    st.markdown('<div class="section-title">Try asking...</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, suggestion in enumerate(SUGGESTIONS):
        with cols[i % 3]:
            if st.button(suggestion, key=f"sug_{i}", use_container_width=True):
                st.session_state["prefill"] = suggestion
                st.rerun()

# ── CHAT HISTORY ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="msg-user">
            <div class="msg-text">{msg["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Build source pills
        pills_html = ""
        if msg.get("sources"):
            seen  = set()
            pills = []
            for src in msg["sources"]:
                key = src.get("source", "")
                if key not in seen:
                    seen.add(key)
                    ctype = src.get("content_type", "text")
                    icon  = type_icon(ctype)
                    ppt   = src.get("ppt_name", "?")
                    slide = src.get("slide_num", "?")
                    cls   = pill_class(ctype)
                    pills.append(
                        f'<span class="source-pill {cls}">'
                        f'{icon} {ppt} · slide {slide}</span>'
                    )
            if pills:
                pills_html = f'<div class="sources-row">{"".join(pills)}</div>'

        # Build steps trace
        steps_html = ""
        if msg.get("steps"):
            steps_html = f"""
            <div class="steps-trace">
                ⚙ {" → ".join(msg["steps"])}
            </div>
            """

        st.markdown(f"""
        <div class="msg-bot">
            <div class="msg-text">{msg["content"]}</div>
            {pills_html}
            {steps_html}
        </div>
        """, unsafe_allow_html=True)

# ── CHAT INPUT ────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill", "")

with st.container():
    col1, col2 = st.columns([6, 1])
    with col1:
        user_input = st.text_input(
            "Ask anything about your presentations...",
            value=prefill,
            placeholder="e.g. What was the revenue growth in APAC?",
            label_visibility="collapsed",
            key="chat_input",
        )
    with col2:
        send = st.button("Send →", use_container_width=True)

# ── PROCESS QUERY ─────────────────────────────────────────────────────────────
if (send or user_input) and user_input.strip():
    question = user_input.strip()

    # Add user message
    st.session_state.messages.append({
        "role":    "user",
        "content": question,
    })

    # Show thinking state
    with st.spinner("⏳ Thinking..."):
        try:
            agent  = get_agent()
            result = agent.query(
                question       = question,
                ppt_filter     = ppt_filter,
                content_filter = content_filter,
            )

            # Add bot message
            st.session_state.messages.append({
                "role":    "assistant",
                "content": result["answer"],
                "sources": [d.metadata for d in result["context"]],
                "steps":   result["steps"],
            })

        except Exception as e:
            st.session_state.messages.append({
                "role":    "assistant",
                "content": f"❌ Error: {str(e)}",
                "sources": [],
                "steps":   ["error"],
            })

    st.rerun()