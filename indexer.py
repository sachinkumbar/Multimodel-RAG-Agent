
# ─────────────────────────────────────────────────────────────────────────────
# Converts extracted slide content → LangChain Documents
# Embeds with BAAI/bge-large (local, no API key needed)
# Stores in a persistent FAISS vector store
# ─────────────────────────────────────────────────────────────────────────────

import os
import json

import torch
# from langchain.schema import Document
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL, FAISS_INDEX_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, PPT_FOLDER,
)
from extractor import PPTExtractor, SlideContent
from captioner import ImageCaptioner, table_to_markdown
from video_processor import VideoProcessor


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

class DocumentBuilder:
    """
    Converts SlideContent objects → LangChain Documents for all 4 content types.
    - Text     : chunked with RecursiveCharacterTextSplitter
    - Tables   : converted to markdown
    - Images   : auto-captioned with BLIP (local)
    - Videos   : Whisper transcripts + BLIP keyframe captions (local)
    """

    def __init__(self):
        self.splitter        = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.captioner       = ImageCaptioner()
        self.video_processor = VideoProcessor()

    def build(self, slides: list[SlideContent]) -> list[Document]:
        """Convert all slides to LangChain Documents."""
        all_docs = []

        for slide in slides:
            base_meta = {
                "ppt_name":    slide.ppt_name,
                "slide_num":   slide.slide_num,
                "slide_title": slide.slide_title or f"Slide {slide.slide_num}",
            }
            all_docs.extend(self._text_docs(slide,  base_meta))
            all_docs.extend(self._table_docs(slide, base_meta))
            all_docs.extend(self._image_docs(slide, base_meta))
            all_docs.extend(self._video_docs(slide, base_meta))

        print(f"\n📄  Total documents built: {len(all_docs)}")
        self._summary(all_docs)
        return all_docs

    # ── TEXT ──────────────────────────────────────────────────────────────────

    def _text_docs(self, slide: SlideContent, meta: dict) -> list[Document]:
        if not slide.texts:
            return []
        chunks = self.splitter.split_text("\n".join(slide.texts))
        return [
            Document(
                page_content=chunk,
                metadata={
                    **meta,
                    "content_type": "text",
                    "chunk_index":  i,
                    "source":       f"{slide.ppt_name}_s{slide.slide_num}_text_{i}",
                }
            )
            for i, chunk in enumerate(chunks)
        ]

    # ── TABLES ────────────────────────────────────────────────────────────────

    def _table_docs(self, slide: SlideContent, meta: dict) -> list[Document]:
        docs = []
        for idx, rows in enumerate(slide.tables):
            md = table_to_markdown(rows)
            if not md:
                continue
            docs.append(Document(
                page_content=(
                    f"[TABLE — {slide.ppt_name}, Slide {slide.slide_num}]\n{md}"
                ),
                metadata={
                    **meta,
                    "content_type": "table",
                    "table_index":  idx,
                    "source":       f"{slide.ppt_name}_s{slide.slide_num}_table_{idx}",
                }
            ))
        return docs

    # ── IMAGES ────────────────────────────────────────────────────────────────

    def _image_docs(self, slide: SlideContent, meta: dict) -> list[Document]:
        if not slide.image_paths:
            return []
        print(f"    🖼️   Captioning {len(slide.image_paths)} image(s) — slide {slide.slide_num}")
        captions = self.captioner.caption_batch(slide.image_paths)
        return [
            Document(
                page_content=(
                    f"[IMAGE — {slide.ppt_name}, Slide {slide.slide_num}]\n"
                    f"Caption: {caption}"
                ),
                metadata={
                    **meta,
                    "content_type": "image",
                    "image_path":   img_path,
                    "source":       f"{slide.ppt_name}_s{slide.slide_num}_img_{i}",
                }
            )
            for i, (img_path, caption) in enumerate(zip(slide.image_paths, captions))
        ]

    # ── VIDEOS ────────────────────────────────────────────────────────────────

    def _video_docs(self, slide: SlideContent, meta: dict) -> list[Document]:
        docs = []
        for video_path in slide.video_paths:
            vdata = self.video_processor.process(video_path)

            # Transcript chunks
            if vdata.transcript:
                for i, chunk in enumerate(self.splitter.split_text(vdata.transcript)):
                    docs.append(Document(
                        page_content=(
                            f"[VIDEO TRANSCRIPT — {slide.ppt_name}, Slide {slide.slide_num}]\n"
                            f"{chunk}"
                        ),
                        metadata={
                            **meta,
                            "content_type": "video_transcript",
                            "video_path":   video_path,
                            "chunk_index":  i,
                            "source":       f"{slide.ppt_name}_s{slide.slide_num}_transcript_{i}",
                        }
                    ))

            # Keyframe captions
            if vdata.keyframe_paths:
                print(f"    🎬  Captioning {len(vdata.keyframe_paths)} keyframes")
                frame_captions = self.captioner.caption_batch(vdata.keyframe_paths)
                for i, (fp, cap) in enumerate(zip(vdata.keyframe_paths, frame_captions)):
                    docs.append(Document(
                        page_content=(
                            f"[VIDEO FRAME — {slide.ppt_name}, Slide {slide.slide_num}]\n"
                            f"Frame caption: {cap}"
                        ),
                        metadata={
                            **meta,
                            "content_type": "video_frame",
                            "frame_path":   fp,
                            "video_path":   video_path,
                            "source":       f"{slide.ppt_name}_s{slide.slide_num}_frame_{i}",
                        }
                    ))
        return docs

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _summary(self, docs: list[Document]):
        from collections import Counter
        for ctype, n in sorted(Counter(d.metadata["content_type"] for d in docs).items()):
            print(f"   {ctype:22s}: {n:4d} docs")


# ═══════════════════════════════════════════════════════════════════════════════
# FAISS INDEXER
# ═══════════════════════════════════════════════════════════════════════════════

class FAISSIndexer:
    """
    Embeds documents with BAAI/bge-large (local) and stores in FAISS.
    No HF API key required for embeddings — only for LLM text generation.

    Usage:
        indexer = FAISSIndexer()
        db = indexer.load_or_build("./ppts")   # auto-detects first run
    """

    def __init__(self):
        print(f"\n🔤  Loading embedding model: {EMBEDDING_MODEL}  (local)")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,   # cosine similarity via dot product
                "batch_size": 32,
            },
        )
        print(f"  ✅  Embeddings ready on {device}")
        self.index_path = FAISS_INDEX_PATH

    def build_and_save(self, docs: list[Document]) -> FAISS:
        """Embed documents and persist FAISS index."""
        print(f"\n⚙️   Building FAISS index for {len(docs)} documents...")

        vectorstore = None
        batch_size  = 64

        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            n     = i // batch_size + 1
            total = (len(docs) - 1) // batch_size + 1
            print(f"   Embedding batch {n}/{total}  ({len(batch)} docs)...")

            if vectorstore is None:
                vectorstore = FAISS.from_documents(batch, self.embeddings)
            else:
                vectorstore.merge_from(
                    FAISS.from_documents(batch, self.embeddings)
                )

        os.makedirs(self.index_path, exist_ok=True)
        vectorstore.save_local(self.index_path)

        print(f"\n✅  FAISS index saved  →  {self.index_path}")
        print(f"   Total vectors : {vectorstore.index.ntotal}")

        self._save_manifest(docs)
        return vectorstore

    def load(self) -> FAISS:
        """Load existing FAISS index from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(
                f"No FAISS index at '{self.index_path}'. Run indexing first:\n"
                "  python main.py --mode index"
            )
        print(f"📥  Loading FAISS index from {self.index_path}...")
        vs = FAISS.load_local(
            self.index_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"  ✅  Loaded {vs.index.ntotal} vectors")
        return vs

    def load_or_build(self, ppt_folder: str = PPT_FOLDER) -> FAISS:
        """Load existing index or build from scratch (first-run detection)."""
        if os.path.exists(os.path.join(self.index_path, "index.faiss")):
            print("♻️   Existing FAISS index found — loading...")
            return self.load()

        print("🆕  No index found — building from PPT files...")
        slides = PPTExtractor().extract_all(ppt_folder)
        docs   = DocumentBuilder().build(slides)
        return self.build_and_save(docs)

    def _save_manifest(self, docs: list[Document]):
        manifest = [
            {
                "id":           i,
                "content_type": d.metadata.get("content_type", ""),
                "ppt_name":     d.metadata.get("ppt_name", ""),
                "slide_num":    d.metadata.get("slide_num", 0),
                "source":       d.metadata.get("source", ""),
                "preview":      d.page_content[:120].replace("\n", " "),
            }
            for i, d in enumerate(docs)
        ]
        path = os.path.join(self.index_path, "manifest.json")
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"   Manifest     : {path}")
