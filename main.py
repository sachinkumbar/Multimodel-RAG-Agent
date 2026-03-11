# main.py
# ─────────────────────────────────────────────────────────────────────────────
# Entry point for the Multimodal PPT RAG Pipeline
#
# Modes:
#   python main.py --mode index          → extract PPTs + build FAISS index
#   python main.py --mode chat           → interactive Q&A chatbot
#   python main.py --mode demo           → run preset demo queries
#   python main.py --mode eval           → run evaluation set
#   python main.py --mode index --chat   → index then immediately chat
#
# Quick start:
#   1. cp .env.example .env  (paste your HF token)
#   2. mkdir ppts && cp *.pptx ppts/
#   3. python main.py --mode index --chat
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import re
import sys

from indexer import FAISSIndexer
from agent   import RAGAgent, load_llm
from utils   import inspect_index, search_debug, evaluate_pipeline
from config  import PPT_FOLDER, FAISS_INDEX_PATH, LLM_MODEL


# ── DEMO QUERIES ──────────────────────────────────────────────────────────────

DEMO_QUERIES = [
    {
        "q":    "What was the APAC revenue growth in Q3?",
        "desc": "Table retrieval",
        "ppt":  None,
        "type": "table",
    },
    {
        "q":    "Describe the RAG architecture diagram",
        "desc": "Image caption retrieval",
        "ppt":  None,
        "type": "image",
    },
    {
        "q":    "What did the presenter say about LLMs and RAG pipelines?",
        "desc": "Video transcript retrieval",
        "ppt":  None,
        "type": "video_transcript",
    },
    {
        "q":    "Compare GPT-4o, Claude 3, and Mistral 7B by cost and MMLU score",
        "desc": "Table retrieval — model comparison",
        "ppt":  None,
        "type": "table",
    },
    {
        "q":    "Summarize the AI trends presentation",
        "desc": "Summarize node (LangGraph routing)",
        "ppt":  "AI_Trends_2024",
        "type": None,
    },
    {
        "q":    "What are the Q4 strategic priorities?",
        "desc": "Text retrieval — roadmap",
        "ppt":  "Business_Strategy_Q3",
        "type": None,
    },
]


# ═══════════════════════════════════════════════════════════════════════════════
# MODES
# ═══════════════════════════════════════════════════════════════════════════════

def run_indexing() -> "FAISS":
    print("\n" + "=" * 65)
    print("  INDEXING MODE")
    print("  Extracting PPTs → building FAISS index")
    print("=" * 65)

    indexer = FAISSIndexer()
    vs      = indexer.load_or_build(PPT_FOLDER)

    print(f"\n✅  Done!")
    print(f"   Vectors : {vs.index.ntotal}")
    print(f"   Index   : {FAISS_INDEX_PATH}")

    inspect_index(vs)
    return vs


def run_demo(agent: RAGAgent):
    print("\n" + "=" * 65)
    print("  DEMO MODE — Running preset queries via HF Inference API")
    print(f"  Model: {LLM_MODEL}")
    print("=" * 65)

    for i, demo in enumerate(DEMO_QUERIES, 1):
        print(f"\n{'─'*65}")
        print(f"  Query {i}: {demo['q']}")
        print(f"  Type   : {demo['desc']}")
        print(f"{'─'*65}")

        result = agent.query(
            question       = demo["q"],
            ppt_filter     = demo["ppt"],
            content_filter = demo["type"],
        )

        print(f"\n📝 ANSWER:\n{result['answer']}")

        print(f"\n🔍 SOURCES ({len(result['context'])} docs):")
        seen = set()
        for doc in result["context"]:
            src = doc.metadata.get("source", "?")
            if src not in seen:
                print(f"   [{doc.metadata.get('content_type','?'):20s}] {src}")
                seen.add(src)

        print(f"\n⚙️  Steps: {' → '.join(result['steps'])}")

    print("\n" + "=" * 65 + "\n")


def run_chat(agent: RAGAgent):
    print("\n" + "=" * 65)
    print("  CHAT MODE — PPT Q&A via HuggingFace Inference API")
    print(f"  Model  : {LLM_MODEL}")
    print("  Type 'exit' to quit | 'inspect' to see index stats")
    print("  Optional flags:")
    print("    --ppt  AI_Trends_2024        filter by PPT name")
    print("    --type table|image|video     filter by content type")
    print("    'summarize ...'              triggers summary node")
    print("=" * 65 + "\n")

    vectorstore = agent.vectorstore

    while True:
        try:
            raw = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not raw:
            continue

        if raw.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        if raw.lower() == "inspect":
            inspect_index(vectorstore)
            continue

        if raw.lower().startswith("search "):
            query = raw[7:].strip()
            search_debug(vectorstore, query)
            continue

        # Parse --ppt and --type flags from inline input
        ppt_filter     = None
        content_filter = None
        question       = raw

        ppt_m = re.search(r"--ppt\s+(\S+)", raw)
        if ppt_m:
            ppt_filter = ppt_m.group(1)
            question   = question.replace(ppt_m.group(0), "").strip()

        type_m = re.search(r"--type\s+(\S+)", raw)
        if type_m:
            content_filter = type_m.group(1)
            question       = question.replace(type_m.group(0), "").strip()

        if not question:
            continue

        print("\n⏳ Querying HuggingFace Inference API...\n")

        result = agent.query(
            question       = question,
            ppt_filter     = ppt_filter,
            content_filter = content_filter,
        )

        print(f"Bot: {result['answer']}\n")
        print(
            f"[{len(result['context'])} docs retrieved | "
            f"Steps: {' → '.join(result['steps'])}]\n"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Multimodal PPT RAG Pipeline (HuggingFace Inference API)"
    )
    parser.add_argument(
        "--mode",
        choices=["index", "chat", "demo", "eval"],
        default="chat",
        help=(
            "index = build FAISS from PPTs | "
            "chat  = interactive Q&A | "
            "demo  = preset queries | "
            "eval  = run evaluation set"
        ),
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start chat mode immediately after indexing",
    )
    args = parser.parse_args()

    vectorstore = None

    # ── INDEXING ──────────────────────────────────────────────────────────────
    if args.mode == "index":
        vectorstore = run_indexing()
        if not args.chat:
            return

    # ── LOAD INDEX ────────────────────────────────────────────────────────────
    if vectorstore is None:
        indexer     = FAISSIndexer()
        vectorstore = indexer.load()

    # ── LOAD LLM (shared) ─────────────────────────────────────────────────────
    llm   = load_llm()
    agent = RAGAgent(vectorstore=vectorstore, llm=llm)

    # ── DISPATCH ──────────────────────────────────────────────────────────────
    if args.mode == "demo":
        run_demo(agent)
    elif args.mode == "eval":
        evaluate_pipeline(agent)
    else:
        # chat mode (or index --chat)
        run_chat(agent)


if __name__ == "__main__":
    main()
