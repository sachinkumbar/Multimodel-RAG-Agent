# utils.py
# ─────────────────────────────────────────────────────────────────────────────
# Utilities:
#   inspect_index()     — FAISS index stats + content breakdown
#   search_debug()      — raw similarity search with scores
#   evaluate_pipeline() — mini eval set with keyword-match scoring
# ─────────────────────────────────────────────────────────────────────────────

import json
import os
from collections import Counter
from typing import Optional

from langchain_community.vectorstores import FAISS

from config import FAISS_INDEX_PATH


# ── INDEX INSPECTOR ───────────────────────────────────────────────────────────

def inspect_index(vectorstore: FAISS, top_n: int = 20):
    """Print FAISS index statistics and sample entries."""
    print(f"\n{'='*65}")
    print(f"  FAISS INDEX STATS")
    print(f"{'='*65}")
    print(f"  Total vectors : {vectorstore.index.ntotal}")
    print(f"  Dimension     : {vectorstore.index.d}")
    print(f"  Index type    : {type(vectorstore.index).__name__}")

    manifest_path = os.path.join(FAISS_INDEX_PATH, "manifest.json")
    if not os.path.exists(manifest_path):
        print("  (manifest.json not found — run indexing to generate it)")
        return

    with open(manifest_path) as f:
        manifest = json.load(f)

    type_counts = Counter(m["content_type"] for m in manifest)
    ppt_counts  = Counter(m["ppt_name"]     for m in manifest)

    print(f"\n  Documents by content type:")
    for ctype, n in sorted(type_counts.items()):
        bar = "█" * min(n // 2, 40)
        print(f"    {ctype:24s} {n:4d}  {bar}")

    print(f"\n  Documents by PPT:")
    for ppt, n in sorted(ppt_counts.items()):
        print(f"    {ppt:38s} {n:4d}")

    print(f"\n  Sample entries (first {top_n}):")
    for entry in manifest[:top_n]:
        print(
            f"    [{entry['content_type']:22s}] "
            f"slide {entry['slide_num']:2d}  "
            f"{entry['preview'][:70]}"
        )
    print(f"{'='*65}\n")


# ── SIMILARITY SEARCH DEBUG ───────────────────────────────────────────────────

def search_debug(
    vectorstore:  FAISS,
    query:        str,
    k:            int = 5,
    filter_dict:  Optional[dict] = None,
):
    """
    Run a raw FAISS similarity search and display results with scores.
    Useful for tuning retrieval before running the full agent.
    """
    print(f"\n{'─'*65}")
    print(f"🔍  Query  : {query}")
    if filter_dict:
        print(f"    Filter : {filter_dict}")
    print(f"{'─'*65}")

    try:
        if filter_dict:
            results = vectorstore.similarity_search_with_score(query, k=k, filter=filter_dict)
        else:
            results = vectorstore.similarity_search_with_score(query, k=k)
    except Exception as e:
        print(f"⚠️  Search error: {e}  — retrying without filter")
        results = vectorstore.similarity_search_with_score(query, k=k)

    for i, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        print(f"\n  {i}.  Score : {score:.4f}")
        print(f"       Type  : {m.get('content_type','?')}")
        print(f"       PPT   : {m.get('ppt_name','?')}  |  Slide {m.get('slide_num','?')}")
        print(f"       Text  : {doc.page_content[:150].replace(chr(10),' ')}")

    print(f"\n{'─'*65}\n")


# ── MINI EVALUATION ───────────────────────────────────────────────────────────

EVAL_SET = [
    {
        "question":           "What was the APAC revenue growth rate in Q3?",
        "expected_keywords":  ["38", "apac", "growth"],
        "content_filter":     "table",
        "desc":               "Table retrieval — regional revenue",
    },
    {
        "question":           "Which LLM model has the largest context window?",
        "expected_keywords":  ["gemini", "1m", "context"],
        "content_filter":     "table",
        "desc":               "Table retrieval — model comparison",
    },
    {
        "question":           "What does the architecture diagram show?",
        "expected_keywords":  ["pipeline", "rag", "vector"],
        "content_filter":     "image",
        "desc":               "Image caption retrieval",
    },
    {
        "question":           "What are the key AI trends driving change in 2024?",
        "expected_keywords":  ["llm", "ai", "2024"],
        "content_filter":     "text",
        "desc":               "Text retrieval",
    },
    {
        "question":           "What was mentioned about RAG pipelines in the video lecture?",
        "expected_keywords":  ["rag", "pipeline", "retrieval"],
        "content_filter":     "video_transcript",
        "desc":               "Video transcript retrieval",
    },
    {
        "question":           "What is the Q4 product roadmap?",
        "expected_keywords":  ["q4", "crm", "mobile"],
        "content_filter":     None,
        "desc":               "Open retrieval — roadmap",
    },
]


def evaluate_pipeline(agent, verbose: bool = True) -> dict:
    """
    Run the eval set through the full agent and compute keyword-match accuracy.

    Returns:
        {"accuracy": float, "results": list[dict]}
    """
    print(f"\n{'='*65}")
    print(f"  PIPELINE EVALUATION  ({len(EVAL_SET)} questions)")
    print(f"  LLM: HuggingFace Inference API (Mistral-7B)")
    print(f"{'='*65}\n")

    results = []
    passed  = 0

    for i, item in enumerate(EVAL_SET, 1):
        result = agent.query(
            question       = item["question"],
            content_filter = item["content_filter"],
        )
        answer   = result["answer"].lower()
        keywords = item["expected_keywords"]
        hits     = sum(1 for kw in keywords if kw.lower() in answer)
        score    = hits / len(keywords)
        ok       = score >= 0.5

        if ok:
            passed += 1

        results.append({
            "question": item["question"],
            "answer":   result["answer"][:200],
            "score":    score,
            "pass":     ok,
            "steps":    result["steps"],
        })

        if verbose:
            status = "✅ PASS" if ok else "❌ FAIL"
            print(f"  {i}. {status}  [{item['desc']}]")
            print(f"     Q : {item['question']}")
            print(f"     A : {result['answer'][:120].strip()}...")
            print(f"     ⚙️  {' → '.join(result['steps'])}")
            print()

    accuracy = passed / len(EVAL_SET)
    print(f"{'─'*65}")
    print(f"  Result   : {passed}/{len(EVAL_SET)} passed")
    print(f"  Accuracy : {accuracy:.0%}")
    print(f"{'='*65}\n")

    return {"accuracy": accuracy, "results": results}
