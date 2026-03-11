
# ─────────────────────────────────────────────────────────────────────────────
# LangGraph RAG Agent
#
# TEXT GENERATION  →  openai/gpt-oss-20b via HuggingFace Router (groq)
#                     Uses OpenAI-compatible API — no local download
# EMBEDDINGS       →  BAAI/bge-large  (local)
# IMAGE CAPTIONS   →  BLIP-2          (local)
# AUDIO            →  Whisper         (local)
#
# LangGraph flow:
#   router → retrieve → grade    → generate → END
#                    ↘ summarize            → END
# ─────────────────────────────────────────────────────────────────────────────

import re
from typing import TypedDict, Optional, Annotated, List
from operator import add

from openai import OpenAI
from langchain_core.language_models.llms import LLM
#from langchain.schema import Document
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END

from config import (
    LLM_MODEL,
    HF_TOKEN,
    HF_BASE_URL,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    TOP_K_RETRIEVAL,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LLM WRAPPER — OpenAI-compatible HuggingFace Router
# ═══════════════════════════════════════════════════════════════════════════════

class HFInferenceLLM(LLM):
    """
    LangChain-compatible LLM wrapper using the HuggingFace Router
    with OpenAI-compatible API.

    Works with: openai/gpt-oss-20b:groq and any other
    HF-hosted model with a provider suffix.

    No local download — model runs on HF/provider servers.
    Requires HF_TOKEN in .env
    """
    model:       str
    token:       str
    base_url:    str
    max_tokens:  int   = 512
    temperature: float = 0.3

    @property
    def _llm_type(self) -> str:
        return "huggingface_router"

    def _call(
        self,
        prompt: str,
        stop:   Optional[List[str]] = None,
        **kwargs,
    ) -> str:
        """Send prompt to HF Router and return response text."""
        client = OpenAI(
            base_url=self.base_url,
            api_key=self.token,
        )
        completion = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return completion.choices[0].message.content


# ═══════════════════════════════════════════════════════════════════════════════
# 2. LLM LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_llm() -> HFInferenceLLM:
    """
    Connect to openai/gpt-oss-20b via HuggingFace Router (groq provider).

    No GPU, no download, no local model needed.
    Just your HF_TOKEN in .env and an internet connection.

    If groq provider is down, change LLM_MODEL in config.py to:
        "openai/gpt-oss-20b:cerebras"
        "openai/gpt-oss-20b:fireworks-ai"
        "openai/gpt-oss-20b:novita"
    """
    print(f"\n{'='*60}")
    print(f"  HuggingFace Router  (OpenAI-compatible API)")
    print(f"  Model   : {LLM_MODEL}")
    print(f"  URL     : {HF_BASE_URL}")
    print(f"  Token   : {HF_TOKEN[:8]}{'*' * max(0, len(HF_TOKEN) - 8)}")
    print(f"{'='*60}\n")

    llm = HFInferenceLLM(
        model=LLM_MODEL,
        token=HF_TOKEN,
        base_url=HF_BASE_URL,
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )

    print("✅  LLM ready — no local download needed\n")
    return llm


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AGENT STATE
# ═══════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    question:       str                   # original user query
    context:        list[Document]        # retrieved documents from FAISS
    answer:         str                   # final generated answer
    needs_summary:  bool                  # True → route to summarize node
    ppt_filter:     Optional[str]         # restrict search to one PPT name
    content_filter: Optional[str]         # restrict to one content type
    steps:          Annotated[list, add]  # execution trace for debugging


# ═══════════════════════════════════════════════════════════════════════════════
# 4. RAG AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class RAGAgent:
    """
    LangGraph RAG agent for querying multimodal PPT content.

    LangGraph nodes:
        router     — detect intent: summary / Q&A / content type / PPT filter
        retrieve   — FAISS similarity search with optional metadata filters
        grade      — LLM-as-judge: drop irrelevant docs
        generate   — grounded answer from context
        summarize  — structured slide summary

    Usage:
        agent  = RAGAgent(vectorstore)
        result = agent.query("What was APAC revenue growth?")
        print(result["answer"])
    """

    def __init__(
        self,
        vectorstore: FAISS,
        llm:         Optional[HFInferenceLLM] = None,
    ):
        self.vectorstore = vectorstore
        self.llm         = llm or load_llm()
        self.graph       = self._build_graph()

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def query(
        self,
        question:       str,
        ppt_filter:     Optional[str] = None,
        content_filter: Optional[str] = None,
    ) -> dict:
        """
        Ask a question over the indexed PPT content.

        Args:
            question       : natural language question
            ppt_filter     : optional PPT name e.g. "AI_Trends_2024"
            content_filter : optional type — "text" | "table" | "image"
                             | "video_transcript" | "video_frame"

        Returns:
            {
                "answer":  str,
                "context": list[Document],
                "steps":   list[str],
            }
        """
        result = self.graph.invoke({
            "question":       question,
            "context":        [],
            "answer":         "",
            "needs_summary":  False,
            "ppt_filter":     ppt_filter,
            "content_filter": content_filter,
            "steps":          [],
        })
        return {
            "answer":  result["answer"],
            "context": result["context"],
            "steps":   result["steps"],
        }

    # ── GRAPH BUILDER ─────────────────────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        g = StateGraph(AgentState)

        g.add_node("router",    self._router_node)
        g.add_node("retrieve",  self._retrieve_node)
        g.add_node("grade",     self._grade_node)
        g.add_node("generate",  self._generate_node)
        g.add_node("summarize", self._summarize_node)

        g.set_entry_point("router")
        g.add_edge("router", "retrieve")

        g.add_conditional_edges(
            "retrieve",
            lambda state: "summarize" if state["needs_summary"] else "grade",
            {
                "grade":     "grade",
                "summarize": "summarize",
            },
        )

        g.add_edge("grade",     "generate")
        g.add_edge("generate",  END)
        g.add_edge("summarize", END)

        return g.compile()

    # ═══════════════════════════════════════════════════════════════════════════
    # NODES
    # ═══════════════════════════════════════════════════════════════════════════

    def _router_node(self, state: AgentState) -> dict:
        """
        Analyse question and set routing flags.
        Detects summary intent, PPT name, and content type.
        """
        q = state["question"].lower()

        # Summary detection
        summary_keywords = [
            "summarize", "summary", "overview", "outline",
            "what is in", "tell me about", "main points",
            "give me an overview", "what does this cover",
        ]
        needs_summary = any(kw in q for kw in summary_keywords)

        # PPT name auto-detection
        ppt_filter = state.get("ppt_filter")
        if not ppt_filter:
            m = re.search(
                r'\b(ai[\s_]?trends|business[\s_]?strategy|q[1-4][\s_]?20\d\d)\b',
                q, re.IGNORECASE,
            )
            if m:
                ppt_filter = m.group(0).strip().replace(" ", "_")

        # Content type auto-detection
        content_filter = state.get("content_filter")
        if not content_filter:
            if any(w in q for w in ["table", "data", "statistics", "numbers", "rows"]):
                content_filter = "table"
            elif any(w in q for w in ["image", "picture", "diagram", "chart", "figure", "graph"]):
                content_filter = "image"
            elif any(w in q for w in ["video", "said", "spoke", "lecture", "presenter", "audio"]):
                content_filter = "video_transcript"

        return {
            "needs_summary":  needs_summary,
            "ppt_filter":     ppt_filter,
            "content_filter": content_filter,
            "steps": [
                f"router → summary={needs_summary} | "
                f"ppt={ppt_filter or 'all'} | "
                f"type={content_filter or 'all'}"
            ],
        }

    def _retrieve_node(self, state: AgentState) -> dict:
        """
        FAISS similarity search with optional metadata filters.
        Falls back to unfiltered search if no results found.
        """
        question       = state["question"]
        ppt_filter     = state.get("ppt_filter")
        content_filter = state.get("content_filter")

        filter_dict = {}
        if ppt_filter:
            filter_dict["ppt_name"]     = ppt_filter
        if content_filter:
            filter_dict["content_type"] = content_filter

        docs = []
        try:
            docs = self.vectorstore.similarity_search(
                question,
                k=TOP_K_RETRIEVAL,
                filter=filter_dict if filter_dict else None,
            )
        except Exception as e:
            print(f"    ⚠️  Filtered search failed ({e}) — retrying unfiltered")

        # Fallback to unfiltered if nothing found
        if not docs:
            try:
                docs = self.vectorstore.similarity_search(
                    question,
                    k=TOP_K_RETRIEVAL,
                )
            except Exception as e:
                print(f"    ⚠️  Search failed: {e}")

        return {
            "context": docs,
            "steps":   [
                f"retrieve → {len(docs)} docs "
                f"(filter={filter_dict if filter_dict else 'none'})"
            ],
        }

    def _grade_node(self, state: AgentState) -> dict:
        """
        LLM-as-judge: calls gpt-oss-20b via HF Router to grade relevance.
        Keeps docs scored YES. Falls back to top-4 if all filtered out.
        """
        question = state["question"]
        docs     = state["context"]

        grade_prompt = PromptTemplate.from_template(
            "Is the following document relevant to answer the question?\n\n"
            "Question: {question}\n\n"
            "Document: {doc}\n\n"
            "Reply with only YES or NO."
        )

        graded = []
        for doc in docs:
            try:
                response = self.llm.invoke(
                    grade_prompt.format(
                        question=question,
                        doc=doc.page_content[:400],
                    )
                )
                if "YES" in response.upper()[:30]:
                    graded.append(doc)
            except Exception:
                graded.append(doc)  # keep on error

        # Keep at least 2 docs
        final_docs = graded if len(graded) >= 2 else docs[:4]

        return {
            "context": final_docs,
            "steps":   [f"grade → {len(graded)}/{len(docs)} docs passed"],
        }

    def _generate_node(self, state: AgentState) -> dict:
        """
        Grounded answer generation via gpt-oss-20b (HF Router).
        Answers strictly from retrieved context.
        """
        question    = state["question"]
        context_str = self._format_context(state["context"])

        prompt = (
            "You are a helpful assistant answering questions about "
            "PowerPoint presentation content.\n\n"
            "Use ONLY the context provided below to answer the question. "
            "If the answer is not in the context, say: "
            "'I don't have enough information to answer that.'\n\n"
            f"CONTEXT:\n{context_str}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER:"
        )

        answer = self.llm.invoke(prompt)

        return {
            "answer": answer.strip(),
            "steps":  [f"generate → answer from {len(state['context'])} docs"],
        }

    def _summarize_node(self, state: AgentState) -> dict:
        """
        Structured slide summary via gpt-oss-20b (HF Router).
        Triggered when query intent is summarize / overview / outline.
        """
        context_str = self._format_context(state["context"])
        question    = state["question"]

        prompt = (
            "You are a helpful assistant summarizing PowerPoint slides.\n\n"
            f"SLIDES CONTENT:\n{context_str}\n\n"
            f"REQUEST: {question}\n\n"
            "Provide a structured summary with:\n"
            "1. Main Topic\n"
            "2. Key Points (bullet list)\n"
            "3. Important Data or Statistics\n"
            "4. Conclusions\n\n"
            "SUMMARY:"
        )

        answer = self.llm.invoke(prompt)

        return {
            "answer": answer.strip(),
            "steps":  [f"summarize → summary from {len(state['context'])} docs"],
        }

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _format_context(self, docs: list[Document]) -> str:
        """Format retrieved docs into a labelled context block for the LLM."""
        if not docs:
            return "No relevant documents found."

        parts = []
        for i, doc in enumerate(docs, 1):
            m     = doc.metadata
            label = (
                f"[{m.get('content_type', '?').upper()} | "
                f"{m.get('ppt_name', '?')} | "
                f"Slide {m.get('slide_num', '?')}]"
            )
            parts.append(f"{i}. {label}\n{doc.page_content}")

        return "\n\n".join(parts)