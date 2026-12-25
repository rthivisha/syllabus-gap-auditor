import json
import re
from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.gateway.client import get_fast_groq_llm


class QueryPlan(BaseModel):
    intent: Literal["pdf_qa", "project_guide", "audit"] = Field(
        description=(
            "pdf_qa: Any question about the uploaded document's content, summary, topics, "
            "concepts, formulas, diagrams, or facts. "
            "project_guide: ONLY questions explicitly asking about THIS web app itself "
            "(Syllabus Gap Audit AI), its codebase, tech stack, LangGraph workflow, or UI. "
            "audit: Requests to analyze/audit/fact-check a YouTube lecture URL."
        )
    )
    retrieval_mode: Literal["specific_lookup", "document_overview"] = Field(
        description=(
            "document_overview: User wants to know what the document is generally about, "
            "its summary, main chapters/topics, purpose, or key takeaways. "
            "specific_lookup: User is asking about a specific concept, term, formula, diagram, "
            "page, or section."
        )
    )
    search_query: str = Field(
        description=(
            "A clean, typo-corrected vector search query optimized for dense retrieval. "
            "For document_overview, expand to terms like 'abstract introduction objective overview summary'. "
            "For specific_lookup, preserve exact technical terms from the user's question."
        )
    )


_ROUTER_SYSTEM_PROMPT = """You are the query planner and router for Syllabus Gap Audit AI.
Given the user's message and whether an active PDF is loaded, return ONLY raw JSON matching this schema:
{
  "intent": "pdf_qa" | "project_guide" | "audit",
  "retrieval_mode": "specific_lookup" | "document_overview",
  "search_query": "<clean typo-corrected dense retrieval query>"
}

Rules:
- `audit`: message contains a YouTube URL or requests auditing a video lecture.
- `project_guide`: ONLY when the user explicitly asks about THIS software application itself (architecture, code, tech stack, LangGraph/Pinecone setup, or how to use the UI).
- `pdf_qa`: everything else when a PDF is active (summaries, typos, definitions, diagrams, formulas, chapters, or domain questions).
- `retrieval_mode`: use `document_overview` when asking what the PDF is generally about/summary/overview/main topics (expand `search_query` to include `abstract introduction objective overview summary`); use `specific_lookup` for specific technical questions (fix typos and preserve technical terms in `search_query`).
- When in doubt and a PDF is active, ALWAYS choose `pdf_qa`."""


def _parse_query_plan(raw_text: str) -> QueryPlan:
    text = (raw_text or "").strip()
    m = re.search(r"(\{[\s\S]*\})", text)
    payload = json.loads(m.group(1) if m else text)
    return QueryPlan.model_validate(payload)


def plan_user_query(
    query: str,
    has_active_doc: bool,
    prior_clarification_asked: bool,
    doc_name: str = "",
) -> QueryPlan:
    """
    Domain-agnostic, zero-keyword query planner (~200ms on Groq).
    Returns intent, retrieval_mode, and a cleaned vector search_query.
    """
    q = (query or "").strip()
    q_low = q.lower()

    if prior_clarification_asked or "youtube.com/" in q_low or "youtu.be/" in q_low:
        return QueryPlan(
            intent="audit",
            retrieval_mode="specific_lookup",
            search_query=q,
        )

    if not has_active_doc:
        return QueryPlan(
            intent="project_guide",
            retrieval_mode="specific_lookup",
            search_query=q,
        )

    try:
        llm = get_fast_groq_llm()
        messages = [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Active PDF: {doc_name or 'Loaded'}\nUser message: {q}"
            ),
        ]
        if hasattr(llm, "with_structured_output"):
            plan = llm.with_structured_output(QueryPlan).invoke(messages)
            if isinstance(plan, QueryPlan):
                return plan
        else:
            resp = llm.invoke(messages)
            raw = resp.content if hasattr(resp, "content") else str(resp)
            return _parse_query_plan(raw)
    except Exception as exc:
        print(f"[ROUTER WARN] Structured planner fallback ({exc})")

    # Safe default when a PDF is active: never drop to project_guide on error
    return QueryPlan(
        intent="pdf_qa",
        retrieval_mode="specific_lookup",
        search_query=q,
    )


def classify_semantic_intent(
    query: str,
    has_active_doc: bool,
    prior_clarification_asked: bool,
) -> str:
    """Backwards-compatible wrapper used by graph.py."""
    return plan_user_query(query, has_active_doc, prior_clarification_asked).intent
