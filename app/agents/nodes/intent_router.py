from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.gateway.client import get_fast_groq_llm


class IntentClassification(BaseModel):
    intent: Literal["pdf_qa", "project_guide", "audit"] = Field(
        description=(
            "pdf_qa: Any question about concepts, topics, chapters, formulas, diagrams, or facts "
            "that could be inside an uploaded reference document/textbook/syllabus. "
            "project_guide: ONLY questions explicitly asking about THIS software application "
            "(Syllabus Gap Audit AI), its codebase, tech stack, LangGraph workflow, or how to use the app. "
            "audit: Requests to analyze/audit/fact-check a YouTube lecture URL."
        )
    )


_ROUTER_SYSTEM_PROMPT = """You are the intent router for Syllabus Gap Audit AI.
Classify the user's message into EXACTLY ONE intent:
- `audit`: The message contains a YouTube URL or asks to audit/compare a video lecture.
- `project_guide`: The user is explicitly asking about THIS web app itself (its architecture, tech stack, LangGraph/Pinecone setup, or how to use the interface).
- `pdf_qa`: Everything else when a reference document is active—including technical concepts, definitions, math formulas, diagrams, chapters, or domain questions (e.g., "tell me about decoder in transformer", "explain integration by parts", "what is LoRA").

When in doubt and a reference PDF is active, ALWAYS choose `pdf_qa`."""


def classify_semantic_intent(
    query: str,
    has_active_doc: bool,
    prior_clarification_asked: bool,
) -> str:
    """
    Domain-agnostic intent classifier using structured Pydantic output on Groq.
    Zero hardcoded topic keywords; safely defaults to 'pdf_qa' whenever a PDF is active.
    """
    q = (query or "").strip()
    q_low = q.lower()

    # 1. Deterministic Video Audit check
    if prior_clarification_asked or "youtube.com/" in q_low or "youtu.be/" in q_low:
        return "audit"

    # 2. If no PDF is active yet, route to project_guide so the app can onboard the user
    if not has_active_doc:
        return "project_guide"

    # 3. Fast structured LLM classification (~200ms on Groq)
    try:
        llm = get_fast_groq_llm()
        structured_llm = llm.with_structured_output(IntentClassification)
        result = structured_llm.invoke(
            [
                SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=q),
            ]
        )
        if result and result.intent in ("pdf_qa", "project_guide", "audit"):
            return result.intent
    except Exception:
        # Fallback to plain text if structured output isn't supported by the active model
        try:
            llm = get_fast_groq_llm()
            resp = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "Reply with ONLY ONE word: PROJECT (asking about this software app itself) "
                            "or PDF (any concept, topic, formula, diagram, or question about the uploaded document)."
                        )
                    ),
                    HumanMessage(content=q),
                ]
            )
            label = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip().upper()
            return "project_guide" if "PROJECT" in label else "pdf_qa"
        except Exception:
            pass

    # 4. Safe production default when a document is active: ALWAYS search the PDF
    return "pdf_qa"
