import time
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.state import AuditGraphState
from app.gateway.client import get_fast_groq_llm
from app.services.db.repository import get_document
from app.services.job_tracker import set_job_stage
from app.services.vector.pinecone_store import query_doc_chunks

SIM_THRESHOLD = 0.35  # Match your verified golden benchmark threshold

_GROUNDED_SYSTEM_PROMPT = """You are a grounded technical assistant answering questions from a user's uploaded PDF.
STRICT RULES:
1. Answer ONLY using the provided PDF Context chunks below.
2. Cite the exact page number inline for every key fact or concept, e.g. [Page 9] or [Page 15].
3. If the context covers only part of the question, answer that part and state clearly what is not covered in the retrieved pages.
4. Do NOT invent claims, diagrams, or mechanisms not present in the context."""

_FALLBACK_SYSTEM_PROMPT = """The user asked a question that was NOT found in their uploaded PDF.
Provide a clear, accurate, concise answer using your general knowledge.
Do NOT invent fake page citations or claim the information came from the PDF."""


def pdf_qa_node(state: AuditGraphState) -> Dict[str, Any]:
    """Two-path grounded PDF Q&A: strict cited PDF answers vs. honest general LLM fallback."""
    t0 = time.perf_counter()
    session_id = state.get("session_id", "")
    doc_id = state.get("doc_id")
    doc_name = state.get("doc_name") or "Active PDF"
    query = (state.get("user_query") or "").strip()

    if not doc_id:
        return {
            "chat_response": "No reference PDF is active. Please select or upload a PDF first.",
            "cited_chunks": [],
            "retrieved_evidence": [],
            "route_taken": "pdf_qa",
            "trace": {
                "grounded": False,
                "source_mode": "llm_fallback",
                "top_score": 0.0,
                "context_precision_at_3": 0.0,
                "reciprocal_rank": 0.0,
                "grounding_rate": 0.0,
                "verified_count": 0,
                "total_segments": 0,
            },
        }

    set_job_stage(session_id, f"⚡ Querying {doc_name}...")

    doc_meta = get_document(doc_id) or {}
    sections_list: List[Any] = doc_meta.get("sections") or []

    # 1. Retrieve top candidate chunks from Pinecone + FlashRank rerank
    hits: List[Dict[str, Any]] = []
    if doc_id and query:
        hits = query_doc_chunks(
            doc_id=doc_id,
            query=query,
            top_k=8,
            rerank_top_n=3,
            sections_list=sections_list,
        ) or []

    # 2. Check if the top hit passes the BGE cosine grounding threshold (0.35)
    top_score = max(
        (float(h.get("score") or h.get("dense_score") or 0.0) for h in hits),
        default=0.0,
    )
    accepted_hits = [
        h
        for h in hits
        if float(h.get("score") or h.get("dense_score") or 0.0) >= SIM_THRESHOLD
    ]

    llm = get_fast_groq_llm(
        user_groq_key=state.get("user_groq_key"),
        user_gemini_key=state.get("user_gemini_key"),
    )

    # --- PATH A: Grounded in PDF ---
    if accepted_hits:
        context_blocks = []
        citations = []
        retrieval_rows = []
        for idx, h in enumerate(accepted_hits[:3], start=1):
            p_num = h.get("page_number", "?")
            sec = h.get("section_title") or f"Page {p_num}"
            text = (h.get("parent_text") or h.get("text") or "").strip()
            modality = h.get("modality", "text")
            tag = f"Diagram · Page {p_num}" if modality == "diagram_vision" else f"Page {p_num}"
            dense_s = round(float(h.get("score") or h.get("dense_score") or 0.0), 4)
            rerank_s = round(float(h.get("rerank_score") or 0.0), 4)
            context_blocks.append(f"[Source {idx} | {tag} | {sec}]\n{text[:1400]}")
            citations.append(
                {
                    "chunk_id": h.get("chunk_id", ""),
                    "page_number": p_num,
                    "section_title": sec,
                    "text": (h.get("text") or text)[:450],
                    "parent_text": text[:1200],
                    "modality": modality,
                    "score": dense_s,
                    "rerank_score": rerank_s,
                }
            )
            retrieval_rows.append(
                {
                    "segment": f"[Q&A] {sec}",
                    "page": p_num,
                    "dense_score": dense_s,
                    "rerank_score": rerank_s,
                    "accepted": True,
                }
            )

        context_str = "\n\n---\n\n".join(context_blocks)
        resp = llm.invoke(
            [
                SystemMessage(content=_GROUNDED_SYSTEM_PROMPT),
                HumanMessage(content=f"PDF Context ({doc_name}):\n{context_str}\n\nUser Question: {query}"),
            ]
        )
        answer_text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
        cited_pages = sorted({str(c["page_number"]) for c in citations})
        pages_label = ", ".join(f"p. {p}" for p in cited_pages)

        final_reply = (
            f"📄 **Grounded in `{doc_name}`** ({pages_label})\n\n"
            f"{answer_text}"
        )
        trace_payload = {
            "grounded": True,
            "source_mode": "pdf_rag",
            "top_score": round(top_score, 4),
            "context_precision_at_3": round(len(accepted_hits[:3]) / 3.0, 2),
            "reciprocal_rank": 1.0,
            "grounding_rate": 1.0,
            "verified_count": len(accepted_hits[:3]),
            "total_segments": 3,
            "retrieval_rows": retrieval_rows,
        }
        return {
            "chat_response": final_reply,
            "cited_chunks": citations,
            "retrieved_evidence": citations,
            "route_taken": "pdf_qa",
            "trace": trace_payload,
            "step_timings": {
                "pdf_qa_sec": round(time.perf_counter() - t0, 2),
                "eval_metrics": trace_payload,
            },
        }

    # --- PATH B: Not Found in PDF -> Honest General LLM Fallback ---
    resp = llm.invoke(
        [
            SystemMessage(content=_FALLBACK_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]
    )
    fallback_text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
    final_reply = (
        f"> ⚠️ **Not found in `{doc_name}`** — answered from **general LLM knowledge** "
        f"(no passages passed the `{SIM_THRESHOLD}` similarity threshold; top score: `{top_score:.2f}`).\n\n"
        f"{fallback_text}"
    )
    fallback_rows = [
        {
            "segment": f"[Q&A Miss] {h.get('section_title', 'Candidate')}",
            "page": h.get("page_number", 0),
            "dense_score": round(float(h.get("score") or 0.0), 4),
            "rerank_score": round(float(h.get("rerank_score") or 0.0), 4),
            "accepted": False,
        }
        for h in hits[:3]
    ]
    trace_payload = {
        "grounded": False,
        "source_mode": "llm_fallback",
        "top_score": round(top_score, 4),
        "context_precision_at_3": 0.0,
        "reciprocal_rank": 0.0,
        "grounding_rate": 0.0,
        "verified_count": 0,
        "total_segments": 0,
        "retrieval_rows": fallback_rows,
    }
    return {
        "chat_response": final_reply,
        "cited_chunks": [],
        "retrieved_evidence": [],
        "route_taken": "pdf_qa",
        "trace": trace_payload,
        "step_timings": {
            "pdf_qa_sec": round(time.perf_counter() - t0, 2),
            "eval_metrics": trace_payload,
        },
    }
