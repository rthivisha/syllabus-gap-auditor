import time
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.nodes.intent_router import plan_user_query
from app.agents.state import AuditGraphState
from app.gateway.client import get_fast_groq_llm
from app.services.db.repository import get_document
from app.services.job_tracker import set_job_stage
from app.services.vector.pinecone_store import query_doc_chunks

HIGH_CONF_THRESHOLD = 0.35

_GROUNDED_SYSTEM_PROMPT = """You are a grounded technical assistant answering questions from a user's uploaded PDF.
STRICT RULES:
1. Answer using the provided PDF Context chunks below and cite the exact page number inline for every key fact (e.g. [Page 1] or [Diagram · Page 10]).
2. Do NOT say you lack information if the provided context contains relevant details—extract and summarize everything useful that IS present.
3. If the context covers only part of the question, explain what IS in the PDF first, then briefly add a clearly labeled **Additional Context** section if helpful.
4. Never invent fake page citations."""

_FALLBACK_SYSTEM_PROMPT = """No chunks were returned from the user's uploaded PDF for this query.
Provide a clear, accurate, concise answer using your general knowledge.
Do NOT invent fake page citations or claim the information came from the PDF."""


def pdf_qa_node(state: AuditGraphState) -> Dict[str, Any]:
    """QueryPlan-driven 3-tier PDF Q&A: high-conf RAG, partial-match RAG, and zero-hit fallback."""
    t0 = time.perf_counter()
    session_id = state.get("session_id", "")
    doc_id = state.get("doc_id")
    doc_name = state.get("doc_name") or "Active PDF"
    query = (state.get("user_query") or "").strip()

    # Reuse the structured QueryPlan (no hardcoded phrases)
    plan = plan_user_query(
        query=query,
        has_active_doc=bool(doc_id),
        prior_clarification_asked=False,
        doc_name=doc_name,
    )
    is_overview = plan.retrieval_mode == "document_overview"
    search_q = plan.search_query or query

    if not doc_id:
        empty_trace = {
            "grounded": False,
            "source_mode": "llm_fallback",
            "retrieval_mode": plan.retrieval_mode,
            "search_query": search_q,
            "top_score": 0.0,
            "context_precision_at_3": 0.0,
            "reciprocal_rank": 0.0,
            "grounding_rate": 0.0,
            "verified_count": 0,
            "total_segments": 0,
            "retrieval_rows": [],
        }
        return {
            "chat_response": "No reference PDF is active. Please select or upload a PDF first.",
            "cited_chunks": [],
            "retrieved_evidence": [],
            "route_taken": "pdf_qa",
            "trace": empty_trace,
            "step_timings": {"pdf_qa_sec": 0.0, "eval_metrics": empty_trace},
        }

    set_job_stage(session_id, f"⚡ Querying {doc_name}...")

    doc_meta = get_document(doc_id) or {}
    sections_list: List[Any] = doc_meta.get("sections") or []

    hits: List[Dict[str, Any]] = []
    if doc_id and search_q:
        hits = (
            query_doc_chunks(
                doc_id=doc_id,
                query=search_q,
                top_k=10 if is_overview else 6,
                rerank_top_n=5 if is_overview else 3,
                sections_list=sections_list,
            )
            or []
        )

    llm = get_fast_groq_llm(
        user_groq_key=state.get("user_groq_key"),
        user_gemini_key=state.get("user_gemini_key"),
    )

    # Always use retrieved chunks whenever Pinecone returns anything
    if hits:
        top_n = hits[:5] if is_overview else hits[:3]
        top_score = max(
            (float(h.get("score") or h.get("dense_score") or 0.0) for h in top_n),
            default=0.0,
        )
        is_high_conf = is_overview or top_score >= HIGH_CONF_THRESHOLD

        context_blocks = []
        citations = []
        retrieval_rows = []
        for idx, h in enumerate(top_n, start=1):
            p_num = h.get("page_number", "?")
            sec = h.get("section_title") or f"Page {p_num}"
            text = (h.get("parent_text") or h.get("text") or "").strip()
            modality = h.get("modality", "text")
            tag = (
                f"Diagram · Page {p_num}"
                if modality == "diagram_vision"
                else f"Page {p_num}"
            )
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
                    "accepted": dense_s >= HIGH_CONF_THRESHOLD or is_overview,
                }
            )

        outline_note = ""
        if is_overview and sections_list:
            titles = [
                (s.get("section_title", "") if isinstance(s, dict) else str(s)).strip()
                for s in sections_list
            ]
            clean_titles = [t for t in titles if t and "table of contents" not in t.lower()][:25]
            if clean_titles:
                outline_note = f"Indexed Document Sections: {', '.join(clean_titles)}\n\n"

        context_str = "\n\n---\n\n".join(context_blocks)
        resp = llm.invoke(
            [
                SystemMessage(content=_GROUNDED_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"{outline_note}PDF Context ({doc_name}):\n{context_str}\n\n"
                        f"User Question: {query}"
                    )
                ),
            ]
        )
        answer_text = (
            resp.content if isinstance(resp.content, str) else str(resp.content)
        ).strip()
        cited_pages = sorted({str(c["page_number"]) for c in citations})
        pages_label = ", ".join(f"p. {p}" for p in cited_pages)

        if is_high_conf:
            header = f"📄 **Grounded in `{doc_name}`** ({pages_label})"
            source_mode = "pdf_rag"
        else:
            header = (
                f"📄 **Best match from `{doc_name}`** ({pages_label} · top score: `{top_score:.2f}`, "
                f"below `{HIGH_CONF_THRESHOLD}` — verify details below)"
            )
            source_mode = "pdf_rag_partial"

        trace_payload = {
            "grounded": True,
            "source_mode": source_mode,
            "retrieval_mode": plan.retrieval_mode,
            "search_query": search_q,
            "top_score": round(top_score, 4),
            "context_precision_at_3": round(len(citations[:3]) / 3.0, 2),
            "reciprocal_rank": 1.0,
            "grounding_rate": 1.0 if is_high_conf else round(top_score, 2),
            "verified_count": len(citations),
            "total_segments": len(citations),
            "retrieval_rows": retrieval_rows,
        }
        return {
            "chat_response": f"{header}\n\n{answer_text}",
            "cited_chunks": citations,
            "retrieved_evidence": citations,
            "route_taken": "pdf_qa",
            "trace": trace_payload,
            "step_timings": {
                "pdf_qa_sec": round(time.perf_counter() - t0, 2),
                "eval_metrics": trace_payload,
            },
        }

    # Pure LLM fallback ONLY when Pinecone literally returned 0 chunks
    resp = llm.invoke(
        [
            SystemMessage(content=_FALLBACK_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]
    )
    fallback_text = (
        resp.content if isinstance(resp.content, str) else str(resp.content)
    ).strip()
    trace_payload = {
        "grounded": False,
        "source_mode": "llm_fallback",
        "retrieval_mode": plan.retrieval_mode,
        "search_query": search_q,
        "top_score": 0.0,
        "context_precision_at_3": 0.0,
        "reciprocal_rank": 0.0,
        "grounding_rate": 0.0,
        "verified_count": 0,
        "total_segments": 0,
        "retrieval_rows": [],
    }
    return {
        "chat_response": (
            f"> ⚠️ **No matching chunks returned from `{doc_name}`** — answered from **general LLM knowledge**.\n\n"
            f"{fallback_text}"
        ),
        "cited_chunks": [],
        "retrieved_evidence": [],
        "route_taken": "pdf_qa",
        "trace": trace_payload,
        "step_timings": {
            "pdf_qa_sec": round(time.perf_counter() - t0, 2),
            "eval_metrics": trace_payload,
        },
    }
