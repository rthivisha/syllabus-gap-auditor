import time
from typing import Any, Dict, List

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.nodes.grounding import match_citation, normalize_citation_records
from app.agents.state import AuditGraphState
from app.gateway.client import get_fast_groq_llm
from app.services.job_tracker import set_job_stage
from app.services.retrieval.embedding import embed_texts


class CoveredItem(BaseModel):
    topic_title: str
    pdf_page: int
    video_timestamp: str
    coverage_depth: str = Field(description="'in_depth' or 'surface_mention'")
    comparison_note: str


class OmittedItem(BaseModel):
    topic_title: str
    pdf_section: str
    pdf_page: int
    missing_explanation: str
    exact_pdf_quote: str
    closest_video_timestamp: str = Field(
        default="No related timestamp in video",
        description="Only set if similarity >= 0.55; otherwise 'No related timestamp in video'",
    )


class BidirectionalAuditReport(BaseModel):
    domain_aligned: bool
    video_domain_summary: str
    pdf_domain_summary: str
    covered_or_partial: List[CoveredItem] = Field(default_factory=list)
    omitted_topics: List[OmittedItem] = Field(default_factory=list)
    video_only_insights: List[str] = Field(default_factory=list)


def _compute_p90_alignment(
    video_windows: List[Dict[str, Any]],
    pdf_chunks: List[Dict[str, Any]],
) -> tuple[float, np.ndarray]:
    """Computes P90 cosine similarity matrix between video windows and retrieved PDF chunks."""
    v_texts = [
        str(w.get("combined_text") or w.get("speech_text") or "").strip()
        for w in video_windows
    ]
    p_texts = [
        str(c.get("text") or c.get("parent_text") or c.get("summary") or "").strip()
        for c in pdf_chunks
    ]

    v_texts = [t for t in v_texts if t]
    p_texts = [t for t in p_texts if t]
    if not v_texts or not p_texts:
        return 0.0, np.zeros((0, 0), dtype=np.float32)

    v_vecs = np.asarray(
        embed_texts(v_texts[:40], is_query=False, batch_size=32), dtype=np.float32
    )
    p_vecs = np.asarray(
        embed_texts(p_texts[:40], is_query=False, batch_size=32), dtype=np.float32
    )

    sim_matrix = np.matmul(p_vecs, v_vecs.T)
    max_per_chunk = np.max(sim_matrix, axis=1)
    p90 = float(np.percentile(max_per_chunk, 90)) if len(max_per_chunk) else 0.0
    return round(p90, 4), sim_matrix


def gap_auditor_node(state: AuditGraphState) -> Dict[str, Any]:
    """
    Domain-Gated Bidirectional Concept Alignment:
    1. Abstains cleanly when video & PDF domains do not align (P90 < 0.52).
    2. Enforces >= 0.55 similarity floor before linking a 'Closest Video Check' timestamp.
    3. Produces a 3-way Bidirectional Diff: Covered/Surface Gaps, Omitted Concepts, and Video-Only Insights.
    """
    t0 = time.perf_counter()
    step_timings = dict(state.get("step_timings") or {})
    session_id = state.get("session_id", "")
    doc_name = state.get("doc_name") or "Reference PDF"
    video_windows = state.get("video_windows") or []
    pdf_chunks = (
        state.get("retrieved_evidence")
        or state.get("retrieved_sections")
        or state.get("candidate_gaps")
        or []
    )

    if not video_windows or not pdf_chunks:
        step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)
        return {
            "chat_response": "Missing video windows or reference PDF chunks required to run alignment audit.",
            "draft_missed_topics": [],
            "drafted_gaps": [],
            "missed_topics": [],
            "draft_covered_topics": [],
            "route_taken": "gap_audit_abstained",
            "step_timings": step_timings,
        }

    set_job_stage(
        session_id,
        "3/4 Computing domain alignment & bidirectional concept matrix...",
    )
    p90_sim, sim_matrix = _compute_p90_alignment(video_windows, pdf_chunks)

    # 1. Domain Alignment Abstention Gate (stops false omissions on unrelated videos)
    if p90_sim < 0.52:
        alignment_pct = int(round(max(0.0, min(1.0, (p90_sim - 0.30) / 0.45)) * 100))
        abstention_msg = (
            f"### ⚠️ Domain Mismatch Detected (Alignment Score: {alignment_pct}%)\n\n"
            f"The uploaded lecture video and **{doc_name}** cover unrelated domains, so a standard gap audit was aborted to prevent false omissions.\n\n"
            f"- **Why this happened:** Peak semantic alignment across all video intervals and PDF sections fell below the verification floor (`P90 = {p90_sim:.2f} < 0.52`).\n"
            f"- **Next steps:** Paste a lecture video covering topics from **{doc_name}**, or upload a reference PDF that matches this video's subject."
        )
        step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)
        return {
            "chat_response": abstention_msg,
            "audit_report": {
                "domain_aligned": False,
                "p90_similarity": p90_sim,
                "omitted_topics": [],
            },
            "flagged_topics": [],
            "draft_missed_topics": [],
            "drafted_gaps": [],
            "missed_topics": [],
            "draft_covered_topics": [],
            "route_taken": "gap_audit_abstained",
            "step_timings": step_timings,
        }

    # 2. Build evidence pairs with deterministic best-matching video timestamps (only if sim >= 0.55)
    scoped_chunks = pdf_chunks[:12]
    evidence_blocks: List[str] = []
    enriched_scoped_chunks: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(scoped_chunks):
        best_ts = "No related timestamp in video"
        best_sim = 0.0
        if idx < sim_matrix.shape[0] and sim_matrix.shape[1] > 0:
            best_v_idx = int(np.argmax(sim_matrix[idx]))
            best_sim = float(sim_matrix[idx, best_v_idx])
            if best_sim >= 0.55 and best_v_idx < len(video_windows):
                best_ts = f"{video_windows[best_v_idx].get('timestamp', '00:00')} (sim={best_sim:.2f})"

        sec = chunk.get("section_title") or "Section"
        page = chunk.get("page_number", 1)
        text = str(
            chunk.get("text") or chunk.get("parent_text") or chunk.get("summary") or ""
        )[:1200]
        evidence_blocks.append(
            f"[PDF_CHUNK_{idx + 1} | Section: {sec} | Page: {page} | Deterministic Closest Video: {best_ts}]\n{text}"
        )
        enriched_scoped_chunks.append(
            {
                **chunk,
                "chunk_id": chunk.get("chunk_id") or chunk.get("id", f"sec_{idx}"),
                "section_title": sec,
                "page_number": page,
                "text": text,
                "snippet": text[:600],
            }
        )

    video_timeline = "\n".join(
        f"[{w.get('timestamp', '00:00')}] {str(w.get('combined_text') or '')[:350]}"
        for w in video_windows[:45]
    )

    llm = get_fast_groq_llm(
        user_groq_key=state.get("user_groq_key"),
        user_gemini_key=state.get("user_gemini_key"),
    )
    structured_llm = llm.with_structured_output(BidirectionalAuditReport)

    report: BidirectionalAuditReport = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a precision Curriculum Alignment & Verification Engine.\n"
                    "Compare the VIDEO TIMELINE against the SCOPED PDF CHUNKS.\n\n"
                    "Strict Rules:\n"
                    "1. Classify concepts present in both into `covered_or_partial` (`in_depth` vs `surface_mention` where the video mentions a term without explaining the PDF's underlying mechanism).\n"
                    "2. Classify core PDF concepts completely absent from the video into `omitted_topics`. Use the exact `Section` and `Page` header of that chunk—never mix up adjacent sections.\n"
                    "3. For `closest_video_timestamp`, copy the chunk's `Deterministic Closest Video` timestamp ONLY if provided; if it says 'No related timestamp in video', keep it exactly as 'No related timestamp in video'.\n"
                    "4. List up to 4 notable concepts taught in the video that do NOT appear in the PDF under `video_only_insights`."
                )
            ),
            HumanMessage(
                content=(
                    f"=== VIDEO TIMELINE ===\n{video_timeline}\n\n"
                    f"=== SCOPED PDF CHUNKS ({doc_name}) ===\n"
                    + "\n\n".join(evidence_blocks)
                )
            ),
        ]
    )

    # 3. Render clean Bidirectional Alignment Report
    total_scoped = len(report.covered_or_partial) + len(report.omitted_topics)
    in_depth_cnt = sum(
        1 for c in report.covered_or_partial if c.coverage_depth == "in_depth"
    )
    surface_cnt = sum(
        1 for c in report.covered_or_partial if c.coverage_depth != "in_depth"
    )
    coverage_pct = (
        int(round(((in_depth_cnt + 0.5 * surface_cnt) / max(total_scoped, 1)) * 100))
        if total_scoped
        else 0
    )

    lines: List[str] = [
        f"### 📋 Bidirectional Curriculum Alignment — `{doc_name}`",
        f"**Alignment Score:** `{int(p90_sim * 100)}%` · **Scoped Coverage:** `{coverage_pct}%` "
        f"(`{in_depth_cnt}` In-Depth · `{surface_cnt}` Surface Mention · `{len(report.omitted_topics)}` Omitted)\n",
    ]

    if report.omitted_topics:
        lines.append("#### ❌ Omitted from Video (Present in Reference PDF)")
        for i, item in enumerate(report.omitted_topics, 1):
            lines.append(
                f"{i}. **{item.topic_title}** · `Page {item.pdf_page}` *({item.pdf_section})*\n"
                f"   - **Missing from Video:** {item.missing_explanation}\n"
                f"   - **Reference Quote:** *\"{item.exact_pdf_quote[:220]}\"*\n"
                f"   - **Closest Video Check:** `{item.closest_video_timestamp}`"
            )
        lines.append("")

    if report.covered_or_partial:
        lines.append("#### ✅ Covered & Depth-Gap Concepts")
        for item in report.covered_or_partial:
            badge = (
                "In-Depth"
                if item.coverage_depth == "in_depth"
                else "Surface Mention (Depth Gap)"
            )
            lines.append(
                f"- **{item.topic_title}** (`Page {item.pdf_page}` ↔ `[{item.video_timestamp}]` · **{badge}**): {item.comparison_note}"
            )
        lines.append("")

    if report.video_only_insights:
        lines.append("#### 💡 Video-Only Extensions (Not in Reference PDF)")
        for insight in report.video_only_insights:
            lines.append(f"- {insight}")

    # Ground omitted items into pipeline format so evaluator_critic and finalizer stay consistent
    evidence = normalize_citation_records(enriched_scoped_chunks)
    formatted_missed_topics: List[Dict[str, Any]] = []
    for item in report.omitted_topics:
        probe = {
            "chunk_id": "",
            "section_title": item.pdf_section,
            "page_number": item.pdf_page,
        }
        matched = match_citation(probe, evidence, allow_correction=True)
        if not matched and evidence:
            matched = next(
                (e for e in evidence if e["page_number"] == item.pdf_page),
                evidence[0],
            )
        formatted_missed_topics.append(
            {
                "chunk_id": (matched or {}).get("chunk_id", ""),
                "section_title": (matched or {}).get(
                    "section_title", item.pdf_section
                ),
                "topic_title": item.topic_title,
                "page_number": (matched or {}).get("page_number", item.pdf_page),
                "confidence": 0.90,
                "summary": item.missing_explanation,
                "description": item.missing_explanation,
                "explanation": item.missing_explanation,
                "evidence_quote": item.exact_pdf_quote[:220],
                "closest_video_timestamp": item.closest_video_timestamp,
                "closest_timestamp": item.closest_video_timestamp,
                "video_check_note": item.closest_video_timestamp,
            }
        )

    formatted_covered = [
        {
            "topic_title": c.topic_title,
            "section_title": c.comparison_note,
            "page_number": c.pdf_page,
            "closest_video_timestamp": c.video_timestamp,
            "coverage_depth": c.coverage_depth,
            "summary": c.comparison_note,
        }
        for c in report.covered_or_partial
    ]

    step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)

    return {
        "chat_response": "\n".join(lines).strip(),
        "audit_report": report.model_dump(),
        "flagged_topics": [o.topic_title for o in report.omitted_topics],
        "draft_missed_topics": formatted_missed_topics,
        "drafted_gaps": formatted_missed_topics,
        "missed_topics": formatted_missed_topics,
        "draft_covered_topics": formatted_covered,
        "cited_chunks": enriched_scoped_chunks[:4],
        "attempt": state.get("attempt", 0),
        "route_taken": "gap_audit",
        "step_timings": step_timings,
    }


# Backward-compatible alias for graph.py
gap_auditor_worker_node = gap_auditor_node
