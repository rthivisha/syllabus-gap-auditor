import json
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.state import AuditGraphState
from app.gateway.client import get_fast_groq_llm
from app.services.job_tracker import set_job_stage
from app.services.retrieval.embedding import embed_texts
from app.services.vector.pinecone_store import get_pinecone_index
from app.services.vector.reranker import hybrid_rrf_rerank, rerank_chunks
from app.services.vector.reranker import rerank_chunks


class VideoTopicSegment(BaseModel):
    timestamp: str = Field(description="Start timestamp from video, e.g., '01:15'")
    topic_title: str = Field(description="Concise technical topic taught at this timestamp")
    video_claim_summary: str = Field(description="1-2 sentence summary of what the speaker explains")


class ExtractedVideoTopics(BaseModel):
    segments: List[VideoTopicSegment] = Field(default_factory=list)


class SegmentComparison(BaseModel):
    verification_status: str = Field(
        description="'verified_match' if PDF excerpt supports/discusses the topic, or 'external_to_pdf' if unrelated"
    )
    grounded_alignment: str = Field(
        description="How the video's explanation aligns with (or differs from) the retrieved PDF excerpt"
    )
    pdf_deep_dive_details: str = Field(
        description="Specific technical mechanisms, numbers, tools, or edge cases present in the PDF excerpt that the video skipped or glossed over"
    )


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Safely extracts JSON from LLM output even if wrapped in markdown fences or prose."""
    text = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(1).strip()
    return json.loads(text)


def _extract_video_topics(
    llm: Any,
    video_windows: List[Dict[str, Any]],
) -> List[VideoTopicSegment]:
    """Stage A: Extracts 5-8 distinct chronological topics/claims actually taught in the video."""
    timeline_lines = [
        f"[{w.get('timestamp', '00:00')}] {str(w.get('combined_text') or w.get('speech_text') or '').strip()[:360]}"
        for w in video_windows[:50]
        if str(w.get("combined_text") or w.get("speech_text") or "").strip()
    ]
    if not timeline_lines:
        return []

    prompt = (
        "Extract 5 to 8 distinct, chronological technical topics or key claims taught in this video transcript.\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        '{"segments": [{"timestamp": "MM:SS", "topic_title": "...", "video_claim_summary": "..."}]}\n\n'
        "Rules:\n"
        "- Merge adjacent 25-second windows that discuss the same concept into one coherent topic.\n"
        "- Preserve exact technical terms, tool names, OS/framework entities, and related technical synonyms mentioned by the speaker.\n"
        "- Output raw JSON only, no markdown commentary.\n\n"
        "=== VIDEO TRANSCRIPT ===\n" + "\n".join(timeline_lines)
    )

    resp = llm.invoke(
        [
            SystemMessage(content="You extract structured timestamped lecture topics as strict JSON."),
            HumanMessage(content=prompt),
        ]
    )
    raw = resp.content if hasattr(resp, "content") else str(resp)
    try:
        parsed = ExtractedVideoTopics.model_validate(_extract_json_payload(raw))
        return parsed.segments[:8]
    except Exception:
        # Deterministic fallback: sample up to 6 evenly spaced video windows
        step = max(1, len(video_windows) // 6)
        fallback: List[VideoTopicSegment] = []
        for w in video_windows[::step][:6]:
            txt = str(w.get("combined_text") or w.get("speech_text") or "").strip()
            if txt:
                fallback.append(
                    VideoTopicSegment(
                        timestamp=str(w.get("timestamp", "00:00")),
                        topic_title=txt[:65].rstrip(".,;:") + "...",
                        video_claim_summary=txt[:240],
                    )
                )
        return fallback


def _retrieve_pdf_evidence_for_segment(
    index: Any,
    doc_id: str,
    segment: VideoTopicSegment,
    scoped_sections: Optional[List[str]] = None,
    doc_name: str = "",
) -> Optional[Dict[str, Any]]:
    """Stage B: Forward asymmetric RAG (top_k=30 dense) -> BM25+Dense RRF (top 6) -> FlashRank reranking."""
    query_text = f"{segment.topic_title} | {segment.video_claim_summary}"
    raw_vec = embed_texts([query_text], is_query=True)[0]
    q_vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)

    IGNORE_SCOPES = {
        "yes", "yess", "yeah", "yep", "ok", "okay",
        "entire", "full", "all", "entire book", "entire document",
    }
    clean_secs: List[str] = []
    if scoped_sections:
        for s in scoped_sections:
            val = (s.get("section_title", "") if isinstance(s, dict) else str(s)).strip()
            if val and val.lower() not in IGNORE_SCOPES:
                clean_secs.append(val)

    pinecone_filter: Dict[str, Any] = {"doc_id": {"$eq": doc_id}}
    if clean_secs:
        pinecone_filter["section_title"] = {"$in": clean_secs}

    t_dense_start = time.perf_counter()
    res = index.query(
        vector=q_vec,
        filter=pinecone_filter,
        top_k=30,
        include_metadata=True,
        include_values=False,
    )
    matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

    if not matches and "section_title" in pinecone_filter:
        res = index.query(
            vector=q_vec,
            filter={"doc_id": {"$eq": doc_id}},
            top_k=30,
            include_metadata=True,
            include_values=False,
        )
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

    if not matches and doc_name:
        res = index.query(
            vector=q_vec,
            filter={"filename": {"$eq": doc_name}},
            top_k=30,
            include_metadata=True,
            include_values=False,
        )
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

    dense_sec = time.perf_counter() - t_dense_start
    if not matches:
        return None

    # Normalize candidates for Hybrid BM25+Dense RRF + FlashRank cross-encoder reranking
    candidates: List[Dict[str, Any]] = []
    for m in matches:
        chunk_id = str(m.get("id", "") if isinstance(m, dict) else getattr(m, "id", "") or "")
        dense_score = float(m.get("score", 0.0) if isinstance(m, dict) else getattr(m, "score", 0.0))
        meta = (m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}
        child_txt = str(meta.get("text") or "").strip()
        parent_txt = str(meta.get("parent_text") or child_txt).strip()
        if not parent_txt:
            continue
        if (
            len((child_txt or parent_txt).split()) < 15
            and "[OCR_DIAGRAM_TEXT]" not in parent_txt
            and "[TABLE]" not in parent_txt
        ):
            continue
        candidates.append(
            {
                "chunk_id": chunk_id,
                "dense_score": dense_score,
                "page_number": int(meta.get("page_number", 1) or 1),
                "section_title": str(meta.get("section_title") or "Reference Section").strip(),
                "modality": str(meta.get("modality") or ""),
                "text": parent_txt,
                "child_text": child_txt or parent_txt,
                "quote": (child_txt or parent_txt)[:240],
            }
        )

    if not candidates:
        return None

    # Keep dense_score gate (0.35) to reject off-topic video segments before reranking
    best_dense = max((c["dense_score"] for c in candidates), default=0.0)
    if best_dense < 0.35:
        return {
            "chunk_id": candidates[0]["chunk_id"],
            "score": round(best_dense, 4),
            "dense_score": round(candidates[0]["dense_score"], 4),
            "rerank_score": 0.0,
            "page_number": candidates[0]["page_number"],
            "section_title": candidates[0]["section_title"],
            "text": candidates[0]["text"][:1200],
            "quote": candidates[0]["quote"],
            "top3": [],
            "dense_sec": round(dense_sec, 4),
            "rerank_sec": 0.0,
        }

    t_rerank_start = time.perf_counter()
    hybrid_top6 = hybrid_rrf_rerank(query_text, candidates, top_k=6) or candidates[:6]
    try:
        reranked = rerank_chunks(query_text, hybrid_top6, top_k=len(hybrid_top6)) or hybrid_top6
    except Exception:
        reranked = hybrid_top6
    rerank_sec = time.perf_counter() - t_rerank_start

    seen_parents: set[str] = set()
    unique_reranked: List[Dict[str, Any]] = []
    for c in reranked:
        parent_sig = c.get("text", "")[:160].strip()
        if parent_sig and parent_sig not in seen_parents:
            seen_parents.add(parent_sig)
            unique_reranked.append(c)

    top = unique_reranked[0] if unique_reranked else reranked[0]
    top3_meta = [
        {
            "page": c["page_number"],
            "section": c["section_title"],
            "dense_score": round(float(c.get("dense_score", 0.0)), 4),
            "rerank_score": round(float(c.get("rerank_score", 0.0)), 4),
        }
        for c in unique_reranked[:3]
    ]
    combined_excerpts: List[str] = []
    total_chars = 0
    for c in unique_reranked[:3]:
        txt = c.get("text", "")
        if not txt:
            continue
        block = f"[Page {c['page_number']} | {c['section_title']}]\n{txt[:900]}"
        if combined_excerpts and total_chars + len(block) > 1800:
            remaining = 1800 - total_chars
            if remaining > 120:
                combined_excerpts.append(block[:remaining])
            break
        combined_excerpts.append(block)
        total_chars += len(block)

    return {
        "chunk_id": top["chunk_id"],
        "score": round(best_dense, 4),
        "dense_score": round(float(top.get("dense_score", best_dense)), 4),
        "rerank_score": round(float(top.get("rerank_score", 0.0)), 4),
        "page_number": top["page_number"],
        "section_title": top["section_title"],
        "modality": top.get("modality", ""),
        "text": "\n---\n".join(combined_excerpts),
        "quote": top["quote"],
        "top3": top3_meta,
        "dense_sec": round(dense_sec, 4),
        "rerank_sec": round(rerank_sec, 4),
    }


def _synthesize_grounded_comparison(
    llm: Any,
    segment: VideoTopicSegment,
    evidence: Dict[str, Any],
    doc_name: str,
) -> SegmentComparison:
    """Stage C: Fact-checks the video claim against the retrieved PDF excerpt & extracts deep-dive gaps."""
    prompt = (
        f"Compare this YouTube lecture segment against the retrieved excerpt from `{doc_name}`.\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        '{"verification_status": "verified_match|external_to_pdf", '
        '"grounded_alignment": "...", "pdf_deep_dive_details": "..."}\n\n'
        "Rules:\n"
        "- Set `verification_status` to `verified_match` if the PDF excerpt discusses the same concept, tool, or architecture; otherwise `external_to_pdf`.\n"
        "- In `grounded_alignment`, verify what the speaker stated using ONLY facts from the PDF excerpt (1-2 sentences).\n"
        "- In `pdf_deep_dive_details`, list concrete technical details, mechanisms, numbers, or comparisons present in the PDF excerpt that the video skipped or glossed over (1-2 sentences).\n"
        "- Never invent page numbers or facts not present in the PDF excerpt.\n\n"
        f"=== VIDEO SEGMENT [{segment.timestamp}] ===\n"
        f"Topic: {segment.topic_title}\n"
        f"Speaker Summary: {segment.video_claim_summary}\n\n"
        f"=== RETRIEVED PDF EXCERPT (Section: {evidence['section_title']} | Page {evidence['page_number']}) ===\n"
        f"{evidence['text']}"
    )

    resp = llm.invoke(
        [
            SystemMessage(content="You are a strict fact-checking RAG verifier. Output raw JSON only."),
            HumanMessage(content=prompt),
        ]
    )
    raw = resp.content if hasattr(resp, "content") else str(resp)
    try:
        return SegmentComparison.model_validate(_extract_json_payload(raw))
    except Exception:
        return SegmentComparison(
            verification_status="verified_match" if evidence["score"] >= 0.46 else "external_to_pdf",
            grounded_alignment=f"Discussed in `{evidence['section_title']}` (Page {evidence['page_number']}) of `{doc_name}`.",
            pdf_deep_dive_details=evidence["quote"],
        )


def gap_auditor_node(state: AuditGraphState) -> Dict[str, Any]:
    """
    Forward-RAG Lecture Companion & Fact-Verifier:
    1. Extracts chronological topics/claims taught in the YouTube video.
    2. Runs forward asymmetric RAG (`is_query=True`) against Pinecone for each video topic.
    3. Grounds each video topic against exact PDF pages/quotes and surfaces technical depth skipped by the video.
    """
    t0 = time.perf_counter()
    step_timings = dict(state.get("step_timings") or {})
    session_id = state.get("session_id", "")
    doc_id = state.get("doc_id", "")
    doc_name = state.get("doc_name") or "Reference PDF"
    video_windows = state.get("video_windows") or []
    scoped_sections = (
        state.get("scoped_section_titles")
        or state.get("scoped_sections")
        or None
    )

    if not video_windows or not doc_id:
        step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)
        return {
            "chat_response": "Please ensure both a reference PDF is selected and a valid YouTube lecture URL is provided.",
            "audit_report": {
                "mode": "forward_rag_companion",
                "grounding_pct": 0,
                "verified_topics": [],
                "external_topics": [],
            },
            "draft_missed_topics": [],
            "drafted_gaps": [],
            "missed_topics": [],
            "route_taken": "gap_audit",
            "step_timings": step_timings,
        }

    llm = get_fast_groq_llm(
        user_groq_key=state.get("user_groq_key"),
        user_gemini_key=state.get("user_gemini_key"),
    )

    set_job_stage(session_id, "🎯 Extracting chronological topics from lecture video...")
    segments = _extract_video_topics(llm, video_windows)
    if not segments:
        step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)
        return {
            "chat_response": "Could not segment lecture topics from the extracted video transcript.",
            "audit_report": {
                "mode": "forward_rag_companion",
                "grounding_pct": 0,
                "verified_topics": [],
                "external_topics": [],
            },
            "draft_missed_topics": [],
            "drafted_gaps": [],
            "missed_topics": [],
            "route_taken": "gap_audit",
            "step_timings": step_timings,
        }

    set_job_stage(
        session_id,
        f"🔎 Grounding {len(segments)} video topics against `{doc_name}` via Forward-RAG...",
    )
    index = get_pinecone_index()

    verified_entries: List[Dict[str, Any]] = []
    external_entries: List[Dict[str, Any]] = []
    cited_chunks: List[Dict[str, Any]] = []
    retrieval_rows: List[Dict[str, Any]] = []
    seg_precs: List[float] = []
    seg_rrs: List[float] = []
    total_dense_sec = 0.0
    total_rerank_sec = 0.0
    any_pinecone_hits = False

    for seg in segments:
        evidence = _retrieve_pdf_evidence_for_segment(
            index, doc_id, seg, scoped_sections, doc_name=doc_name
        )
        if evidence is not None:
            any_pinecone_hits = True
            total_dense_sec += float(evidence.get("dense_sec") or 0.0)
            total_rerank_sec += float(evidence.get("rerank_sec") or 0.0)
        if not evidence or evidence["score"] < 0.35:
            external_entries.append(
                {
                    "timestamp": seg.timestamp,
                    "topic_title": seg.topic_title,
                    "video_claim_summary": seg.video_claim_summary,
                    "similarity": evidence["score"] if evidence else 0.0,
                }
            )
            retrieval_rows.append(
                {
                    "segment": f"[{seg.timestamp}] {seg.topic_title}",
                    "page": evidence["page_number"] if evidence else 0,
                    "dense_score": round(float(evidence.get("dense_score", evidence["score"])), 4) if evidence else 0.0,
                    "rerank_score": 0.0,
                    "accepted": False,
                }
            )
            seg_precs.append(0.0)
            seg_rrs.append(0.0)
            continue

        comparison = _synthesize_grounded_comparison(llm, seg, evidence, doc_name)
        is_verified = comparison.verification_status == "verified_match"
        entry = {
            "timestamp": seg.timestamp,
            "topic_title": seg.topic_title,
            "video_claim_summary": seg.video_claim_summary,
            "pdf_page": evidence["page_number"],
            "pdf_section": evidence["section_title"],
            "pdf_quote": evidence["quote"],
            "similarity": evidence["score"],
            "grounded_alignment": comparison.grounded_alignment,
            "pdf_deep_dive_details": comparison.pdf_deep_dive_details,
        }

        retrieval_rows.append(
            {
                "segment": f"[{seg.timestamp}] {seg.topic_title}",
                "page": evidence["page_number"],
                "dense_score": round(float(evidence.get("dense_score", evidence["score"])), 4),
                "rerank_score": round(float(evidence.get("rerank_score", 0.0)), 4),
                "accepted": is_verified,
            }
        )

        if is_verified:
            top3 = evidence.get("top3") or [{"dense_score": evidence["score"]}]
            rel_hits = max(1, sum(1 for item in top3[:3] if float(item.get("dense_score", 0.0)) >= 0.35))
            seg_precs.append(min(1.0, round(rel_hits / 3.0, 4)))
            first_rank = next((idx for idx, item in enumerate(top3[:3], 1) if float(item.get("dense_score", 0.0)) >= 0.35), 1)
            seg_rrs.append(round(1.0 / first_rank, 4))

            verified_entries.append(entry)
            cited_chunks.append(
                {
                    "chunk_id": evidence.get("chunk_id", ""),
                    "doc_name": doc_name,
                    "page_number": evidence["page_number"],
                    "section_title": evidence["section_title"],
                    "modality": evidence.get("modality", ""),
                    "text": evidence["text"][:600],
                    "snippet": evidence["text"][:600],
                    "score": evidence["score"],
                }
            )
        else:
            seg_precs.append(0.0)
            seg_rrs.append(0.0)
            external_entries.append(entry)

    if not any_pinecone_hits:
        step_timings["gap_auditor_sec"] = round(time.perf_counter() - t0, 2)
        return {
            "chat_response": (
                f"⚠️ **No Indexed Vectors Found in Pinecone for `{doc_name}` (`{doc_id}`)**\n\n"
                "Pinecone returned **0 matches** for both `doc_id` and `filename`, which means this document's chunks "
                "have not finished indexing or were cleared from the vector index.\n\n"
                f"**Next Step:** Re-upload **`{doc_name}`** in Step 1 (or click **Clear All Knowledge** and upload it again) "
                "so its vectors are indexed before running the lecture audit."
            ),
            "audit_report": {
                "mode": "forward_rag_companion",
                "grounding_pct": 0,
                "verified_topics": [],
                "external_topics": [],
            },
            "flagged_topics": [],
            "draft_missed_topics": [],
            "drafted_gaps": [],
            "missed_topics": [],
            "draft_covered_topics": [],
            "retrieved_evidence": [],
            "cited_chunks": [],
            "attempt": state.get("attempt", 0),
            "route_taken": "gap_audit",
            "step_timings": step_timings,
        }

    total_topics = len(segments)
    grounding_pct = int(round((len(verified_entries) / max(total_topics, 1)) * 100))

    lines: List[str] = [
        f"### 📚 Fact-Grounded Lecture Companion — `{doc_name}`",
        f"**PDF Grounding Rate:** `{grounding_pct}%` (`{len(verified_entries)}/{total_topics}` video topics verified in reference PDF · `{len(external_entries)}` external/bonus topics)\n",
    ]

    if verified_entries:
        lines.append("#### ✅ Verified Topics & Reference PDF Deep-Dives")
        for i, item in enumerate(verified_entries, 1):
            lines.append(
                f"{i}. **`[{item['timestamp']}]` {item['topic_title']}** → `Page {item['pdf_page']}` *({item['pdf_section']})* · `sim={item['similarity']:.2f}`\n"
                f"   - **Fact-Check & Alignment:** {item['grounded_alignment']}\n"
                f"   - **Supporting Details & Mechanisms from Reference PDF:** {item['pdf_deep_dive_details']}\n"
                f"   - **Reference Quote:** *\"{item['pdf_quote']}\"*"
            )
        lines.append("")

    if external_entries:
        lines.append("#### 💡 Additional Lecture Topics (Not in Reference PDF)")
        for item in external_entries:
            lines.append(
                f"- **`[{item['timestamp']}]` {item['topic_title']}**: {item['video_claim_summary']}"
            )

    gap_sec = round(time.perf_counter() - t0, 2)
    step_timings["gap_auditor_sec"] = gap_sec
    step_timings["eval_metrics"] = {
        "context_precision_at_3": round(sum(seg_precs) / len(seg_precs), 4) if seg_precs else 0.0,
        "reciprocal_rank": round(sum(seg_rrs) / len(seg_rrs), 4) if seg_rrs else 0.0,
        "grounding_rate": round(len(verified_entries) / max(total_topics, 1), 4),
        "verified_count": len(verified_entries),
        "total_segments": total_topics,
        "retrieval_rows": retrieval_rows,
        "latency_breakdown": {
            "video_extraction_sec": round(float(step_timings.get("total_ingestion_sec") or step_timings.get("transcription_sec") or 0.0), 2),
            "pinecone_dense_sec": round(total_dense_sec, 2),
            "flashrank_rerank_sec": round(total_rerank_sec, 2),
            "groq_synthesis_sec": round(max(0.0, gap_sec - total_dense_sec - total_rerank_sec), 2),
        },
    }

    return {
        "chat_response": "\n".join(lines).strip(),
        "audit_report": {
            "mode": "forward_rag_companion",
            "grounding_pct": grounding_pct,
            "verified_topics": verified_entries,
            "external_topics": external_entries,
        },
        "flagged_topics": [v["topic_title"] for v in verified_entries],
        "draft_missed_topics": [],
        "drafted_gaps": [],
        "missed_topics": [],
        "draft_covered_topics": verified_entries,
        "retrieved_evidence": cited_chunks[:6],
        "cited_chunks": cited_chunks[:4],
        "attempt": state.get("attempt", 0),
        "route_taken": "gap_audit",
        "step_timings": step_timings,
    }


# Backward-compatible alias for graph.py
gap_auditor_worker_node = gap_auditor_node
