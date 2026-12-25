import base64
import gzip
import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import requests
import streamlit as st
from ui.components.architecture_board import render_live_ingestion_board
from ui.fast_pdf_component import render_fast_pdf_picker

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
API_BASE = st.session_state.get("_api_base") or os.getenv(
    "API_BASE_URL", os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
).strip().rstrip("/")


def _reset_to_initial_landing() -> None:
    """Restores the exact initial landing page state with zero active documents or chat history."""
    for key in [
        "selected_doc_id",
        "selected_doc_name",
        "selected_doc_pages",
        "selected_doc_chunks",
        "paired_sample_video",
        "uploaded_doc_id",
        "active_video_url",
        "last_ingest_sec",
        "last_audit_trace",
        "inspected_chunks",
        "active_doc_id",
        "active_doc_name",
    ]:
        st.session_state[key] = None
    st.session_state.messages = []
    st.session_state.suggested_questions = []
    st.session_state.awaiting_scope = False
    st.session_state.show_sidebar_uploader = False
    st.session_state["last_ingested_sig"] = None
    st.session_state.pop("pinecone_doc_selector", None)


def _render_source_mode_badge(source_mode: str, top_score: float = 0.0) -> None:
    """Shows whether a Q&A reply came from strong PDF matches, partial matches, or LLM fallback."""
    doc_label = st.session_state.get("selected_doc_name") or "Active PDF"
    if source_mode == "pdf_rag":
        st.success(f"📄 Grounded in **{doc_label}** (top score: `{top_score:.2f}`)")
    elif source_mode == "pdf_rag_partial":
        st.info(
            f"📄 Answered using best-matching passages from **{doc_label}** (top score: `{top_score:.2f}`)."
        )
    elif source_mode == "llm_fallback":
        st.warning(
            f"⚠️ No matching chunks found in **{doc_label}** — generated from general LLM knowledge."
        )


def _render_sources_and_eval_link(
    sources: list,
    eval_turn_id: Optional[int] = None,
) -> None:
    """Renders verified source cards and an optional switch button to the Evaluation Dashboard."""
    if sources:
        st.caption("📚 Verified Document Sources")
        s_cols = st.columns(min(3, len(sources)))
        for s_idx, src in enumerate(sources[:3]):
            with s_cols[s_idx]:
                with st.container(border=True):
                    if src.get("modality") == "diagram_vision":
                        badge = f"🖼️ [Diagram · Page {src.get('page_number', '?')}]"
                    else:
                        badge = f"**Page {src.get('page_number', '?')}**"
                    st.markdown(f"{badge} · *{src.get('section_title', '')[:42]}*")
                    quote = (
                        src.get("text")
                        or src.get("evidence_quote")
                        or src.get("snippet")
                        or src.get("parent_text")
                        or ""
                    )[:180]
                    st.caption(f"{quote}...")

    if eval_turn_id is not None:
        if st.button(
            "📊 Inspect Live Precision, MRR & Faithfulness for This Run →",
            key=f"goto_eval_turn_{eval_turn_id}",
            use_container_width=True,
        ):
            st.session_state["selected_eval_turn"] = eval_turn_id
            st.switch_page("pages/eval_dashboard.py")


def _activate_ingested_doc(
    info: dict,
    board_slot=None,
    paired_video=None,
) -> None:
    """Stores ingested document metadata in session state, updates the live board, and reruns."""
    doc_label = info.get("filename") or info.get("doc_name") or "Active PDF"
    st.session_state.selected_doc_id = info["doc_id"]
    st.session_state.selected_doc_name = doc_label
    st.session_state.selected_doc_pages = info.get("page_count", "?")
    st.session_state.selected_doc_chunks = info.get("chunk_count", "?")
    st.session_state.uploaded_doc_id = info["doc_id"]
    st.session_state["active_doc_id"] = info["doc_id"]
    st.session_state["active_doc_name"] = doc_label
    st.session_state.last_ingest_sec = info.get("elapsed_sec")
    st.session_state.paired_sample_video = paired_video
    st.session_state.suggested_questions = info.get("suggested_questions", [])
    st.session_state.show_sidebar_uploader = False
    st.session_state.pop("pinecone_doc_selector", None)
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"✅ **`{doc_label}`** is indexed into Pinecone ({info.get('page_count', '?')} pages, "
                f"{info.get('chunk_count', '?')} vectors).\n\n"
                "What would you like to do next?\n"
                "- 🎥 **Paste a YouTube lecture URL** below to verify lecture claims & surface supporting PDF details\n"
                "- 📄 **Ask any question** about the contents of this PDF\n"
                "- ⚡ **Ask about this project** to explore its LangGraph & Forward-RAG architecture"
            ),
        }
    ]
    if board_slot is not None:
        render_live_ingestion_board(
            active_step=6,
            doc_name=doc_label,
            page_count=info.get("page_count"),
            vector_count=info.get("chunk_count"),
            elapsed_sec=info.get("elapsed_sec"),
            placeholder=board_slot,
        )
    try:
        d_res = requests.get(f"{API_BASE}/documents", timeout=15)
        if d_res.ok:
            st.session_state.cached_docs = d_res.json()
    except Exception:
        st.session_state.setdefault("cached_docs", [])
    st.rerun()


def _stream_ingest_sse(
    doc_name: str,
    response_cm,
    board_slot=None,
    paired_video=None,
) -> None:
    """Consumes an ingestion SSE stream, updates live architecture stages, and activates the doc."""
    info, up_err = None, None
    try:
        with response_cm as r:
            if not r.ok:
                up_err = f"Ingestion failed ({r.status_code}): {r.text[:240]}"
            else:
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    evt = json.loads(line[6:])
                    if evt.get("type") == "step" and board_slot is not None:
                        render_live_ingestion_board(
                            active_step=evt["step"],
                            doc_name=doc_name,
                            placeholder=board_slot,
                        )
                    elif evt.get("type") == "done":
                        info = evt["payload"]
                    elif evt.get("type") == "error":
                        up_err = evt["text"]
    except Exception as exc:
        up_err = str(exc)

    if up_err:
        st.error(up_err)
        return

    if not info:
        return

    _activate_ingested_doc(info, board_slot=board_slot, paired_video=paired_video)


def _ingest_pdf_bytes(
    filename: str,
    raw_bytes: bytes,
    board_slot=None,
    paired_video=None,
) -> None:
    """Streams binary PDF ingestion through FastAPI /documents/upload/stream and activates the document."""
    _stream_ingest_sse(
        doc_name=filename,
        response_cm=requests.post(
            f"{API_BASE}/documents/upload/stream",
            files={"file": (filename, raw_bytes, "application/pdf")},
            data={"user_id": st.session_state.visitor_id},
            stream=True,
            timeout=300,
        ),
        board_slot=board_slot,
        paired_video=paired_video,
    )


def _ingest_preextracted_inprocess(
    extracted: dict,
    board_slot=None,
) -> None:
    """Decompresses gzipped PDF.js payload, indexes first 25 pages (~2s) to unlock chat, and finishes rest in background."""
    from app.ingestion.processor import ingest_preextracted_pages

    if extracted.get("gz_b64"):
        raw_bytes = gzip.decompress(base64.b64decode(extracted["gz_b64"]))
        payload = json.loads(raw_bytes.decode("utf-8"))
    else:
        payload = extracted

    pages = payload.get("pages") or []
    if not pages:
        return

    doc_name = str(payload.get("doc_name") or extracted.get("doc_name") or "uploaded.pdf")
    total_pages = int(payload.get("page_count") or extracted.get("page_count") or len(pages))
    uploaded_by = st.session_state.get("visitor_id") or st.session_state.get("user_id", "guest")

    first_batch = pages[:25]
    remaining_pages = pages[25:]
    diagram_pages = payload.get("diagram_pages") or []
    user_gemini_key = st.session_state.get("byok_gemini_key") or None

    with st.status(f"Opening {doc_name} ({total_pages} pages)...", expanded=True) as status:
        def _on_step(step_num: int, msg: str) -> None:
            status.write(f"Stage 0{step_num}: {msg}")
            if board_slot is not None:
                render_live_ingestion_board(
                    active_step=step_num,
                    doc_name=doc_name,
                    page_count=total_pages,
                    placeholder=board_slot,
                )

        if board_slot is not None:
            render_live_ingestion_board(
                active_step=1,
                doc_name=doc_name,
                page_count=total_pages,
                placeholder=board_slot,
            )

        res = ingest_preextracted_pages(
            doc_name=doc_name,
            page_count=total_pages,
            pages=first_batch,
            uploaded_by=uploaded_by,
            step_cb=_on_step,
        )
        doc_id = res["doc_id"]

        if (remaining_pages or diagram_pages) and not res.get("from_cache"):
            def _bg_index() -> None:
                try:
                    if remaining_pages:
                        ingest_preextracted_pages(
                            doc_name=doc_name,
                            page_count=total_pages,
                            pages=remaining_pages,
                            uploaded_by=uploaded_by,
                            existing_doc_id=doc_id,
                        )
                    if diagram_pages:
                        from app.ingestion.vision_enricher import index_diagram_pages

                        index_diagram_pages(
                            doc_id=doc_id,
                            doc_name=doc_name,
                            diagram_pages=diagram_pages,
                            user_gemini_key=user_gemini_key,
                        )
                except Exception as bg_err:
                    print(f"[BG INGEST WARN] {bg_err}")

            threading.Thread(target=_bg_index, daemon=True).start()
            diag_suffix = f" & {len(diagram_pages)} diagram pages" if diagram_pages else ""
            status.update(
                label=f"Chat ready! Indexed initial 25 pages; remaining {len(remaining_pages)} pages{diag_suffix} indexing in background...",
                state="complete",
            )
        else:
            status.update(
                label=f"Indexed {doc_name} ({res.get('chunk_count', '?')} vectors) in Pinecone!",
                state="complete",
            )

    _activate_ingested_doc(res, board_slot=board_slot)


def _maybe_ingest_picker_payload(extracted: Optional[dict], board_slot=None) -> None:
    if not extracted or not (extracted.get("gz_b64") or extracted.get("pages")):
        return
    doc_sig = f"{extracted['doc_name']}:{extracted['page_count']}"
    if st.session_state.get("last_ingested_sig") != doc_sig:
        st.session_state["last_ingested_sig"] = doc_sig
        _ingest_preextracted_inprocess(extracted, board_slot=board_slot)


with st.sidebar:
    st.markdown("### 📁 Document Knowledge Base")

    if st.session_state.selected_doc_id:
        st.markdown("**Indexed Documents (1):**")
        col_doc, col_del = st.columns([4.2, 1], vertical_alignment="center")
        with col_doc:
            short_name = st.session_state.selected_doc_name or "Active PDF"
            if len(short_name) > 22:
                short_name = short_name[:20] + "..."
            st.markdown(
                f"""
                <div style="background:#162033;border:1px solid #283556;border-radius:10px;padding:9px 12px;font-size:13px;font-weight:600;color:#e2e8f0;">
                    🟢 {short_name}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button("🗑️", key="remove_active_doc_btn", help="Remove active document"):
                _reset_to_initial_landing()
                st.rerun()

        st.caption(
            f"{st.session_state.selected_doc_pages or '?'} pg · "
            f"{st.session_state.selected_doc_chunks or '?'} chunks"
        )
    else:
        st.info("No document active.\n\nUpload a PDF or select the sample book to begin.")

    @st.cache_data(ttl=60, show_spinner=False)
    def _get_pinecone_docs():
        from app.services.vector.pinecone_store import list_indexed_documents

        try:
            return list_indexed_documents()
        except Exception:
            return []

    existing_docs = _get_pinecone_docs()
    if existing_docs:
        options_by_label = {}
        for d in existing_docs:
            fname = d.get("filename") or d["doc_id"]
            label = fname if fname not in options_by_label else f"{fname} ({d['doc_id'][:10]})"
            options_by_label[label] = d

        labels = ["-- Choose a document --"] + list(options_by_label.keys())
        current_id = st.session_state.get("selected_doc_id")
        default_idx = 0
        for idx_lbl, lbl in enumerate(labels[1:], start=1):
            if options_by_label[lbl]["doc_id"] == current_id:
                default_idx = idx_lbl
                break

        chosen_label = st.selectbox(
            "Select Existing Pinecone Document",
            options=labels,
            index=default_idx,
            key="pinecone_doc_selector",
        )
        if chosen_label != "-- Choose a document --":
            chosen_doc = options_by_label[chosen_label]
            if chosen_doc["doc_id"] != current_id:
                _activate_ingested_doc(
                    {
                        "doc_id": chosen_doc["doc_id"],
                        "filename": chosen_doc.get("filename") or chosen_label,
                        "page_count": chosen_doc.get("page_count") or "?",
                        "chunk_count": chosen_doc.get("chunk_count") or "?",
                        "suggested_questions": chosen_doc.get("suggested_questions") or [],
                    }
                )
            st.success(f"Active: **{chosen_doc.get('filename') or chosen_label}**")

    st.markdown("")

    # 1. "+ Upload Another Document" button + inline sidebar uploader
    if st.button("➕ Upload Another Document", use_container_width=True, key="sidebar_toggle_upload"):
        st.session_state.show_sidebar_uploader = not st.session_state.show_sidebar_uploader

    if st.session_state.show_sidebar_uploader:
        sb_extracted = render_fast_pdf_picker(key="sidebar_pdf_picker")
        _maybe_ingest_picker_payload(sb_extracted)

    # 2. "🗑️ Clear All Knowledge" — resets UI cleanly back to initial first-load screen
    if st.button("🗑️ Clear All Knowledge", use_container_width=True, key="sidebar_clear_all_btn"):
        try:
            requests.post(f"{API_BASE}/documents/clear-user-uploads", timeout=6)
            d_res = requests.get(f"{API_BASE}/documents", timeout=5)
            if d_res.ok:
                st.session_state.cached_docs = d_res.json()
        except Exception:
            pass
        _reset_to_initial_landing()
        st.rerun()

    st.divider()

    # 3. Inspect Chunks (Under the Hood)
    active_id = st.session_state.get("selected_doc_id")
    inspected_map = st.session_state.setdefault("inspected_chunks_by_doc", {})
    current_chunks = inspected_map.get(active_id, []) if active_id else []

    with st.expander(
        "🔍 Inspect Chunks (Under the Hood)",
        expanded=bool(current_chunks),
    ):
        if not active_id:
            st.caption("Select or upload a PDF first to inspect its Pinecone vectors.")
        else:
            if st.button("Load First 10 Pinecone Chunks", use_container_width=True, key="load_10_chunks_btn"):
                try:
                    c_res = requests.get(
                        f"{API_BASE}/documents/{active_id}/chunks",
                        params={"limit": 10},
                        timeout=12,
                    )
                    if c_res.ok:
                        inspected_map[active_id] = c_res.json()
                        st.rerun()
                    else:
                        st.error(f"Chunk fetch failed ({c_res.status_code}).")
                except Exception as exc:
                    st.error(f"Could not fetch chunks: {exc}")

            for ch in inspected_map.get(active_id, []):
                flags = []
                if ch.get("modality") == "diagram_vision":
                    flags.append("🖼️ [Diagram]")
                elif ch.get("ocr_applied"):
                    flags.append("🖼️ [OCR]")
                if ch.get("has_tables"):
                    flags.append("📊 [Table]")
                flag_str = f" · {' '.join(flags)}" if flags else ""
                child_preview = str(ch.get("text") or ch.get("child_text") or "").strip()
                parent_chars = ch.get("parent_chars")
                if parent_chars is None:
                    parent_chars = len(str(ch.get("parent_text") or ""))
                if ch.get("modality") == "diagram_vision":
                    st.caption(
                        f"🖼️ [Diagram · Page {ch.get('page_number', '?')}] · `{ch.get('id', '')}` · **{ch.get('chars', len(child_preview))} chars**{flag_str}"
                    )
                else:
                    st.caption(
                        f"`Page {ch.get('page_number', '?')}` · `{ch.get('id', '')}` · **{ch.get('chars', len(child_preview))} chars**{flag_str}"
                    )
                with st.container(border=True):
                    st.markdown(child_preview[:450])
                    st.caption(f"Child snippet · Parent context: {parent_chars} chars")

    # 4. Secure Inference Engine & 3-Call Free Quota
    with st.expander("⚙️ Inference Engine & Quota", expanded=False):
        has_byok = bool(st.session_state.get("byok_gemini_key") or st.session_state.get("byok_groq_key"))
        if has_byok:
            st.success("🔓 **BYOK Mode Active** — Unlimited turns using your session key.")
        else:
            used = min(3, st.session_state.guest_calls_used)
            st.info(
                f"🔒 **Managed Server Keys Active** (Keys stored securely on backend)\n\n"
                f"**Free Trial Quota:** `{used} / 3` LLM calls used (includes Gap Audits & Q&A)."
            )
        st.caption("Primary: **Gemini 2.5 Flash** · Fast Q&A & Failover: **Groq Live**")
        st.text_input("Optional Gemini API Key (BYOK)", type="password", key="byok_gemini_key", placeholder="AIza...")
        st.text_input("Optional Groq API Key (BYOK)", type="password", key="byok_groq_key", placeholder="gsk_...")

# --- Hero Header Banner (Always Visible at Top) ---
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="hero-title">⚡ Syllabus Gap Audit AI</div>
            <p class="hero-sub">
                Forward-RAG Lecture Companion &amp; Fact-Verifier: Video Claim Segmentation → Asymmetric Pinecone Retrieval →
                FlashRank Reranking → Grounded Citation Synthesis.
            </p>
        </div>
        <div class="engine-pill">● Engine: Gemini 2.5 + Groq + Pinecone</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# STATE 1: CLEAN ONBOARDING LANDING VIEW (Shown until a PDF is uploaded or picked)
# ==============================================================================
if not st.session_state.selected_doc_id:
    st.markdown(
        """
        <div class="upload-card">
            <h3>📥 Upload Reference PDF or Paper to Ground Your Lecture</h3>
            <p>Choose any PDF below to extract text locally in a background Blob worker, embed in 64-chunk batches into Pinecone, and ground any YouTube lecture against it.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    extracted = render_fast_pdf_picker(key="main_pdf_picker")

    st.caption(
        "Tip: Browser-accelerated PDF.js (`Blob` worker + gzip) compresses ~2 MB text to ~250 KB over Streamlit's connection (0 MB binary upload), or use `python -m scripts.ingest_local` from CLI."
    )

    board_slot = st.empty()
    render_live_ingestion_board(
        active_step=6 if st.session_state.selected_doc_id else 0,
        doc_name=st.session_state.selected_doc_name,
        page_count=st.session_state.selected_doc_pages,
        vector_count=st.session_state.selected_doc_chunks,
        elapsed_sec=st.session_state.get("last_ingest_sec"),
        placeholder=board_slot,
    )

    _maybe_ingest_picker_payload(extracted, board_slot=board_slot)

    sample_pdf_path = next(
        (
            p
            for p in (
                ROOT_DIR / "data" / "samples" / "harness_engineering.pdf",
                ROOT_DIR / "DATA" / "samples" / "harness_engineering.pdf",
            )
            if p.exists()
        ),
        ROOT_DIR / "data" / "samples" / "harness_engineering.pdf",
    )
    paired_sample_video = {
        "video_url": "https://www.youtube.com/watch?v=mv9kfF_kJd0",
        "label": "📄 Load & Index Sample: harness_engineering.pdf (83p)",
    }

    st.markdown(
        '<div class="divider-label">OR LOAD &amp; INDEX OUR BUNDLED SAMPLE PAPER ON-DEMAND</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "📄 Load & Index Sample: harness_engineering.pdf (83p)",
        key="quick_sample_harness_engineering",
        use_container_width=True,
        disabled=not sample_pdf_path.exists(),
    ):
        with st.spinner("Indexing sample PDF into Pinecone (Stages 01–05)..."):
            _ingest_pdf_bytes(
                sample_pdf_path.name,
                sample_pdf_path.read_bytes(),
                board_slot=board_slot,
                paired_video=paired_sample_video,
            )

# ==============================================================================
# STATE 2: REACTIVE AUDIT & CHAT WORKSPACE (Appears after PDF is active)
# ==============================================================================
else:
    render_live_ingestion_board(
        active_step=6,
        doc_name=st.session_state.selected_doc_name,
        page_count=st.session_state.selected_doc_pages,
        vector_count=st.session_state.selected_doc_chunks,
        elapsed_sec=st.session_state.get("last_ingest_sec"),
    )

    if st.session_state.get("suggested_questions"):
        st.caption("💡 **SUGGESTED QUESTIONS (DERIVED FROM YOUR INGESTED PDF & PROJECT):**")
        q_cols = st.columns(4)
        for q_idx, q_text in enumerate(st.session_state["suggested_questions"][:4]):
            with q_cols[q_idx]:
                if st.button(f"👉 {q_text}", key=f"post_ingest_q_{q_idx}", use_container_width=True):
                    st.session_state.queued_pill_prompt = q_text
                    st.rerun()

    if st.session_state.paired_sample_video and len(st.session_state.messages) <= 1:
        sp = st.session_state.paired_sample_video
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        with c1:
            st.info(f"**Paired Lecture Ready:** `{sp['video_url']}` — Click to fact-check lecture claims against **{st.session_state.selected_doc_name}** and surface supporting PDF mechanisms.")
        with c2:
            if st.button("▶️ Audit Paired Lecture", type="primary", use_container_width=True):
                st.session_state.queued_pill_prompt = f"Audit this lecture against the whole book: {sp['video_url']}"
                st.rerun()

    # Render Chat & Audit History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            _render_source_mode_badge(msg.get("source_mode", ""), float(msg.get("top_score", 0.0) or 0.0))
            missed = msg.get("missed_topics") or msg.get("gap_topics") or []
            if missed and isinstance(missed, list) and len(missed) > 0:
                with st.expander(f"⚠️ Uncovered Syllabus Gaps ({len(missed)})", expanded=True):
                    for g in missed[:10]:
                        if isinstance(g, dict):
                            sec = g.get("section_title") or f"Page {g.get('page_number', '?')}"
                            desc = g.get("summary") or g.get("description") or g.get("reason") or g.get("explanation") or ""
                            pg = g.get("page_number", "")
                            pg_str = f" (p. {pg})" if pg else ""
                            st.markdown(f"- **{sec}{pg_str}**: {desc}")
                        elif isinstance(g, str):
                            st.markdown(f"- {g}")

            sources = msg.get("sources") or msg.get("citations") or []
            _render_sources_and_eval_link(sources, eval_turn_id=msg.get("eval_turn_id"))

# ==============================================================================
# ROOT-LEVEL PINNED CHAT INPUT (Always accessible at bottom)
# ==============================================================================
typed_prompt = st.chat_input(
    "Ask about this project, ask about your PDF, or paste a YouTube lecture URL to audit..."
)
active_prompt = st.session_state.pop("queued_pill_prompt", None) or typed_prompt

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    for tok in active_prompt.split():
        if "youtube.com/" in tok or "youtu.be/" in tok:
            st.session_state.active_video_url = tok.strip("()[]<>.,")
            break

    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        final_payload, err_msg = None, None
        with st.status("🚀 Starting chat turn...", expanded=True) as status:
            payload = {
                "session_id": st.session_state.session_id,
                "user_id": st.session_state.visitor_id,
                "doc_id": st.session_state.selected_doc_id,
                "message": active_prompt,
                "video_url": st.session_state.active_video_url if st.session_state.awaiting_scope else None,
                "prior_clarification_asked": st.session_state.awaiting_scope,
                "user_gemini_key": st.session_state.get("byok_gemini_key") or None,
                "user_groq_key": st.session_state.get("byok_groq_key") or None,
            }
            try:
                with requests.post(f"{API_BASE}/chat/turn/stream", json=payload, stream=True, timeout=120) as r:
                    if r.status_code != 200:
                        try:
                            err_data = r.json()
                            err_msg = err_data.get("detail") or err_data.get("message") or f"HTTP {r.status_code}: {r.text}"
                        except Exception:
                            err_msg = f"HTTP {r.status_code}: {r.text}"
                    else:
                        for raw_line in r.iter_lines(decode_unicode=True):
                            if not raw_line:
                                continue
                            line_str = raw_line.strip()
                            json_str = line_str[6:].strip() if line_str.startswith("data: ") else line_str
                            try:
                                evt = json.loads(json_str)
                            except Exception:
                                continue
                            if not isinstance(evt, dict):
                                continue

                            evt_type = evt.get("type", "")
                            if evt_type == "stage":
                                status.update(label=evt.get("text", "Processing..."), state="running")
                            elif evt_type in ("done", "result", "final"):
                                final_payload = evt.get("payload") if isinstance(evt.get("payload"), dict) else evt
                            elif evt_type == "error":
                                err_msg = evt.get("text") or evt.get("detail") or evt.get("message") or "An error occurred during processing."
                            elif any(k in evt for k in ("reply", "chat_response", "answer", "final_answer", "content", "payload")):
                                final_payload = evt.get("payload") if isinstance(evt.get("payload"), dict) else evt

                        if final_payload is None and not err_msg:
                            try:
                                raw_json = r.json()
                                if isinstance(raw_json, dict):
                                    if "error" in raw_json or "detail" in raw_json:
                                        err_msg = raw_json.get("error") or raw_json.get("detail")
                                    else:
                                        final_payload = raw_json.get("payload") if isinstance(raw_json.get("payload"), dict) else raw_json
                            except Exception:
                                pass
            except Exception as exc:
                err_msg = str(exc)

            elapsed = round(time.perf_counter() - t0, 2)
            if err_msg:
                status.update(label=f"Failed ({elapsed:.2f}s)", state="error")
            elif final_payload is not None:
                status.update(label=f"Completed in {elapsed:.2f}s", state="complete", expanded=False)
            else:
                status.update(label=f"Failed ({elapsed:.2f}s)", state="error")

        # Render final response OUTSIDE st.status so it stays openly visible!
        if err_msg:
            st.error(err_msg)
        elif final_payload is not None:
            has_byok = bool(st.session_state.get("byok_gemini_key") or st.session_state.get("byok_groq_key"))
            if not has_byok:
                st.session_state.guest_calls_used += 1

            final_answer = (
                final_payload.get("reply")
                or final_payload.get("chat_response")
                or final_payload.get("answer")
                or final_payload.get("final_answer")
                or final_payload.get("response")
                or final_payload.get("message")
                or final_payload.get("content")
                or ""
            ).strip()

            final_sources = (
                final_payload.get("citations")
                or final_payload.get("sources")
                or final_payload.get("retrieved_evidence")
                or final_payload.get("cited_chunks")
                or []
            )

            final_missed_topics = (
                final_payload.get("missed_topics")
                or final_payload.get("gap_topics")
                or final_payload.get("missed_gaps")
                or []
            )

            if not final_answer:
                error_detail = (
                    final_payload.get("error")
                    or final_payload.get("detail")
                    or "Audit pipeline returned an empty response."
                )
                st.error(f"⚠️ {error_detail}")
            else:
                trace_data = final_payload.get("trace") or {}
                st.session_state.last_audit_trace = {
                    "elapsed_sec": elapsed,
                    "latency_ms": trace_data.get("latency_ms", elapsed * 1000),
                    "windows_count": trace_data.get("windows_count", 0),
                    "sections_checked": trace_data.get("sections_checked", 0),
                    "evaluator_status": trace_data.get("evaluator_status", "passed"),
                    "retry_count": trace_data.get("retry_count", 0),
                }

                # Save per-turn telemetry record for the Evaluation Metrics dashboard
                turn_id = len(st.session_state.setdefault("eval_history", [])) + 1
                turn_eval_record = {
                    "turn_id": turn_id,
                    "timestamp": time.strftime("%H:%M:%S"),
                    "doc_name": st.session_state.get("selected_doc_name") or "Active PDF",
                    "query_preview": active_prompt[:90],
                    "latency_sec": elapsed,
                    "context_precision_at_3": float(trace_data.get("context_precision_at_3", 0.0)),
                    "reciprocal_rank": float(trace_data.get("reciprocal_rank", 0.0)),
                    "grounding_rate": float(trace_data.get("grounding_rate", 0.0)),
                    "verified_count": int(trace_data.get("verified_count", 0)),
                    "total_segments": int(trace_data.get("total_segments", 0)),
                    "retrieval_rows": trace_data.get("retrieval_rows", []),
                    "latency_breakdown": trace_data.get("latency_breakdown", {}),
                    "generated_answer": final_answer,
                    "retrieved_context": "\n---\n".join(
                        str(s.get("text") or s.get("parent_text") or "")[:900]
                        for s in final_sources[:3]
                    ),
                }
                st.session_state["eval_history"].append(turn_eval_record)
                st.session_state["selected_eval_turn"] = turn_id

                # 1. Final Answer + Source Badge
                st.markdown(final_answer)
                _render_source_mode_badge(
                    trace_data.get("source_mode", ""),
                    float(trace_data.get("top_score", 0.0) or 0.0),
                )

                # 2. Missed Topics Table / Expander
                if final_missed_topics and isinstance(final_missed_topics, list) and len(final_missed_topics) > 0:
                    with st.expander(f"⚠️ Uncovered Syllabus Gaps ({len(final_missed_topics)})", expanded=True):
                        for g in final_missed_topics[:10]:
                            if isinstance(g, dict):
                                sec = g.get("section_title") or f"Page {g.get('page_number', '?')}"
                                desc = g.get("summary") or g.get("description") or g.get("reason") or g.get("explanation") or ""
                                pg = g.get("page_number", "")
                                pg_str = f" (p. {pg})" if pg else ""
                                st.markdown(f"- **{sec}{pg_str}**: {desc}")
                            elif isinstance(g, str):
                                st.markdown(f"- {g}")

                # 3. Verified Document Sources Cards + Direct Link to Evaluation Dashboard
                _render_sources_and_eval_link(final_sources, eval_turn_id=turn_id)

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": final_answer,
                        "sources": final_sources,
                        "missed_topics": final_missed_topics,
                        "eval_turn_id": turn_id,
                        "source_mode": trace_data.get("source_mode", ""),
                        "top_score": float(trace_data.get("top_score", 0.0) or 0.0),
                    }
                )
                st.session_state.awaiting_scope = (
                    "would you like to analyze this video" in final_answer.lower()
                    or bool(final_payload.get("awaiting_scope"))
                )
        else:
            st.error("⚠️ Connection closed without returning a response.")
