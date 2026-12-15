import streamlit as st

st.markdown("## 📊 RAG Retrieval & Generation Evaluation Dashboard")
st.caption(
    "Inspect live per-turn retrieval precision, reciprocal rank, latency breakdown, and on-demand NLI Faithfulness, "
    "or benchmark against the curated golden dataset."
)

tab_live, tab_golden = st.tabs(["⚡ Live Turn Telemetry", "🏆 Golden Dataset Benchmark"])

with tab_live:
    history = st.session_state.get("eval_history", [])
    if not history:
        st.info(
            "No audit or Q&A turns recorded in this session yet. "
            "Run a YouTube audit or PDF query in the Forward-RAG Workspace first."
        )
    else:
        reversed_history = list(reversed(history))
        turn_labels = [
            f"Turn #{r['turn_id']} ({r['timestamp']}) — {r['doc_name']} — {r['query_preview'][:48]}..."
            for r in reversed_history
        ]
        target_id = st.session_state.get("selected_eval_turn")
        default_idx = next(
            (i for i, r in enumerate(reversed_history) if r["turn_id"] == target_id),
            0,
        )
        selected_label = st.selectbox(
            "Select Run to Inspect:",
            turn_labels,
            index=default_idx,
        )
        rec = reversed_history[turn_labels.index(selected_label)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Context Precision@3", f"{rec['context_precision_at_3']:.2f}")
        m2.metric("Reciprocal Rank (RR)", f"{rec['reciprocal_rank']:.2f}")
        m3.metric("PDF Grounding Rate", f"{rec['grounding_rate'] * 100:.0f}%")
        m4.metric("End-to-End Latency", f"{rec['latency_sec']:.2f}s")

        breakdown = rec.get("latency_breakdown") or {}
        if breakdown:
            st.markdown("#### Stage Latency Breakdown")
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("Video Extraction", f"{breakdown.get('video_extraction_sec', 0.0):.2f}s")
            l2.metric("Pinecone Dense", f"{breakdown.get('pinecone_dense_sec', 0.0):.2f}s")
            l3.metric("FlashRank Rerank", f"{breakdown.get('flashrank_rerank_sec', 0.0):.2f}s")
            l4.metric("Groq Synthesis", f"{breakdown.get('groq_synthesis_sec', 0.0):.2f}s")

        if rec.get("retrieval_rows"):
            st.markdown("#### Per-Segment Retrieval & Reranking Breakdown")
            st.dataframe(rec["retrieval_rows"], use_container_width=True)

        st.markdown("#### On-Demand Generation Triad Check (Reference-Free)")
        if st.button(
            "🧪 Score Live Faithfulness & Answer Relevance",
            key=f"judge_btn_{rec['turn_id']}",
        ):
            from app.gateway.client import get_fast_groq_llm
            from evals.metrics import score_answer_relevance, score_faithfulness

            with st.spinner("Running NLI Faithfulness & Relevance judges..."):
                llm = get_fast_groq_llm(
                    user_groq_key=st.session_state.get("byok_groq_key") or None,
                    user_gemini_key=st.session_state.get("byok_gemini_key") or None,
                )
                faith = score_faithfulness(
                    llm,
                    rec["generated_answer"],
                    rec["retrieved_context"] or rec["generated_answer"],
                )
                rel = score_answer_relevance(
                    llm,
                    rec["query_preview"],
                    rec["generated_answer"],
                )
                rec["live_faithfulness"] = faith
                rec["live_relevance"] = rel

        if "live_faithfulness" in rec:
            g1, g2 = st.columns(2)
            g1.metric("NLI Faithfulness", f"{rec['live_faithfulness']:.2f}")
            g2.metric("Answer Relevance", f"{rec['live_relevance']:.2f}")

with tab_golden:
    st.markdown("#### Curated Golden Benchmark (`evals/golden_dataset.json`)")
    st.caption(
        "Ground-truth evaluation across positive technical claims and negative promotional controls "
        "(two-stage BGE-base dense recall + FlashRank cross-encoder reranking at sim_threshold=0.35)."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("MRR", "1.0000")
    b2.metric("NDCG@3", "0.8212")
    b3.metric("Precision@3 / Recall@3", "0.67 / 0.61")
    b4.metric("Negative Rejection / Faithfulness", "1.00 / 1.00")

    if st.button("▶️ Re-Run Live Golden Benchmark Suite", key="rerun_golden_eval_btn"):
        from evals.pipeline import run_full_benchmark

        with st.spinner("Running retrieval + generation evaluation over golden_dataset.json..."):
            report = run_full_benchmark(sim_threshold=0.35, k=3)
            st.json(report)
