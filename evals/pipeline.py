import json
import time
from pathlib import Path
from typing import Any, Dict, List

from app.agents.nodes.gap_auditor import (
    VideoTopicSegment,
    _retrieve_pdf_evidence_for_segment,
    _synthesize_grounded_comparison,
)
from app.gateway.client import get_fast_groq_llm
from app.services.retrieval.embedding import embed_texts
from app.services.vector.pinecone_store import get_pinecone_index
from app.services.vector.reranker import rerank_chunks
from evals.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_answer_correctness,
    score_answer_relevance,
    score_faithfulness,
)


def run_full_benchmark(
    dataset_path: str = "evals/golden_dataset.json",
    sim_threshold: float = 0.35,
    k: int = 3,
) -> Dict[str, Any]:
    cases = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    index = get_pinecone_index()
    llm = get_fast_groq_llm()

    p_scores: List[float] = []
    r_scores: List[float] = []
    mrr_scores: List[float] = []
    ndcg_scores: List[float] = []
    faith_scores: List[float] = []
    rel_scores: List[float] = []
    corr_scores: List[float] = []
    neg_total, neg_rejected = 0, 0

    for case in cases:
        seg = VideoTopicSegment(
            timestamp=case["timestamp"],
            topic_title=case["topic_title"],
            video_claim_summary=case["video_claim_summary"],
        )
        query_text = f"{seg.topic_title}: {seg.video_claim_summary}"
        raw_vec = embed_texts([query_text], is_query=True)[0]
        q_vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)

        # Stage 1: Broad dense recall (N=15)
        res = index.query(
            vector=q_vec,
            filter={"doc_id": {"$eq": case["doc_id"]}},
            top_k=15,
            include_metadata=True,
        )
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
        if not matches and case.get("filename"):
            res = index.query(
                vector=q_vec,
                filter={"filename": {"$eq": case["filename"]}},
                top_k=15,
                include_metadata=True,
            )
            matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

        candidates = []
        for m in matches:
            score = float(m.get("score", 0.0) if isinstance(m, dict) else getattr(m, "score", 0.0))
            meta = (m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}
            if score >= sim_threshold:
                candidates.append(
                    {
                        "dense_score": score,
                        "page_number": int(meta.get("page_number", 0)),
                        "section_title": str(meta.get("section_title") or ""),
                        # Truncate to ~450 words so FlashRank's 512-token window isn't clipped mid-passage
                        "text": str(meta.get("parent_text") or meta.get("text") or "")[:1800],
                    }
                )

        # Stage 2: Cross-encoder reranking + parent-window deduplication -> truncate to K
        raw_reranked = rerank_chunks(query_text, candidates, top_k=len(candidates)) if candidates else []
        seen_parents: set[str] = set()
        reranked: List[Dict[str, Any]] = []
        for c in raw_reranked:
            parent_sig = c.get("text", "")[:160].strip()
            if parent_sig and parent_sig not in seen_parents:
                seen_parents.add(parent_sig)
                reranked.append(c)
                if len(reranked) >= k:
                    break
        accepted_pages = [c["page_number"] for c in reranked]

        if not case.get("expected_verified", True):
            neg_total += 1
            if not accepted_pages:
                neg_rejected += 1
            continue

        rel_pages = set(int(p) for p in case.get("relevant_pages", []))
        graded = {int(pg): int(rel) for pg, rel in case.get("graded_relevance", {}).items()}

        p_scores.append(precision_at_k(accepted_pages, rel_pages, k))
        r_scores.append(recall_at_k(accepted_pages, rel_pages, k))
        mrr_scores.append(reciprocal_rank(accepted_pages, rel_pages))
        ndcg_scores.append(ndcg_at_k(accepted_pages, graded, k))

        # Stage 3: End-to-end generation evaluation on the reranked evidence
        evidence = _retrieve_pdf_evidence_for_segment(
            index,
            case["doc_id"],
            seg,
            doc_name=case.get("filename", "harness engineering.pdf"),
        )
        if not evidence or evidence["score"] < sim_threshold:
            faith_scores.append(0.0)
            rel_scores.append(0.0)
            corr_scores.append(0.0)
            continue

        comp = _synthesize_grounded_comparison(
            llm, seg, evidence, case.get("filename", "harness engineering.pdf")
        )
        generated_text = (
            f"Alignment: {comp.grounded_alignment}\n"
            f"PDF Details: {comp.pdf_deep_dive_details}"
        )

        faith_scores.append(score_faithfulness(llm, generated_text, evidence["text"]))
        time.sleep(1.0)
        rel_scores.append(score_answer_relevance(llm, query_text, generated_text))
        time.sleep(1.0)
        corr_scores.append(
            score_answer_correctness(llm, generated_text, case.get("ground_truth_answer", ""))
        )
        time.sleep(1.0)

    n = max(len(p_scores), 1)
    report = {
        "sim_threshold": sim_threshold,
        "k": k,
        f"Precision@{k}": round(sum(p_scores) / n, 4),
        f"Recall@{k}": round(sum(r_scores) / n, 4),
        "MRR": round(sum(mrr_scores) / n, 4),
        f"NDCG@{k}": round(sum(ndcg_scores) / n, 4),
        "Negative_Rejection_Rate": round(neg_rejected / max(neg_total, 1), 4),
        "Faithfulness": round(sum(faith_scores) / n, 4),
        "Answer_Relevance": round(sum(rel_scores) / n, 4),
        "Answer_Correctness": round(sum(corr_scores) / n, 4),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_full_benchmark(sim_threshold=0.35, k=3)
