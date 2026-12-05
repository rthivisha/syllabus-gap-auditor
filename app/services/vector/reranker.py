"""
Re-export FlashRank ranker and chunk reranking helper for vector retrieval services.
"""
from typing import Any, Dict, List

from app.services.retrieval.ranking_service import get_flashranker, rerank_pairs

get_flashrank_ranker = get_flashranker


def rerank_chunks(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rerank candidate chunk dictionaries with FlashRank cross-encoder scores."""
    if not candidates or top_k <= 0:
        return []
    pairs = [
        (query, str(c.get("text") or c.get("child_text") or c.get("quote") or "")[:1800])
        for c in candidates
    ]
    scores = rerank_pairs(pairs)
    ranked = [
        {**c, "rerank_score": round(float(score), 4)}
        for c, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]


__all__ = ["get_flashrank_ranker", "get_flashranker", "rerank_chunks", "rerank_pairs"]
