import json
import math
import re
from typing import Any, Dict, List, Sequence, Set

from langchain_core.messages import HumanMessage, SystemMessage


def _normalize_tokens(items: List[str]) -> Set[str]:
    tokens: Set[str] = set()
    for item in items:
        for tok in re.findall(r"[a-z0-9]+", item.lower()):
            if len(tok) > 2:
                tokens.add(tok)
    return tokens


def compute_gap_metrics(
    predicted_topics: List[str], expected_topics: List[str]
) -> Dict[str, float]:
    """
    Zero-LLM-cost deterministic metrics comparing predicted missed topics
    against golden ground-truth omissions.
    """
    pred_set = {p.strip().lower() for p in predicted_topics if p.strip()}
    exp_set = {e.strip().lower() for e in expected_topics if e.strip()}

    # Token-level Jaccard overlap (resilient to minor phrasing differences)
    pred_toks = _normalize_tokens(predicted_topics)
    exp_toks = _normalize_tokens(expected_topics)
    jaccard = len(pred_toks & exp_toks) / max(1, len(pred_toks | exp_toks))

    # Fuzzy topic-level Precision & Recall
    matched = sum(
        1 for exp in exp_set if any(exp in pred or pred in exp for pred in pred_set)
    )
    precision = (
        matched / max(1, len(pred_set)) if pred_set else (1.0 if not exp_set else 0.0)
    )
    recall = matched / max(1, len(exp_set)) if exp_set else 1.0
    false_omission_rate = 1.0 - recall

    return {
        "jaccard_overlap": round(jaccard, 4),
        "gap_precision": round(precision, 4),
        "gap_recall": round(recall, 4),
        "false_omission_rate": round(false_omission_rate, 4),
    }


def precision_at_k(retrieved_pages: Sequence[int], relevant_pages: Set[int], k: int) -> float:
    """Fraction of top-k retrieved PDF pages that are ground-truth relevant."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_pages)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for p in top_k if p in relevant_pages)
    return round(hits / len(top_k), 4)


def recall_at_k(retrieved_pages: Sequence[int], relevant_pages: Set[int], k: int) -> float:
    """Fraction of all ground-truth relevant PDF pages captured in top-k."""
    if not relevant_pages:
        # For unanswerable / external-only segments, recall is 1.0 if nothing was falsely accepted
        return 1.0 if not list(retrieved_pages)[:k] else 0.0
    top_k = set(list(retrieved_pages)[:k])
    hits = len(top_k.intersection(relevant_pages))
    return round(hits / len(relevant_pages), 4)


def reciprocal_rank(retrieved_pages: Sequence[int], relevant_pages: Set[int]) -> float:
    """1 / rank of the first ground-truth relevant PDF page (1-indexed)."""
    if not relevant_pages:
        return 1.0 if not retrieved_pages else 0.0
    for idx, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(
    retrieved_pages: Sequence[int],
    graded_relevance: Dict[int, int],
    k: int,
) -> float:
    """
    Normalized Discounted Cumulative Gain @ K using graded relevance {page: 0|1|2}.
    2 = Exact definition / primary section, 1 = Supporting context, 0 = Irrelevant.
    """
    if k <= 0 or not graded_relevance:
        return 1.0 if not retrieved_pages and not graded_relevance else 0.0

    top_k = list(retrieved_pages)[:k]
    seen_pages: Set[int] = set()
    dcg = 0.0
    for idx, page in enumerate(top_k, start=1):
        rel = 0 if page in seen_pages else graded_relevance.get(page, 0)
        seen_pages.add(page)
        dcg += (2**rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted(graded_relevance.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def _parse_judge_score(raw_text: str) -> float:
    text = (raw_text or "").strip()
    m = re.search(r"(\{.*?\})", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1))
            val = float(data.get("score", 0.0))
            return round(max(0.0, min(1.0, val)), 4)
        except Exception:
            pass
    num = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", text)
    return round(float(num.group(1)), 4) if num else 0.0


def score_faithfulness(llm: Any, generated_answer: str, retrieved_context: str) -> float:
    """
    Faithfulness (0.0-1.0): Fraction of claims in `generated_answer` strictly entailed
    by `retrieved_context` with zero unsupported facts or invented citations.
    """
    prompt = (
        "Evaluate FAITHFULNESS of the GENERATED ANSWER against the RETRIEVED CONTEXT.\n"
        "Break the generated answer into atomic factual claims and compute: "
        "(number of claims directly supported by the retrieved context) / (total claims).\n"
        'Return ONLY JSON: {"score": <float between 0.0 and 1.0>, "reason": "<brief>"}\n\n'
        f"=== RETRIEVED CONTEXT ===\n{retrieved_context[:2500]}\n\n"
        f"=== GENERATED ANSWER ===\n{generated_answer}"
    )
    resp = llm.invoke([
        SystemMessage(content="You are a strict NLI faithfulness evaluator. Output JSON only."),
        HumanMessage(content=prompt),
    ])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_judge_score(raw)


def score_answer_relevance(llm: Any, video_query: str, generated_answer: str) -> float:
    """
    Answer Relevance (0.0-1.0): How directly and completely `generated_answer`
    addresses the video topic/claim without irrelevant tangents.
    """
    prompt = (
        "Evaluate ANSWER RELEVANCE of the GENERATED ANSWER to the VIDEO TOPIC & CLAIM.\n"
        "Score 1.0 if it directly verifies and enriches the exact topic; 0.5 if tangential; 0.0 if off-topic.\n"
        'Return ONLY JSON: {"score": <float between 0.0 and 1.0>, "reason": "<brief>"}\n\n'
        f"=== VIDEO TOPIC & CLAIM ===\n{video_query}\n\n"
        f"=== GENERATED ANSWER ===\n{generated_answer}"
    )
    resp = llm.invoke([
        SystemMessage(content="You are a strict RAG relevance evaluator. Output JSON only."),
        HumanMessage(content=prompt),
    ])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_judge_score(raw)


def score_answer_correctness(
    llm: Any, generated_answer: str, ground_truth_answer: str
) -> float:
    """
    Answer Correctness (0.0-1.0): Factual F1 agreement between `generated_answer`
    and the curated `ground_truth_answer`.
    """
    if not ground_truth_answer.strip():
        return 1.0
    prompt = (
        "Evaluate ANSWER CORRECTNESS by comparing the GENERATED ANSWER against the GROUND TRUTH ANSWER.\n"
        "Compute factual F1 overlap (precision and recall of key mechanisms, components, and citations).\n"
        'Return ONLY JSON: {"score": <float between 0.0 and 1.0>, "reason": "<brief>"}\n\n'
        f"=== GROUND TRUTH ANSWER ===\n{ground_truth_answer}\n\n"
        f"=== GENERATED ANSWER ===\n{generated_answer}"
    )
    resp = llm.invoke([
        SystemMessage(content="You are a strict RAG factual correctness judge. Output JSON only."),
        HumanMessage(content=prompt),
    ])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_judge_score(raw)
