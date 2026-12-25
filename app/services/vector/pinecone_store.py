import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional
from pinecone import Pinecone
from app.config import get_settings
from app.services.retrieval.embedding import embed_texts


@lru_cache(maxsize=1)
def get_pinecone_index():
    settings = get_settings()
    api_key = os.getenv("PINECONE_API_KEY") or settings.PINECONE_API_KEY
    index_name = os.getenv("PINECONE_INDEX_NAME") or settings.PINECONE_INDEX_NAME
    return Pinecone(api_key=api_key).Index(index_name)


def upsert_document_chunks(
    doc_id: str,
    filename: str,
    chunks: List[Dict[str, Any]],
    batch_size: int = 64,
    max_batch_bytes: int = 1_400_000,  # Stay safely under Pinecone's 2MB hard limit
    max_batch_vectors: int = 50,
    progress_cb: Optional[Callable[[str], None]] = None,
    id_offset: int = 0,
) -> int:
    """Embeds and upserts chunks in bounded 64-vector batches with gc.collect() to prevent OOM."""
    if not chunks:
        return 0

    texts = [
        str(c.get("text") or c.get("child_text") or c.get("parent_text") or "").strip()
        for c in chunks
    ]
    # Drop ultra-short heading-only chunks (< 15 words) unless they contain tables/diagrams
    valid_pairs = [
        (c, t)
        for c, t in zip(chunks, texts)
        if t and (
            len(t.split()) >= 15
            or "[TABLE]" in t
            or "[OCR_DIAGRAM_TEXT]" in t
            or "[Diagram " in t
        )
    ]
    if not valid_pairs:
        return 0

    index = get_pinecone_index()
    step_size = max(1, min(batch_size, 64))
    total_records = 0

    for start in range(0, len(valid_pairs), step_size):
        slice_pairs = valid_pairs[start : start + step_size]
        slice_chunks, slice_texts = zip(*slice_pairs)

        # 1. Hosted embedding via Pinecone Inference API (64 vectors max per batch)
        vectors = embed_texts(list(slice_texts), is_query=False, batch_size=step_size)

        # 2. Pack into byte-safe (<1.4MB) & vector-bounded Pinecone upsert batches
        upsert_batches: List[List[Dict[str, Any]]] = []
        current_batch: List[Dict[str, Any]] = []
        current_bytes = 0

        for offset, (chunk, text, vec) in enumerate(zip(slice_chunks, slice_texts, vectors)):
            idx = id_offset + start + offset
            record = {
                "id": f"{doc_id}_p{chunk.get('page_number', idx + 1)}_{idx}",
                "values": vec,
                "metadata": {
                    "doc_id": doc_id,
                    "doc_name": filename,
                    "filename": filename,
                    "section_title": str(chunk.get("section_title") or "Overview")[:120],
                    "chapter": str(chunk.get("chapter") or chunk.get("section_title") or "Overview")[:120],
                    "page_number": int(chunk.get("page_number") or (idx + 1)),
                    "text": text[:2800],
                    "parent_text": str(chunk.get("parent_text") or text)[:2800],
                    "has_tables": bool(chunk.get("has_tables", False)),
                    "ocr_applied": bool(chunk.get("ocr_applied", False)),
                    "modality": (
                        "diagram_vision"
                        if ("[OCR_DIAGRAM_TEXT]" in text or "[Diagram " in text)
                        else str(chunk.get("modality") or "text")
                    ),
                },
            }
            rec_bytes = len(json.dumps(record).encode("utf-8"))

            if current_batch and (
                current_bytes + rec_bytes > max_batch_bytes
                or len(current_batch) >= max_batch_vectors
            ):
                upsert_batches.append(current_batch)
                current_batch = []
                current_bytes = 0

            current_batch.append(record)
            current_bytes += rec_bytes
            total_records += 1

        if current_batch:
            upsert_batches.append(current_batch)

        # 3. Upsert byte-safe sub-batches for this 64-chunk slice
        if len(upsert_batches) == 1:
            index.upsert(vectors=upsert_batches[0])
        else:
            with ThreadPoolExecutor(max_workers=min(5, len(upsert_batches))) as pool:
                list(pool.map(lambda b: index.upsert(vectors=b), upsert_batches))

        if progress_cb is not None:
            progress_cb(f"Indexed {total_records} / {len(valid_pairs)} vectors...")

        del slice_chunks, slice_texts, vectors, upsert_batches
        gc.collect()

    return total_records


def fetch_scoped_chunks_with_vectors(
    doc_id: str,
    scoped_section_titles: Optional[Any] = None,
    top_k: int = 200,
) -> List[Dict[str, Any]]:
    """
    Safe Pinecone fetcher for syllabus gap auditing:
      - Always queries by doc_id to retrieve book vectors
      - If scoped_section_titles is provided and matches are found, returns those scoped sections
      - Never returns 0 sections if the document exists in Pinecone
    """
    if not doc_id:
        return []

    index = get_pinecone_index()
    flt: Dict[str, Any] = {"doc_id": {"$eq": doc_id}}

    # Non-zero probe vector
    query_vector = [0.0] * 768
    query_vector[0] = 1.0

    res = index.query(
        vector=query_vector,
        filter=flt,
        top_k=min(max(top_k, 200), 1000),
        include_metadata=True,
        include_values=True,
    )
    raw_matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
    matches = list(raw_matches or [])

    if scoped_section_titles:
        targets = [str(t).lower().strip() for t in scoped_section_titles if str(t).strip()]
        if targets:
            filtered = [
                m for m in matches
                if any(
                    t in str((m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}).get("section_title", "").lower()
                    or t in str((m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}).get("chapter", "").lower()
                    or t in str((m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}).get("text", "")[:200].lower()
                    for t in targets
                )
            ]
            # Never return 0 sections if the document exists in Pinecone!
            if filtered:
                matches = filtered

    chunks: List[Dict[str, Any]] = []
    for match in matches:
        md = (match.get("metadata") if isinstance(match, dict) else getattr(match, "metadata", {})) or {}
        values = match.get("values") if isinstance(match, dict) else getattr(match, "values", None)
        if values is None:
            continue
        mid = match.get("id", "") if isinstance(match, dict) else getattr(match, "id", "")
        score = match.get("score", 0.0) if isinstance(match, dict) else getattr(match, "score", 0.0)
        chunks.append(
            {
                "chunk_id": mid,
                "doc_id": md.get("doc_id", doc_id),
                "doc_name": md.get("doc_name") or md.get("filename", ""),
                "section_title": md.get("section_title", ""),
                "chapter": md.get("chapter", ""),
                "page_number": int(md.get("page_number") or 1),
                "modality": md.get("modality", ""),
                "figure_kind": md.get("figure_kind", ""),
                "text": md.get("parent_text")
                or md.get("child_text")
                or md.get("text", ""),
                "child_text": md.get("text") or md.get("child_text", ""),
                "parent_text": md.get("parent_text", ""),
                "score": round(float(score or 0.0), 4),
                "values": values,
                "has_tables": bool(md.get("has_tables", False)),
                "ocr_applied": bool(md.get("ocr_applied", False)),
            }
        )

    chunks.sort(
        key=lambda chunk: (
            chunk["page_number"],
            chunk["section_title"],
            chunk["chunk_id"],
        )
    )
    return chunks


def query_doc_chunks(
    doc_id: str,
    query: str,
    top_k: int = 6,
    rerank_top_n: int = 3,
    sections_list: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Asymmetric Pinecone query + section-scoped priority + FlashRank reranking
    with sibling-parent deduplication. Preserves BGE cosine `score` (for 0.35 gating)
    alongside `rerank_score`.
    """
    if not doc_id or not (query or "").strip():
        return []

    from app.services.vector.reranker import hybrid_rrf_rerank, rerank_chunks

    raw_vec = embed_texts([query.strip()], is_query=True, batch_size=1)[0]
    q_vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
    index = get_pinecone_index()

    q_lower = query.lower()
    matched_section = None
    for s in (sections_list or []):
        s_title = (s.get("section_title", "") if isinstance(s, dict) else str(s)).strip()
        if len(s_title) >= 4 and s_title.lower() in q_lower:
            if matched_section is None or len(s_title) > len(matched_section):
                matched_section = s_title

    raw_matches = []
    if matched_section:
        sec_res = index.query(
            vector=q_vec,
            filter={"doc_id": {"$eq": doc_id}, "section_title": {"$eq": matched_section}},
            top_k=max(top_k, 10),
            include_metadata=True,
            include_values=False,
        )
        sec_matches = sec_res.get("matches", []) if isinstance(sec_res, dict) else getattr(sec_res, "matches", [])
        raw_matches.extend(sec_matches)

    res = index.query(
        vector=q_vec,
        filter={"doc_id": {"$eq": doc_id}},
        top_k=max(top_k, 30),
        include_metadata=True,
        include_values=False,
    )
    gen_matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
    raw_matches.extend(gen_matches)

    candidates: List[Dict[str, Any]] = []
    seen_keys = set()
    for m in raw_matches:
        meta = (m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}
        sec_title = str(meta.get("section_title") or "").strip()
        child_txt = str(meta.get("text") or meta.get("child_text") or "").strip()
        parent_txt = str(meta.get("parent_text") or child_txt).strip()
        if not parent_txt:
            continue
        if "table of contents" in sec_title.lower() or parent_txt.count("....") >= 3:
            continue
        if (
            len(child_txt.split()) < 15
            and "[OCR_DIAGRAM_TEXT]" not in parent_txt
            and "[TABLE]" not in parent_txt
        ):
            continue

        p_num = int(meta.get("page_number") or 1)
        dedup_key = (p_num, sec_title, parent_txt[:120])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        dense_score = float(m.get("score") if isinstance(m, dict) else getattr(m, "score", 0.0) or 0.0)
        candidates.append(
            {
                "chunk_id": str(m.get("id") if isinstance(m, dict) else getattr(m, "id", "") or ""),
                "page_number": p_num,
                "section_title": sec_title or f"Page {p_num}",
                "modality": str(meta.get("modality") or "text"),
                "text": child_txt or parent_txt,
                "parent_text": parent_txt,
                "score": round(dense_score, 4),
                "dense_score": round(dense_score, 4),
            }
        )

    if not candidates:
        return []

    hybrid_candidates = hybrid_rrf_rerank(query.strip(), candidates, top_k=6) or candidates[:6]
    try:
        reranked = rerank_chunks(query.strip(), hybrid_candidates, top_k=len(hybrid_candidates)) or hybrid_candidates
    except Exception:
        reranked = hybrid_candidates

    seen_parents: set[str] = set()
    unique: List[Dict[str, Any]] = []
    for item in reranked:
        sig = (item.get("parent_text") or item.get("text") or "")[:160].strip()
        if sig and sig not in seen_parents:
            seen_parents.add(sig)
            unique.append(item)

    return unique[:rerank_top_n]


def list_indexed_documents(max_scan: int = 1000) -> List[Dict[str, Any]]:
    """Discovers existing documents stored in Pinecone so Streamlit Cloud remembers them after a reboot."""
    idx = get_pinecone_index()
    stats = idx.describe_index_stats()
    dim = int((stats.get("dimension") if isinstance(stats, dict) else getattr(stats, "dimension", 768)) or 768)

    probe = [0.0] * dim
    probe[0] = 1.0
    res = idx.query(
        vector=probe,
        top_k=min(max(1, max_scan), 1000),
        include_metadata=True,
        include_values=False,
    )
    matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])

    seen: Dict[str, Dict[str, Any]] = {}
    for m in matches or []:
        meta = (m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})) or {}
        d_id = meta.get("doc_id")
        if not d_id:
            continue
        pno = int(meta.get("page_number") or 0)
        entry = seen.setdefault(
            str(d_id),
            {
                "doc_id": str(d_id),
                "filename": str(meta.get("filename") or meta.get("doc_name") or d_id),
                "page_count": pno,
                "chunk_count": 0,
            },
        )
        entry["chunk_count"] += 1
        if pno > entry["page_count"]:
            entry["page_count"] = pno

    # Enrich with exact page_count / chunk_count / suggested_questions from Neon if present
    try:
        from app.services.db.repository import list_documents

        db_by_id = {str(d.get("doc_id")): d for d in (list_documents() or []) if d.get("doc_id")}
        for d_id, entry in seen.items():
            db_doc = db_by_id.get(d_id)
            if db_doc:
                if db_doc.get("filename") or db_doc.get("doc_name"):
                    entry["filename"] = db_doc.get("filename") or db_doc.get("doc_name")
                if db_doc.get("page_count"):
                    entry["page_count"] = db_doc["page_count"]
                if db_doc.get("chunk_count"):
                    entry["chunk_count"] = db_doc["chunk_count"]
                if db_doc.get("suggested_questions"):
                    entry["suggested_questions"] = db_doc["suggested_questions"]
    except Exception:
        pass

    return sorted(seen.values(), key=lambda x: (x["filename"].lower(), x["doc_id"]))


__all__ = [
    "fetch_scoped_chunks_with_vectors",
    "get_pinecone_index",
    "list_indexed_documents",
    "query_doc_chunks",
    "upsert_document_chunks",
]
