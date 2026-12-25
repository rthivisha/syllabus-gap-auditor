import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import get_settings
from app.ingestion.chunking.splitter import build_hierarchical_chunks
from app.ingestion.loaders.pdf_loader import (
    build_sections_from_raw_pages,
    load_pdf_sections,
)
from app.ingestion.loaders.video_loader import extract_video_id, parse_video_source
from app.services.db.crud import register_document
from app.services.db.repository import get_document, log_audit_event, save_document_record
from app.services.retrieval.pinecone_service import PineconeService
from app.services.vector.pinecone_store import upsert_document_chunks

PDF_INDEX_VERSION = 2


def build_safe_doc_id(filename: str, content_bytes: bytes, version: str = "v4") -> str:
    """Builds a deterministic, bounded-length doc_id that always fits inside VARCHAR(64)."""
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    # Cap slug at 40 chars so slug + "-v4-" (4) + hash (10) = max 54 chars (< VARCHAR(64))
    short_slug = slug[:40].rstrip("-") or "document"
    digest = hashlib.sha256(content_bytes).hexdigest()[:10]
    return f"{short_slug}-{version}-{digest}"


_BOILERPLATE_TITLES = {
    "figures and tables",
    "table of contents",
    "contents",
    "overview",
    "dailydoseofds.com",
}


def filter_substantive_chunks(child_chunks: List[Dict[str, Any]], min_chars: int = 180) -> List[Dict[str, Any]]:
    """Drops image-only divider pages & header-only stubs unless no chunks meet the threshold."""
    clean = [
        c
        for c in child_chunks
        if len(str(c.get("text") or c.get("parent_text") or "").strip()) >= min_chars
    ]
    return clean if clean else child_chunks


def extract_clean_section_titles(sections: List[Dict[str, Any]]) -> List[str]:
    """Returns deduplicated, non-boilerplate section titles from extracted PDF sections."""
    return list(
        dict.fromkeys(
            s["section_title"]
            for s in sections
            if s.get("section_title")
            and len(s["section_title"].strip()) >= 5
            and s["section_title"].strip().lower() not in _BOILERPLATE_TITLES
            and "dailydoseofds" not in s["section_title"].lower()
        )
    )


def build_starter_prompts(filename: str, section_titles: List[str]) -> List[str]:
    """Generates default starter prompts anchored on the PDF's top extracted sections."""
    top_sec = section_titles[0] if section_titles else "the core chapters"
    second_sec = section_titles[1] if len(section_titles) > 1 else "key architectures"
    return [
        f"Summarize the key topics covered in {filename}",
        f"Explain '{top_sec}' from this PDF",
        f"What are the key concepts in '{second_sec}'?",
        "How does this Syllabus Gap Audit AI project work?",
    ]


def _index_v4_sections(
    doc_id: str,
    clean_name: str,
    sections: List[Dict[str, Any]],
    page_count: int,
    ocr_pages: int,
    uploaded_by: str,
    t0: float,
    batch_size: int = 64,
    step_cb: Optional[Callable[[int, str], None]] = None,
    append_mode: bool = False,
) -> Dict[str, Any]:
    """Runs Stages 03-05 (chunking, 64-batch BGE embedding + Pinecone upsert, Neon registration)."""
    child_chunks = build_hierarchical_chunks(doc_id=doc_id, sections=sections)
    clean_chunks = filter_substantive_chunks(child_chunks)
    if not clean_chunks:
        raise ValueError("No substantive selectable text found in this PDF.")

    prior_doc = (get_document(doc_id) or {}) if append_mode else {}
    prior_chunk_count = int(prior_doc.get("chunk_count") or 0) if append_mode else 0
    prior_page_count = int(prior_doc.get("page_count") or 0) if append_mode else 0
    effective_page_count = max(int(page_count or 0), prior_page_count)

    print(f"[INGEST STAGE 03] Coalesced {len(clean_chunks)} adaptive chunks for {clean_name}...")
    if step_cb:
        step_cb(3, f"Coalesced {len(clean_chunks)} adaptive chunks...")

    print(f"[INGEST STAGE 04-05] Embedding & upserting in batches of {batch_size} for {clean_name}...")
    if step_cb:
        step_cb(4, f"Generating 768-d BGE embeddings (batches of {batch_size})...")

    added_chunks = upsert_document_chunks(
        doc_id=doc_id,
        filename=clean_name,
        chunks=clean_chunks,
        batch_size=batch_size,
        progress_cb=(lambda msg: step_cb(5, msg)) if step_cb else None,
        id_offset=prior_chunk_count,
    )

    new_titles = extract_clean_section_titles(sections)
    if append_mode:
        prior_titles = [
            (s.get("section_title", "") if isinstance(s, dict) else str(s)).strip()
            for s in (prior_doc.get("sections") or [])
        ]
        section_titles = list(dict.fromkeys([t for t in (prior_titles + new_titles) if t]))
        starter_prompts = prior_doc.get("suggested_questions") or build_starter_prompts(clean_name, section_titles)
    else:
        section_titles = new_titles
        starter_prompts = build_starter_prompts(clean_name, section_titles)

    total_chunk_count = prior_chunk_count + added_chunks

    register_document(
        doc_id=doc_id,
        filename=clean_name,
        page_count=effective_page_count,
        chunk_count=total_chunk_count,
        section_titles=section_titles,
        status="ready",
        uploaded_by=uploaded_by,
        suggested_questions=starter_prompts,
    )

    return {
        "status": "ready",
        "doc_id": doc_id,
        "filename": clean_name,
        "doc_name": clean_name,
        "page_count": effective_page_count,
        "chunk_count": total_chunk_count,
        "ocr_pages_processed": ocr_pages,
        "sections": section_titles[:12],
        "suggested_questions": starter_prompts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "from_cache": False,
    }


def process_and_index_pdf(
    file_bytes: bytes,
    filename: str,
    uploaded_by: str = "local_cli",
    force: bool = False,
) -> Dict[str, Any]:
    """Runs the full v4 PDF extraction, chunking, Pinecone indexing, and Neon registration pipeline."""
    if not filename.lower().endswith(".pdf") or not file_bytes:
        raise ValueError("Invalid or empty PDF file.")

    t0 = time.perf_counter()
    clean_name = Path(filename.replace("\\", "/")).name
    doc_id = build_safe_doc_id(clean_name, file_bytes, version="v4")

    if not force:
        existing_doc = get_document(doc_id)
        if existing_doc and existing_doc.get("status") == "ready" and existing_doc.get("chunk_count", 0) > 0:
            return {
                "status": "ready",
                "doc_id": doc_id,
                "filename": clean_name,
                "doc_name": clean_name,
                "page_count": existing_doc.get("page_count", 0),
                "chunk_count": existing_doc.get("chunk_count", 0),
                "sections": existing_doc.get("sections", [])[:12],
                "suggested_questions": existing_doc.get("suggested_questions", []),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "from_cache": True,
            }

    data_dir = get_settings().DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / clean_name
    if not (dest.exists() and dest.stat().st_size == len(file_bytes)):
        dest.write_bytes(file_bytes)

    parsed_pdf = load_pdf_sections(dest)
    if force:
        try:
            from app.services.vector.pinecone_store import get_pinecone_index

            get_pinecone_index().delete(filter={"doc_id": {"$eq": doc_id}})
        except Exception as exc:
            print(f"[INGEST WARN] Could not purge old vectors for {doc_id}: {exc}")

    return _index_v4_sections(
        doc_id=doc_id,
        clean_name=clean_name,
        sections=parsed_pdf["sections"],
        page_count=parsed_pdf["page_count"],
        ocr_pages=parsed_pdf.get("ocr_pages_processed", 0),
        uploaded_by=uploaded_by,
        t0=t0,
        batch_size=64,
    )


def ingest_preextracted_pages(
    doc_name: str,
    page_count: int = 0,
    pages: Optional[List[Dict[str, Any]]] = None,
    uploaded_by: str = "streamlit_client",
    step_cb: Optional[Callable[[int, str], None]] = None,
    existing_doc_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs Stages 02-05 on client-extracted PDF.js pages (supports background append via existing_doc_id)."""
    pages_list = pages or []
    if not doc_name or not pages_list:
        raise ValueError("No pre-extracted pages provided.")

    t0 = time.perf_counter()
    clean_name = Path(doc_name.replace("\\", "/")).name
    if existing_doc_id:
        doc_id = existing_doc_id
    else:
        canonical_bytes = json.dumps(
            [{"p": int(p.get("page_number") or 0), "t": str(p.get("text") or "")[:500]} for p in pages_list[:25]],
            sort_keys=True,
        ).encode("utf-8")
        doc_id = build_safe_doc_id(clean_name, canonical_bytes, version="v4")

        existing_doc = get_document(doc_id)
        if existing_doc and existing_doc.get("status") == "ready" and existing_doc.get("chunk_count", 0) > 0:
            return {
                "status": "ready",
                "doc_id": doc_id,
                "filename": clean_name,
                "doc_name": clean_name,
                "page_count": existing_doc.get("page_count", 0),
                "chunk_count": existing_doc.get("chunk_count", 0),
                "sections": existing_doc.get("sections", [])[:12],
                "suggested_questions": existing_doc.get("suggested_questions", []),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "from_cache": True,
            }

    print(f"[INGEST STAGE 02] Filtering boilerplate & front-matter on {len(pages_list)} pre-extracted pages ({clean_name})...")
    if step_cb:
        step_cb(2, f"Filtering boilerplate & headers across {len(pages_list)} pages...")
    parsed_pdf = build_sections_from_raw_pages(pages=pages_list, page_count=page_count or len(pages_list))
    return _index_v4_sections(
        doc_id=doc_id,
        clean_name=clean_name,
        sections=parsed_pdf["sections"],
        page_count=parsed_pdf["page_count"],
        ocr_pages=0,
        uploaded_by=uploaded_by,
        t0=t0,
        batch_size=64,
        step_cb=step_cb,
        append_mode=bool(existing_doc_id),
    )


def _compute_doc_id(file_path: Path) -> str:
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:12]
    stem = "".join(ch if ch.isalnum() else "-" for ch in file_path.stem.lower()).strip(
        "-"
    )
    return f"{stem[:36]}-{digest}"


def ingest_pdf_document(
    pdf_path: Path,
    uploaded_by: str = "default_user",
    suggested_questions_generator: Optional[
        Callable[[str, List[Dict[str, Any]]], List[str]]
    ] = None,
) -> Dict[str, Any]:
    """
    Step 0 Instant PDF Ingestion:
      1. Writes immediate `status='processing'` row so UI shows it right away.
      2. Parses sections & page spans via PyMuPDF.
      3. Builds Hierarchical Parent-Child chunks & upserts to Pinecone Serverless.
      4. Updates Neon PostgreSQL row to `status='ready'` (or `'failed'` with error details).
    """
    settings = get_settings()
    doc_id = _compute_doc_id(pdf_path)
    doc_name = pdf_path.name

    save_document_record(
        doc_id=doc_id,
        doc_name=doc_name,
        file_path=str(pdf_path),
        uploaded_by=uploaded_by,
        status="processing",
        index_version=PDF_INDEX_VERSION,
    )
    print(f"[INGEST START] {doc_name} (doc_id={doc_id})")

    try:
        parsed = load_pdf_sections(pdf_path)
        sections = parsed["sections"]
        page_count = parsed["page_count"]

        child_chunks = build_hierarchical_chunks(doc_id=doc_id, sections=sections)
        section_summaries = [
            {
                "section_idx": s["section_idx"],
                "section_title": s["section_title"],
                "start_page": s["start_page"],
                "end_page": s["end_page"],
                "summary": s["summary"],
            }
            for s in sections
        ]

        pc_service = PineconeService()
        vector_count = pc_service.upsert_document_vectors(
            doc_id=doc_id,
            doc_name=doc_name,
            child_chunks=child_chunks,
            section_summaries=section_summaries,
        )
        suggested_questions = (
            suggested_questions_generator(doc_name, child_chunks)
            if suggested_questions_generator
            else []
        )

        out_json = settings.PROCESSED_BOOKS_DIR / f"{doc_id}.json"
        out_json.write_text(
            json.dumps(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "index_version": PDF_INDEX_VERSION,
                    "page_count": page_count,
                    "sections": section_summaries,
                    "chunk_count": len(child_chunks),
                    "suggested_questions": suggested_questions,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        save_document_record(
            doc_id=doc_id,
            doc_name=doc_name,
            file_path=str(pdf_path),
            page_count=page_count,
            chunk_count=len(child_chunks),
            sections=section_summaries,
            suggested_questions=suggested_questions,
            uploaded_by=uploaded_by,
            status="ready",
            index_version=PDF_INDEX_VERSION,
        )
        log_audit_event(
            action="document_ingested",
            detail={
                "doc_id": doc_id,
                "doc_name": doc_name,
                "pages": page_count,
                "vectors": vector_count,
            },
            user_id=uploaded_by,
        )
        print(
            f"[INGEST READY] {doc_name} -> {page_count} pages, {vector_count} vectors"
        )

        return {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "index_version": PDF_INDEX_VERSION,
            "page_count": page_count,
            "section_count": len(sections),
            "chunk_count": len(child_chunks),
            "vector_count": vector_count,
            "sections": section_summaries,
            "suggested_questions": suggested_questions,
            "status": "ready",
        }
    except Exception as exc:
        print(f"[INGEST ERROR] {doc_name}: {exc}")
        save_document_record(
            doc_id=doc_id,
            doc_name=doc_name,
            file_path=str(pdf_path),
            sections=[
                {"section_title": f"ERROR: {exc}", "start_page": 0, "end_page": 0}
            ],
            uploaded_by=uploaded_by,
            status="failed",
            index_version=PDF_INDEX_VERSION,
        )
        raise

def get_or_parse_video(
    source: str,
    force_refresh: bool = False,
    user_gemini_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 2 Multimodal Video Ingestion backed by fast local SQLite cache."""
    settings = get_settings()
    video_id = extract_video_id(source)

    with sqlite3.connect(settings.CACHE_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS video_cache (
                video_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        if not force_refresh:
            row = conn.execute(
                "SELECT payload_json FROM video_cache WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row:
                data = json.loads(row[0])
                cached_windows = data.get("windows") or []
                cached_chars = sum(
                    len(str(w.get("combined_text") or "").strip()) for w in cached_windows
                )
                if not data.get("passed_guard") or cached_chars >= 120:
                    data["from_cache"] = True
                    return data

    parsed = parse_video_source(source, user_gemini_key=user_gemini_key)
    parsed["from_cache"] = False

    windows = parsed.get("windows") or []
    transcript_chars = sum(
        len(str(w.get("combined_text") or "").strip()) for w in windows
    )
    if parsed.get("passed_guard") and transcript_chars < 120:
        parsed["passed_guard"] = False
        parsed["guard_reason"] = (
            "YouTube captions could not be fetched from this server (captions disabled or cloud IP blocked). "
            "Try a video with English captions enabled."
        )

    if parsed.get("passed_guard"):
        payload_str = json.dumps(parsed, indent=2)
        with sqlite3.connect(settings.CACHE_DB_PATH) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO video_cache (video_id, payload_json) VALUES (?, ?)",
                (video_id, payload_str),
            )
        (settings.PROCESSED_VIDEOS_DIR / f"video_{video_id}.json").write_text(
            payload_str, encoding="utf-8"
        )

    return parsed
