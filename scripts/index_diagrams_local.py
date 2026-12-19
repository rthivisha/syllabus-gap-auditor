import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import fitz  # PyMuPDF

# Ensure repo root is on sys.path when run from any working directory
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from google import genai
from app.ingestion.vision_enricher import (
    build_diagram_vector_record,
    describe_diagram_image,
    format_diagram_chunk_text,
)
from app.services.vector.pinecone_store import embed_texts, get_pinecone_index

CHECKPOINT_DIR = ROOT_DIR / "data" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def _load_checkpoint(ckpt_path: Path) -> Set[int]:
    if ckpt_path.exists():
        try:
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            return {int(p) for p in data.get("processed_pages", [])}
        except Exception:
            pass
    return set()


def _save_checkpoint(ckpt_path: Path, processed: Set[int], doc_id: str, doc_name: str) -> None:
    payload = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "processed_pages": sorted(processed),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _page_has_embedded_image(page: fitz.Page, min_area_ratio: float = 0.04) -> bool:
    """
    Returns True if the page contains at least one non-tiny embedded image
    (filters out small icons, bullets, and thin divider rules).
    """
    images = page.get_images(full=True)
    if not images:
        return False

    page_area = max(page.rect.width * page.rect.height, 1.0)
    for img in images:
        xref = img[0]
        rects = page.get_image_rects(xref)
        for r in rects:
            if (r.width * r.height) / page_area >= min_area_ratio:
                return True
    return False


def _render_page_jpeg(page: fitz.Page, max_width: int = 1024, quality: int = 75) -> bytes:
    scale = min(1.5, max_width / max(page.rect.width, 1.0))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return pix.tobytes(output="jpeg", jpg_quality=quality)


def _upsert_batch(index, vectors: List[Dict]) -> None:
    if not vectors:
        return
    index.upsert(vectors=vectors)
    print(f"  [PINECONE] Upserted batch of {len(vectors)} diagram vectors.")
    vectors.clear()


def run_local_diagram_indexer(
    pdf_path: Path,
    doc_id: str,
    start_page: int = 6,
    end_page: int = 0,
    delay_sec: float = 4.0,
    batch_size: int = 20,
    dry_run: bool = False,
) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key and not dry_run:
        raise RuntimeError("GEMINI_API_KEY is not set in .env or environment.")

    ckpt_path = CHECKPOINT_DIR / f"diagrams_{doc_id}.json"
    processed_pages = _load_checkpoint(ckpt_path)

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    final_page = end_page if (0 < end_page <= total_pages) else total_pages

    # Pass 1: Fast local filter to identify candidate diagram pages
    candidate_pages: List[int] = []
    for p_idx in range(start_page - 1, final_page):
        p_num = p_idx + 1
        if p_num in processed_pages:
            continue
        if _page_has_embedded_image(doc[p_idx]):
            candidate_pages.append(p_num)

    print(
        f"[START] {pdf_path.name} ({total_pages}p) | doc_id={doc_id}\n"
        f"  Already processed (checkpoint): {len(processed_pages)} pages\n"
        f"  Remaining candidate diagram pages ({start_page}-{final_page}): {len(candidate_pages)}"
    )

    if dry_run:
        print(f"[DRY RUN] First 25 candidates: {candidate_pages[:25]}")
        return

    client = genai.Client(api_key=api_key)
    index = get_pinecone_index()
    vectors_buf: List[Dict] = []
    indexed_count = 0
    skipped_decorative = 0

    for idx, p_num in enumerate(candidate_pages, start=1):
        page = doc[p_num - 1]
        img_bytes = _render_page_jpeg(page)

        desc = None
        exhausted_transient = False
        for attempt in range(3):
            try:
                desc = describe_diagram_image(
                    client=client,
                    image_bytes=img_bytes,
                    mime_type="image/jpeg",
                    page_number=p_num,
                    raise_transient=True,
                )
                break
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "503" in err_str or "RESOURCE_EXHAUSTED" in err_str or "UNAVAILABLE" in err_str) and attempt < 2:
                    wait = 15 * (attempt + 1)
                    print(f"  [RATE LIMIT] Page {p_num} hit 429/503. Backing off {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [ERROR] Page {p_num} failed after retries: {exc}")
                    exhausted_transient = True
                    break

        if exhausted_transient:
            # Flush pending vectors before moving on, and leave p_num out of checkpoint to retry next run
            _upsert_batch(index, vectors_buf)
            continue

        if desc is None:
            skipped_decorative += 1
            print(f"[{idx}/{len(candidate_pages)}] p.{p_num}: decorative/skipped")
        else:
            chunk_text = format_diagram_chunk_text(desc, p_num)
            emb = embed_texts([chunk_text])[0]
            vectors_buf.append(
                build_diagram_vector_record(doc_id, pdf_path.name, p_num, desc, emb)
            )
            indexed_count += 1
            print(
                f"[{idx}/{len(candidate_pages)}] p.{p_num}: "
                f"{desc.get('kind')} — {desc.get('title', 'Untitled')[:55]}"
            )

        processed_pages.add(p_num)
        _save_checkpoint(ckpt_path, processed_pages, doc_id, pdf_path.name)

        if len(vectors_buf) >= batch_size:
            _upsert_batch(index, vectors_buf)

        if idx < len(candidate_pages) and delay_sec > 0:
            time.sleep(delay_sec)

    # Flush remaining vectors
    _upsert_batch(index, vectors_buf)
    print(
        f"[DONE] Indexed {indexed_count} diagram chunks, skipped {skipped_decorative} decorative pages.\n"
        f"  Checkpoint saved at: {ckpt_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable local PDF diagram indexer for Pinecone")
    parser.add_argument("--pdf", required=True, help="Path to local PDF file")
    parser.add_argument("--doc-id", required=True, help="Exact doc_id already stored in Neon/Pinecone")
    parser.add_argument("--start-page", type=int, default=6, help="Skip front matter (default: 6)")
    parser.add_argument("--end-page", type=int, default=0, help="Optional last page (0 = all)")
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds between Gemini Vision calls")
    parser.add_argument("--batch-size", type=int, default=20, help="Pinecone upsert batch size")
    parser.add_argument("--dry-run", action="store_true", help="Only list candidate diagram pages")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}")
        sys.exit(1)

    run_local_diagram_indexer(
        pdf_path=pdf_path,
        doc_id=args.doc_id,
        start_page=args.start_page,
        end_page=args.end_page,
        delay_sec=args.delay,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
