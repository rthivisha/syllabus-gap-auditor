from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / "data" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def _wrap_markdown_tables(md_text: str) -> str:
    """Wraps consecutive Markdown table lines in [TABLE]...[/TABLE] so splitter.py keeps them atomic."""
    lines = md_text.splitlines()
    out: List[str] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        is_tbl = stripped.startswith("|") and stripped.endswith("|")
        if is_tbl and not in_table:
            out.append("[TABLE]")
            in_table = True
        elif not is_tbl and in_table:
            out.append("[/TABLE]")
            in_table = False
        out.append(line)
    if in_table:
        out.append("[/TABLE]")
    return "\n".join(out)


def _checkpoint_path(pdf_path: Path) -> Path:
    slug = hashlib.md5(str(pdf_path.resolve()).encode("utf-8")).hexdigest()[:8]
    safe_name = "".join(c if c.isalnum() else "_" for c in pdf_path.stem)[:40]
    return CHECKPOINT_DIR / f"docling_{safe_name}_{slug}.json"


def _load_checkpoint(path: Path) -> Tuple[Dict[int, Dict[str, Any]], Set[int]]:
    if not path.exists():
        return {}, set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pages_map = {int(p["page_number"]): p for p in data.get("pages", [])}
        checked = set(pages_map.keys()) | {int(p) for p in data.get("checked_pages", [])}
        return pages_map, checked
    except Exception:
        return {}, set()


def _save_checkpoint(
    path: Path,
    pages_map: Dict[int, Dict[str, Any]],
    checked_pages: Set[int],
) -> None:
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checked_pages": sorted(checked_pages),
        "pages": [pages_map[k] for k in sorted(pages_map.keys())],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _should_skip_image(pil_img: Any, img_bytes: bytes, seen_hashes: Set[str]) -> bool:
    """Filters tiny icons, wide thin banners/footers, and already-seen duplicate images."""
    w, h = pil_img.size
    if w < 180 or h < 180 or (w * h) < 45_000:
        return True
    if max(w / max(h, 1), h / max(w, 1)) > 4.5:
        return True
    h_md5 = hashlib.md5(img_bytes).hexdigest()
    if h_md5 in seen_hashes:
        return True
    seen_hashes.add(h_md5)
    return False


def _describe_with_retry(client: Any, img_bytes: bytes, page_no: int) -> Optional[Dict[str, Any]]:
    import re
    from app.ingestion.vision_enricher import describe_diagram_image, is_transient_vision_error

    for attempt in range(4):
        try:
            return describe_diagram_image(
                client=client,
                image_bytes=img_bytes,
                mime_type="image/jpeg",
                page_number=page_no,
                raise_transient=True,
            )
        except Exception as exc:
            if is_transient_vision_error(exc) and attempt < 3:
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                wait = min(62.0, float(m.group(1)) + 1.5) if m else float(5 * (attempt + 1))
                print(f"[DOCLING VISION RETRY] p.{page_no} ({str(exc)[:60]}...) — waiting {wait:.1f}s")
                time.sleep(wait)
            else:
                print(f"[DOCLING VISION WARN] p.{page_no}: {exc}")
                return None
    return None


def _describe_batch_with_retry(
    client: Any,
    batch_items: List[Dict[str, Any]],
) -> List[Optional[Dict[str, Any]]]:
    import re
    from app.ingestion.vision_enricher import (
        DailyQuotaExhaustedError,
        describe_diagrams_batch,
        is_daily_quota_error,
        is_transient_vision_error,
    )

    if not batch_items:
        return []
    pages_label = ",".join(str(it["page_number"]) for it in batch_items)
    for attempt in range(4):
        try:
            return describe_diagrams_batch(
                client=client,
                items=batch_items,
                raise_transient=True,
            )
        except DailyQuotaExhaustedError:
            raise
        except Exception as exc:
            if is_daily_quota_error(exc):
                raise DailyQuotaExhaustedError(str(exc)) from exc
            if is_transient_vision_error(exc) and attempt < 3:
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                wait = min(62.0, float(m.group(1)) + 1.5) if m else float(5 * (attempt + 1))
                print(f"[DOCLING VISION BATCH RETRY] pages=[{pages_label}] ({str(exc)[:60]}...) — waiting {wait:.1f}s")
                time.sleep(wait)
            else:
                print(f"[DOCLING VISION BATCH FALLBACK] pages=[{pages_label}] -> single-item mode ({exc})")
                return [
                    _describe_with_retry(client, it["image_bytes"], it["page_number"])
                    for it in batch_items
                ]
    return [None] * len(batch_items)


def parse_pdf_with_docling(
    pdf_path: Union[str, Path],
    page_range: Optional[Tuple[int, int]] = None,
    enrich_diagrams: bool = True,
    vision_delay_sec: float = 1.0,
    batch_pages: int = 10,
    vision_batch_size: int = 4,
    do_ocr: bool = False,
) -> List[Dict[str, Any]]:
    """
    Production Path-A parser (checkpointed & retry-safe):
    1. Fast Docling (do_ocr=False, do_table_structure=True, generate_picture_images=True)
       extracts layout, reading order, Markdown tables, and crops embedded figures.
    2. Gemini Vision (batched 3-4 diagrams per request with MD5/banner filtering)
       transcribes each cropped diagram into [OCR_DIAGRAM_TEXT] so splitter.py stores it atomically.
    3. Saves progress every `batch_pages` pages to data/checkpoints/.
    """
    import fitz
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from app.ingestion.vision_enricher import resolve_gemini_vision_key

    path = Path(pdf_path)
    with fitz.open(path) as meta_doc:
        total_pages = len(meta_doc)

    start_p = page_range[0] if page_range else 1
    end_p = min(page_range[1], total_pages) if page_range else total_pages

    ckpt_file = _checkpoint_path(path)
    pages_map, checked_pages = _load_checkpoint(ckpt_file)

    pipeline_options = PdfPipelineOptions(
        do_ocr=do_ocr,
        do_table_structure=True,
        do_formula_enrichment=False,
        do_picture_description=False,
        generate_picture_images=enrich_diagrams,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

    api_key = resolve_gemini_vision_key()
    client = None
    if enrich_diagrams and api_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45000))

    seen_hashes: Set[str] = set()
    step = max(1, int(batch_pages))
    vbatch = max(1, min(4, int(vision_batch_size)))
    for win_start in range(start_p, end_p + 1, step):
        win_end = min(win_start + step - 1, end_p)
        needed = [p for p in range(win_start, win_end + 1) if p not in checked_pages]
        if not needed:
            print(f"[DOCLING] Pages {win_start}-{win_end} already checkpointed; skipping.")
            continue

        print(f"[DOCLING] Parsing pages {win_start}-{win_end} / {end_p}...")
        result = converter.convert(str(path), page_range=(win_start, win_end))
        doc = result.document
        print(f"[DOCLING] Layout done for {win_start}-{win_end} ({len(getattr(doc, 'pictures', []) or [])} pictures found).")

        diagrams_by_page: Dict[int, List[str]] = {}
        if client is not None and getattr(doc, "pictures", None):
            pending_diagrams: List[Dict[str, Any]] = []
            for pic in doc.pictures:
                page_no = int(pic.prov[0].page_no) if getattr(pic, "prov", None) else None
                pil_img = pic.get_image(doc) if hasattr(pic, "get_image") else None
                if not page_no or pil_img is None or page_no in checked_pages:
                    continue

                buf = io.BytesIO()
                pil_img.convert("RGB").save(buf, format="JPEG", quality=80)
                img_bytes = buf.getvalue()
                if _should_skip_image(pil_img, img_bytes, seen_hashes):
                    continue
                pending_diagrams.append({"page_number": page_no, "image_bytes": img_bytes})

            print(
                f"[DOCLING] Filtered to {len(pending_diagrams)} unique diagrams for {win_start}-{win_end} "
                f"(batch size {vbatch})."
            )
            for idx in range(0, len(pending_diagrams), vbatch):
                chunk = pending_diagrams[idx : idx + vbatch]
                try:
                    descs = _describe_batch_with_retry(client, chunk)
                except Exception as exc:
                    if exc.__class__.__name__ == "DailyQuotaExhaustedError":
                        print("[DOCLING VISION] Daily Gemini quota exhausted across all models; finishing remaining pages text+tables only.")
                        client = None
                        break
                    raise
                for item, desc in zip(chunk, descs):
                    if not desc:
                        continue
                    pno = item["page_number"]
                    print(f"[DOCLING VISION] p.{pno} -> {desc.get('kind', 'figure')}: {desc.get('title', '')[:50]}")
                    block = (
                        f"[OCR_DIAGRAM_TEXT]\n"
                        f"Diagram ({desc.get('kind', 'figure')}): {desc.get('title', '')}\n"
                        f"{desc.get('description', '')}\n"
                        f"Labels & Flows: {desc.get('transcription', '')}"
                    ).strip()
                    diagrams_by_page.setdefault(pno, []).append(block)

                if vision_delay_sec > 0 and (idx + vbatch) < len(pending_diagrams):
                    time.sleep(vision_delay_sec)

        for page_no in range(win_start, win_end + 1):
            checked_pages.add(page_no)
            if page_no in pages_map:
                continue
            page_md = (doc.export_to_markdown(page_no=page_no) or "").strip()
            wrapped = _wrap_markdown_tables(page_md) if page_md else ""
            wrapped = wrapped.replace("<!-- image -->", "").strip()
            diag_blocks = diagrams_by_page.get(page_no, [])
            if diag_blocks:
                wrapped = (wrapped + "\n\n" + "\n\n".join(diag_blocks)).strip()

            if wrapped:
                pages_map[page_no] = {
                    "page_number": page_no,
                    "text": wrapped,
                    "has_tables": "[TABLE]" in wrapped,
                    "ocr_applied": bool(diag_blocks) or do_ocr,
                }

        _save_checkpoint(ckpt_file, pages_map, checked_pages)
        print(f"[DOCLING] Checkpoint saved ({len(pages_map)} total pages in {ckpt_file.name}).")

    return [pages_map[k] for k in sorted(pages_map.keys()) if start_p <= k <= end_p]
