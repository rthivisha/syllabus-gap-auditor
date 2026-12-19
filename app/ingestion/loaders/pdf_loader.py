import io
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF


def _detect_recurring_boilerplate(raw_pages: List[str], threshold_ratio: float = 0.25) -> set[str]:
    """Identifies running headers/footers and recurring watermarks repeated across >= 25% of pages."""
    if len(raw_pages) < 4:
        return set()
    line_counts: Counter[str] = Counter()
    for text in raw_pages:
        lines = {ln.strip() for ln in text.splitlines() if ln.strip()}
        for ln in lines:
            if len(ln) <= 80 and not ln.isdigit():
                line_counts[ln.lower()] += 1
    min_hits = max(3, int(len(raw_pages) * threshold_ratio))
    return {ln for ln, cnt in line_counts.items() if cnt >= min_hits}


_FRONT_MATTER_HEADERS = {
    "bonafide certificate",
    "declaration",
    "acknowledgement",
    "acknowledgements",
    "table of contents",
    "contents",
    "list of figures",
    "list of tables",
    "list of abbreviations",
    "vision of the institute",
    "mission of the institute",
    "vision of the department",
    "mission of the department",
}
_DOT_LEADER_RE = re.compile(r"\.{5,}\s*\d*\s*$")


def _is_toc_or_front_matter(page_text: str) -> bool:
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return True
    dot_lines = sum(1 for ln in lines if _DOT_LEADER_RE.search(ln))
    if dot_lines >= 3 or (dot_lines / max(len(lines), 1)) > 0.25:
        return True
    head_blob = " ".join(lines[:10]).lower()
    return any(h in head_blob for h in _FRONT_MATTER_HEADERS)


def _extract_markdown_tables(page: fitz.Page) -> Tuple[str, List[fitz.Rect]]:
    """Fast-guarded deterministic table extraction: skips pages without vector grid lines."""
    # Skip expensive find_tables() geometric scan on pages with < 6 vector line drawings
    if len(page.get_drawings()) < 6:
        return "", []

    md_blocks: List[str] = []
    bboxes: List[fitz.Rect] = []
    try:
        finder = page.find_tables()
        for tbl in finder.tables:
            if tbl.row_count < 2 or tbl.col_count < 2:
                continue
            md = tbl.to_markdown().strip()
            if md and len(md) >= 25:
                md_blocks.append(f"\n[TABLE]\n{md}\n[/TABLE]\n")
                bboxes.append(fitz.Rect(tbl.bbox))
    except Exception:
        pass
    return "\n".join(md_blocks), bboxes


def _ocr_single_page_png(png_bytes: bytes) -> str:
    """Runs CPU-bound Tesseract OCR on a pre-rendered 150-DPI grayscale page PNG."""
    try:
        import pytesseract
        from PIL import Image

        windows_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.name == "nt" and Path(windows_tesseract).exists():
            pytesseract.pytesseract.tesseract_cmd = windows_tesseract

        img = Image.open(io.BytesIO(png_bytes))
        txt = pytesseract.image_to_string(img, lang="eng", config="--psm 6")
        return re.sub(r"\n{3,}", "\n\n", txt).strip()
    except Exception:
        return ""


def _build_toc_page_map(doc: fitz.Document) -> Dict[int, str]:
    """Maps 1-based page numbers to the deepest active TOC heading from doc.get_toc()."""
    toc = doc.get_toc() or []
    if not toc:
        return {}

    # Sort entries by (page_num, level) so deeper subsections on the same page take precedence
    entries: List[Tuple[int, int, str]] = []
    for item in toc:
        if len(item) >= 3:
            lvl, title, pno = int(item[0]), str(item[1]).strip(), int(item[2])
            if title and pno >= 1:
                entries.append((pno, lvl, title))

    if not entries:
        return {}

    entries.sort(key=lambda x: (x[0], x[1]))
    page_map: Dict[int, str] = {}
    active_title = entries[0][2]
    idx = 0

    for p in range(1, len(doc) + 1):
        while idx < len(entries) and entries[idx][0] <= p:
            active_title = entries[idx][2]
            idx += 1
        page_map[p] = active_title

    return page_map


def _extract_pymupdf_raw(
    pdf_path: Union[str, Path],
    max_ocr_pages: int = 25,
    max_vision_pages: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[int, str], int, int, int]:
    """Extracts page records, TOC map, page count, OCR count, and vision count via PyMuPDF."""
    from app.ingestion.vision_enricher import enrich_diagram_pages, resolve_gemini_vision_key

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    has_vision_key = bool(resolve_gemini_vision_key())

    raw_texts = [doc[i].get_text("text") or "" for i in range(page_count)]
    boilerplate_lines = _detect_recurring_boilerplate(raw_texts)

    page_records: List[Dict[str, Any]] = []
    ocr_candidates: List[Tuple[Dict[str, Any], bytes]] = []
    vision_candidates: List[Tuple[Dict[str, Any], bytes]] = []

    for idx in range(page_count):
        page = doc[idx]
        tables_md, table_rects = _extract_markdown_tables(page)

        # Extract text blocks outside table bounding boxes to avoid duplicate rows
        if table_rects:
            blocks = page.get_text("blocks")
            non_table_lines: List[str] = []
            for b in blocks:
                b_rect = fitz.Rect(b[:4])
                if any(b_rect.intersects(t_rect) for t_rect in table_rects):
                    continue
                non_table_lines.extend(str(b[4]).splitlines())
            lines = non_table_lines
        else:
            lines = raw_texts[idx].splitlines()

        cleaned_lines = [
            ln.strip()
            for ln in lines
            if ln.strip()
            and not ln.strip().isdigit()
            and ln.strip().lower() not in boilerplate_lines
        ]
        body_text = "\n".join(cleaned_lines).strip()
        if _is_toc_or_front_matter(body_text):
            continue

        combined = f"{body_text}\n{tables_md}".strip() if tables_md else body_text

        rec = {
            "page_number": idx + 1,
            "text": combined,
            "has_tables": bool(tables_md),
            "ocr_applied": False,
        }
        page_records.append(rec)

        num_images = len(page.get_images(full=False))
        # Queue for selective parallel OCR only if page has images and minimal native text
        if (
            len(combined) < 180
            and num_images > 0
            and len(ocr_candidates) < max_ocr_pages
        ):
            pix = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY, alpha=False)
            ocr_candidates.append((rec, pix.tobytes("png")))

        # Queue selective Gemini vision description for figure/chart/diagram pages (if key configured)
        if (
            has_vision_key
            and len(vision_candidates) < max_vision_pages
            and (num_images > 0 or len(page.get_drawings()) >= 25)
        ):
            v_pix = page.get_pixmap(dpi=120, alpha=False)
            vision_candidates.append((rec, v_pix.tobytes("jpeg", jpg_quality=80)))

    toc_page_map = _build_toc_page_map(doc)
    doc.close()

    # Run selective OCR in parallel threads (releases GIL in Tesseract C++)
    if ocr_candidates:
        with ThreadPoolExecutor(max_workers=min(4, len(ocr_candidates))) as pool:
            futures = {
                pool.submit(_ocr_single_page_png, png): rec
                for rec, png in ocr_candidates
            }
            for fut, rec in futures.items():
                ocr_txt = fut.result()
                if ocr_txt:
                    existing = rec["text"]
                    rec["text"] = (
                        f"{existing}\n[OCR_DIAGRAM_TEXT]\n{ocr_txt}".strip()
                        if existing
                        else ocr_txt
                    )
                    rec["ocr_applied"] = True

    vision_enriched_pages = enrich_diagram_pages(vision_candidates)
    return page_records, toc_page_map, page_count, len(ocr_candidates), vision_enriched_pages


def extract_pdf_pages_pymupdf(
    pdf_path: Union[str, Path],
    max_ocr_pages: int = 25,
    max_vision_pages: int = 12,
) -> List[Dict[str, Any]]:
    """Extracts page-level dicts via PyMuPDF + selective OCR/vision."""
    page_records, _, _, _, _ = _extract_pymupdf_raw(
        pdf_path,
        max_ocr_pages=max_ocr_pages,
        max_vision_pages=max_vision_pages,
    )
    return page_records


def extract_pdf_pages_auto(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Automatically uses Docling when available & enabled (USE_DOCLING != 'false').
    Falls back cleanly to PyMuPDF extraction if Docling is not installed or fails.
    """
    use_docling = os.getenv("USE_DOCLING", "true").strip().lower() not in ("0", "false", "no")
    if use_docling:
        try:
            from app.ingestion.loaders.docling_loader import parse_pdf_with_docling

            pages = parse_pdf_with_docling(pdf_path)
            if pages:
                print(f"[INGEST] Parsed {Path(pdf_path).name} via Docling ({len(pages)} pages).")
                return pages
        except ImportError:
            print("[INGEST] Docling not installed; falling back to PyMuPDF.")
        except Exception as exc:
            print(f"[INGEST WARN] Docling failed ({exc}); falling back to PyMuPDF.")

    return extract_pdf_pages_pymupdf(pdf_path)


def load_pdf_sections(
    pdf_path: Union[str, Path],
    max_ocr_pages: int = 25,
    max_vision_pages: int = 12,
) -> Dict[str, Any]:
    """
    Automatically parses via Docling when enabled & installed (USE_DOCLING != 'false'),
    or falls back to the 4-tier PyMuPDF + table + Tesseract OCR + Vision extractor.
    """
    use_docling = os.getenv("USE_DOCLING", "true").strip().lower() not in ("0", "false", "no")
    if use_docling:
        try:
            from app.ingestion.loaders.docling_loader import parse_pdf_with_docling

            docling_pages = parse_pdf_with_docling(pdf_path)
            if docling_pages:
                doc = fitz.open(str(pdf_path))
                page_count = len(doc)
                toc_page_map = _build_toc_page_map(doc)
                doc.close()
                filtered_pages = [
                    p for p in docling_pages if not _is_toc_or_front_matter(str(p.get("text") or ""))
                ]
                sections = build_sections_from_page_records(
                    filtered_pages or docling_pages,
                    toc_page_map=toc_page_map,
                )
                print(f"[INGEST] Parsed {Path(pdf_path).name} via Docling ({len(docling_pages)} pages).")
                return {
                    "page_count": page_count,
                    "ocr_pages_processed": len(filtered_pages),
                    "vision_pages_enriched": 0,
                    "sections": sections,
                }
        except ImportError:
            print("[INGEST] Docling not installed; falling back to PyMuPDF.")
        except Exception as exc:
            print(f"[INGEST WARN] Docling failed ({exc}); falling back to PyMuPDF.")

    page_records, toc_page_map, page_count, ocr_count, vision_enriched_pages = _extract_pymupdf_raw(
        pdf_path,
        max_ocr_pages=max_ocr_pages,
        max_vision_pages=max_vision_pages,
    )

    # Group pages into structured sections for build_hierarchical_chunks()
    sections = build_sections_from_page_records(page_records, toc_page_map=toc_page_map)

    return {
        "page_count": page_count,
        "ocr_pages_processed": ocr_count,
        "vision_pages_enriched": vision_enriched_pages,
        "sections": sections,
    }


def build_sections_from_page_records(
    page_records: List[Dict[str, Any]],
    toc_page_map: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    """Groups cleaned page records into heading-scoped sections."""
    toc_map = toc_page_map or {}
    sections: List[Dict[str, Any]] = []
    current_title = "Overview"
    current_pages: List[Dict[str, Any]] = []

    for rec in page_records:
        txt = rec["text"]
        if len(txt) < 60:
            continue

        pno = int(rec["page_number"])
        resolved_title = toc_map.get(pno)

        if not resolved_title:
            first_lines = [
                ln.strip()
                for ln in txt.splitlines()[:5]
                if not ln.startswith("[TABLE]") and not ln.startswith("[OCR_")
            ]
            for candidate in first_lines:
                if (
                    5 <= len(candidate) <= 85
                    and not candidate.endswith(".")
                    and "table of contents" not in candidate.lower()
                ):
                    resolved_title = candidate
                    break

        next_title = resolved_title or current_title
        if current_pages and next_title != current_title:
            sections.append(
                {
                    "section_title": current_title,
                    "chapter": current_title,
                    "start_page": current_pages[0]["page_number"],
                    "end_page": current_pages[-1]["page_number"],
                    "pages": current_pages,
                    "text": "\n\n".join(p["text"] for p in current_pages),
                }
            )
            current_pages = []

        current_title = next_title
        current_pages.append(rec)

    if current_pages:
        sections.append(
            {
                "section_title": current_title,
                "chapter": current_title,
                "start_page": current_pages[0]["page_number"],
                "end_page": current_pages[-1]["page_number"],
                "pages": current_pages,
                "text": "\n\n".join(p["text"] for p in current_pages),
            }
        )

    return sections


def build_sections_from_raw_pages(
    pages: List[Dict[str, Any]],
    page_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Applies Stage 02 boilerplate/TOC filtering and section grouping to client-extracted pages."""
    raw_texts = [str(p.get("text") or "") for p in pages]
    boilerplate_lines = _detect_recurring_boilerplate(raw_texts)
    page_records: List[Dict[str, Any]] = []

    for idx, page in enumerate(pages):
        pno = int(page.get("page_number") or (idx + 1))
        cleaned_lines = [
            ln.strip()
            for ln in str(page.get("text") or "").splitlines()
            if ln.strip()
            and not ln.strip().isdigit()
            and ln.strip().lower() not in boilerplate_lines
        ]
        body_text = "\n".join(cleaned_lines).strip()
        if _is_toc_or_front_matter(body_text):
            continue
        page_records.append(
            {
                "page_number": pno,
                "text": body_text,
                "has_tables": False,
                "ocr_applied": False,
            }
        )

    sections = build_sections_from_page_records(page_records)
    resolved_count = page_count or max((int(p.get("page_number") or 0) for p in pages), default=len(pages))
    return {
        "page_count": int(resolved_count),
        "ocr_pages_processed": 0,
        "sections": sections,
    }
