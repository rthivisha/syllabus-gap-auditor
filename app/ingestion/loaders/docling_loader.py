from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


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


def parse_pdf_with_docling(
    pdf_path: Union[str, Path],
    page_range: Optional[Tuple[int, int]] = None,
    enrich_diagrams: bool = True,
    vision_delay_sec: float = 0.5,
    do_ocr: bool = False,
) -> List[Dict[str, Any]]:
    """
    Hybrid production parser:
    1. Fast Docling (do_ocr=False, do_table_structure=True, generate_picture_images=True)
       extracts layout, reading order, Markdown tables, and crops embedded figures.
    2. Optional Gemini Vision (via app.ingestion.vision_enricher) transcribes each cropped
       diagram into [OCR_DIAGRAM_TEXT] so splitter.py stores it atomically in Pinecone.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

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

    convert_kwargs: Dict[str, Any] = {}
    if page_range is not None:
        convert_kwargs["page_range"] = page_range

    result = converter.convert(str(Path(pdf_path)), **convert_kwargs)
    doc = result.document

    # Optional: Describe cropped diagram images via Gemini Vision (fast cloud GPU)
    diagrams_by_page: Dict[int, List[str]] = {}
    from app.ingestion.vision_enricher import (
        describe_diagram_image,
        is_transient_vision_error,
        resolve_gemini_vision_key,
    )

    api_key = resolve_gemini_vision_key()
    if enrich_diagrams and api_key and getattr(doc, "pictures", None):
        from google import genai

        client = genai.Client(api_key=api_key)
        for pic in doc.pictures:
            page_no = int(pic.prov[0].page_no) if getattr(pic, "prov", None) else None
            pil_img = pic.get_image(doc) if hasattr(pic, "get_image") else None
            if not page_no or pil_img is None:
                continue

            buf = io.BytesIO()
            pil_img.convert("RGB").save(buf, format="JPEG", quality=80)
            img_bytes = buf.getvalue()

            desc = None
            for attempt in range(4):
                try:
                    desc = describe_diagram_image(
                        client=client,
                        image_bytes=img_bytes,
                        mime_type="image/jpeg",
                        page_number=page_no,
                        raise_transient=True,
                    )
                    break
                except Exception as exc:
                    err = str(exc)
                    if is_transient_vision_error(exc) and attempt < 3:
                        wait = 5 * (attempt + 1)
                        print(f"[DOCLING VISION RETRY] p.{page_no} ({err[:60]}...) — waiting {wait}s")
                        time.sleep(wait)
                    else:
                        print(f"[DOCLING VISION WARN] p.{page_no}: {exc}")
                        break

            if desc:
                block = (
                    f"[OCR_DIAGRAM_TEXT]\n"
                    f"Diagram ({desc.get('kind', 'figure')}): {desc.get('title', '')}\n"
                    f"{desc.get('description', '')}\n"
                    f"Labels & Flows: {desc.get('transcription', '')}"
                ).strip()
                diagrams_by_page.setdefault(page_no, []).append(block)

            if vision_delay_sec > 0:
                time.sleep(vision_delay_sec)

    pages: List[Dict[str, Any]] = []
    page_nos = sorted(doc.pages.keys()) if getattr(doc, "pages", None) else []
    for page_no in page_nos:
        page_md = (doc.export_to_markdown(page_no=page_no) or "").strip()
        wrapped = _wrap_markdown_tables(page_md) if page_md else ""
        wrapped = wrapped.replace("<!-- image -->", "").strip()
        diag_blocks = diagrams_by_page.get(int(page_no), [])
        if diag_blocks:
            wrapped = (wrapped + "\n\n" + "\n\n".join(diag_blocks)).strip()

        if wrapped:
            pages.append(
                {
                    "page_number": int(page_no),
                    "text": wrapped,
                    "has_tables": "[TABLE]" in wrapped,
                    "ocr_applied": bool(diag_blocks) or do_ocr,
                }
            )

    if not pages:
        full_md = _wrap_markdown_tables((doc.export_to_markdown() or "").strip())
        full_md = full_md.replace("<!-- image -->", "").strip()
        all_diags = [b for blocks in diagrams_by_page.values() for b in blocks]
        if all_diags:
            full_md = (full_md + "\n\n" + "\n\n".join(all_diags)).strip()
        if full_md:
            pages.append(
                {
                    "page_number": 1,
                    "text": full_md,
                    "has_tables": "[TABLE]" in full_md,
                    "ocr_applied": bool(all_diags) or do_ocr,
                }
            )

    return pages
