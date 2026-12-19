from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union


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


def parse_pdf_with_docling(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Parses a PDF using Docling (layout analysis, reading order, tables, formulas, OCR).
    Returns page-level dicts compatible with build_sections_from_page_records() and build_hierarchical_chunks().
    """
    from docling.document_converter import DocumentConverter

    path = Path(pdf_path)
    converter = DocumentConverter()
    result = converter.convert(str(path))
    doc = result.document

    pages: List[Dict[str, Any]] = []
    if hasattr(doc, "pages") and doc.pages:
        for page_no in sorted(doc.pages.keys()):
            page_md = (doc.export_to_markdown(page_no=page_no) or "").strip()
            if not page_md:
                continue
            wrapped = _wrap_markdown_tables(page_md)
            pages.append(
                {
                    "page_number": int(page_no),
                    "text": wrapped,
                    "has_tables": "[TABLE]" in wrapped,
                    "ocr_applied": True,
                }
            )

    if not pages:
        full_md = _wrap_markdown_tables((doc.export_to_markdown() or "").strip())
        if full_md:
            pages.append(
                {
                    "page_number": 1,
                    "text": full_md,
                    "has_tables": "[TABLE]" in full_md,
                    "ocr_applied": True,
                }
            )

    return pages
