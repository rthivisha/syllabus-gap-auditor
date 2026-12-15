"""Compatibility re-export for the Streamlit custom PDF.js component."""

from ui.fast_pdf_component import render_fast_pdf_picker

render_direct_pdf_uploader = render_fast_pdf_picker
render_fast_client_pdf_picker = render_fast_pdf_picker

__all__ = [
    "render_fast_pdf_picker",
    "render_direct_pdf_uploader",
    "render_fast_client_pdf_picker",
]
