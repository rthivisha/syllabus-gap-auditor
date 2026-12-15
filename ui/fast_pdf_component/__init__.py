from pathlib import Path
from typing import Any, Dict, Optional
import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).parent
_fast_pdf_picker = components.declare_component("fast_pdf_picker", path=str(_COMPONENT_DIR))


def render_fast_pdf_picker(key: str = "fast_pdf_picker") -> Optional[Dict[str, Any]]:
    """Returns {'doc_name': str, 'page_count': int, 'pages': [{'page_number': int, 'text': str}]}."""
    return _fast_pdf_picker(key=key, default=None)
