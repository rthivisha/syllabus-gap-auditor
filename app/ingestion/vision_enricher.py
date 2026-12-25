import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

VISION_PROMPT = """Analyze this PDF page image or cropped figure for technical RAG retrieval.
Return STRICT JSON only (no markdown fences):
{
  "kind": "architecture_diagram | flowchart | chart | table_image | decorative",
  "title": "short figure/diagram title if visible",
  "description": "clear summary of what the visual explains and component relationships",
  "transcription": "all node labels, arrows/data flows, equations, axes, legends, and readable values"
}
If the image is purely decorative, a logo, or a blank border, set kind to "decorative"."""


def resolve_gemini_vision_key(user_gemini_key: Optional[str] = None) -> str:
    """Resolves a Gemini API key from explicit override, BYOK contextvar, env, or settings."""
    try:
        from app.config import get_settings
        from app.gateway.client import _USER_GEMINI_KEY

        settings = get_settings()
        return (
            user_gemini_key
            or _USER_GEMINI_KEY.get()
            or os.getenv("GEMINI_API_KEY")
            or settings.GEMINI_API_KEY
            or ""
        ).strip()
    except Exception:
        return (user_gemini_key or os.getenv("GEMINI_API_KEY") or "").strip()


_TRANSIENT_TOKENS = (
    "11001",
    "getaddrinfo",
    "disconnected",
    "429",
    "503",
    "resource_exhausted",
    "unavailable",
    "timeout",
)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when all configured Gemini models have exhausted their daily (RPD) quota."""


_EXHAUSTED_DAILY_MODELS: set[str] = set()


def is_daily_quota_error(exc: Exception) -> bool:
    """Returns True when Gemini 429 is a daily (RPD) limit rather than per-minute (RPM)."""
    err_low = str(exc).lower()
    return "perday" in err_low or "requestsperday" in err_low


def is_transient_vision_error(exc: Exception) -> bool:
    if is_daily_quota_error(exc):
        return False
    err_low = str(exc).lower()
    return any(tok in err_low for tok in _TRANSIENT_TOKENS)


def describe_diagram_image(
    client: Any,
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    page_number: int = 1,
    models: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"),
    raise_transient: bool = False,
) -> Optional[Dict[str, Any]]:
    from google.genai import types

    active_models = [m for m in models if m not in _EXHAUSTED_DAILY_MODELS]
    if not active_models:
        if raise_transient:
            raise DailyQuotaExhaustedError("All Gemini vision models exhausted daily quota.")
        return None

    last_transient_err: Optional[Exception] = None
    for model_name in active_models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    VISION_PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            data = json.loads((resp.text or "").strip())
            if isinstance(data, list):
                data = next((x for x in data if isinstance(x, dict)), None) or {}
            if not isinstance(data, dict) or data.get("kind") == "decorative":
                return None
            data["page_number"] = page_number
            return data
        except Exception as exc:
            err_str = str(exc)
            print(f"[VISION ENRICHER WARN] {model_name} p.{page_number} failed: {err_str}")
            if is_daily_quota_error(exc):
                _EXHAUSTED_DAILY_MODELS.add(model_name)
            elif is_transient_vision_error(exc):
                last_transient_err = exc
            continue
    if raise_transient:
        if all(m in _EXHAUSTED_DAILY_MODELS for m in models):
            raise DailyQuotaExhaustedError("All Gemini vision models exhausted daily quota.")
        if last_transient_err is not None:
            raise last_transient_err
    return None


def describe_diagrams_batch(
    client: Any,
    items: List[Dict[str, Any]],
    models: tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"),
    raise_transient: bool = False,
) -> List[Optional[Dict[str, Any]]]:
    """
    Batches 1-4 cropped diagrams into a single generate_content request to reduce RPM usage.
    Each item in `items` has {"page_number": int, "image_bytes": bytes}.
    Returns a list aligned 1-to-1 with `items` (decorative entries become None).
    """
    if not items:
        return []
    active_models = [m for m in models if m not in _EXHAUSTED_DAILY_MODELS]
    if not active_models:
        if raise_transient:
            raise DailyQuotaExhaustedError("All Gemini vision models exhausted daily quota.")
        return [None] * len(items)

    from google.genai import types

    prompt = (
        f"You will receive {len(items)} technical diagrams from a textbook.\n"
        f"Return ONLY a JSON array with exactly {len(items)} objects in the same order, each with keys:\n"
        '{"kind": "architecture_diagram | flowchart | chart | table_image | decorative", '
        '"title": "short figure/diagram title if visible", '
        '"description": "1-2 sentence technical summary of what the visual explains", '
        '"transcription": "all node labels, arrows/data flows, equations, axes, legends, and values"}\n'
        'If an image is purely decorative, a logo, or a blank border, set kind to "decorative".'
    )
    parts = [types.Part.from_text(text=prompt)]
    for item in items:
        parts.append(types.Part.from_bytes(data=item["image_bytes"], mime_type="image/jpeg"))

    pages_label = ",".join(str(it["page_number"]) for it in items)
    last_transient_err: Optional[Exception] = None
    for model_name in active_models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=parts,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads((resp.text or "").strip())
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")

            out: List[Optional[Dict[str, Any]]] = []
            for idx, item in enumerate(items):
                entry = parsed[idx] if idx < len(parsed) else None
                if not isinstance(entry, dict) or entry.get("kind") == "decorative":
                    out.append(None)
                else:
                    entry["page_number"] = item["page_number"]
                    out.append(entry)
            return out
        except Exception as exc:
            err_str = str(exc)
            print(f"[VISION BATCH WARN] {model_name} pages=[{pages_label}] failed: {err_str}")
            if is_daily_quota_error(exc):
                _EXHAUSTED_DAILY_MODELS.add(model_name)
            elif is_transient_vision_error(exc):
                last_transient_err = exc
            continue
    if raise_transient:
        if all(m in _EXHAUSTED_DAILY_MODELS for m in models):
            raise DailyQuotaExhaustedError("All Gemini vision models exhausted daily quota.")
        if last_transient_err is not None:
            raise last_transient_err
    return [None] * len(items)


def format_diagram_note(data: Dict[str, Any]) -> str:
    """Formats structured vision output into a compact, searchable RAG text block."""
    kind = str(data.get("kind") or "diagram").strip()
    title = str(data.get("title") or "").strip()
    desc = str(data.get("description") or "").strip()
    trans = str(data.get("transcription") or "").strip()
    header = f"[DIAGRAM | {kind}]" + (f" {title}" if title else "")
    parts = [header]
    if desc:
        parts.append(desc)
    if trans:
        parts.append(f"Labels/Values: {trans}")
    return " — ".join(parts)


def enrich_diagram_pages(
    candidates: List[Tuple[Dict[str, Any], bytes]],
    user_gemini_key: Optional[str] = None,
    max_workers: int = 4,
) -> int:
    """Runs parallel Gemini vision enrichment over selective diagram pages; returns enriched count."""
    if not candidates:
        return 0
    api_key = resolve_gemini_vision_key(user_gemini_key)
    if not api_key:
        return 0

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
    except Exception as exc:
        print(f"[VISION ENRICHER WARN] Could not initialize genai client: {exc}")
        return 0

    enriched = 0
    with ThreadPoolExecutor(max_workers=min(max_workers, len(candidates))) as pool:
        futures = {
            pool.submit(
                describe_diagram_image,
                client,
                img_bytes,
                "image/jpeg",
                int(rec.get("page_number", 1)),
            ): rec
            for rec, img_bytes in candidates
        }
        for fut, rec in futures.items():
            result = fut.result()
            if not result:
                continue
            note = format_diagram_note(result)
            existing = rec.get("text", "").strip()
            tag = "[OCR_DIAGRAM_TEXT]"
            rec["text"] = f"{existing}\n{tag}\n{note}".strip() if existing else f"{tag}\n{note}"
            rec["ocr_applied"] = True
            enriched += 1
    return enriched


def format_diagram_chunk_text(desc: Dict[str, Any], page_num: int) -> str:
    """Formats a vision diagram JSON record into a compact Pinecone chunk string."""
    return (
        f"[Diagram | {desc.get('kind', 'figure')} | Page {page_num}] "
        f"{desc.get('title', '')}: {desc.get('description', '')}\n"
        f"Labels & Flows: {desc.get('transcription', '')}"
    ).strip()


def build_diagram_vector_record(
    doc_id: str,
    doc_name: str,
    page_num: int,
    desc: Dict[str, Any],
    embedding: List[float],
) -> Dict[str, Any]:
    """Builds a normalized Pinecone record for a diagram_vision vector."""
    chunk_text = format_diagram_chunk_text(desc, page_num)
    return {
        "id": f"{doc_id}_diag_p{page_num}",
        "values": embedding,
        "metadata": {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "filename": doc_name,
            "page_number": page_num,
            "section_title": str(desc.get("title") or f"Diagram (Page {page_num})")[:120],
            "text": chunk_text[:2800],
            "parent_text": chunk_text[:2800],
            "modality": "diagram_vision",
            "figure_kind": str(desc.get("kind") or "diagram"),
            "ocr_applied": True,
        },
    }


def index_diagram_pages(
    doc_id: str,
    doc_name: str,
    diagram_pages: List[Dict[str, Any]],
    user_gemini_key: Optional[str] = None,
) -> int:
    """Decodes browser-captured JPEGs, runs vision captioning, and upserts diagram_vision vectors."""
    api_key = resolve_gemini_vision_key(user_gemini_key)
    if not api_key or not diagram_pages:
        return 0

    from google import genai
    from app.services.vector.pinecone_store import embed_texts, get_pinecone_index

    client = genai.Client(api_key=api_key)
    index = get_pinecone_index()
    decoded_items: List[Tuple[int, Dict[str, Any], str]] = []

    for item in diagram_pages:
        page_num = int(item.get("page_number", 1))
        b64 = item.get("b64_jpeg") or ""
        if not b64:
            continue
        desc = describe_diagram_image(client, base64.b64decode(b64), page_number=page_num)
        if not desc:
            continue
        decoded_items.append((page_num, desc, format_diagram_chunk_text(desc, page_num)))

    if not decoded_items:
        return 0

    embeddings = embed_texts([t for _, _, t in decoded_items], is_query=False, batch_size=32)
    vectors_to_upsert = [
        build_diagram_vector_record(doc_id, doc_name, page_num, desc, emb)
        for (page_num, desc, _), emb in zip(decoded_items, embeddings)
    ]

    if vectors_to_upsert:
        index.upsert(vectors=vectors_to_upsert)
    print(f"[VISION ENRICHER] Indexed {len(vectors_to_upsert)} diagram chunks for {doc_id}")
    return len(vectors_to_upsert)
