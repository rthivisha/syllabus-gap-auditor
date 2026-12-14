import json
import os
import re
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.guardrails.rails import check_media_guard, sanitize_transcript_text
from app.ingestion.chunking.splitter import format_mmss, merge_multimodal_windows

GEMINI_VIDEO_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def extract_video_id(source: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([A-Za-z0-9_-]{11})", source)
    return match.group(1) if match else Path(source).stem


def _parse_timestamp_to_sec(ts: str) -> float:
    """Converts MM:SS or HH:MM:SS into float seconds."""
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return 0.0


def _fetch_youtube_captions_fast(
    video_id: str,
) -> Optional[List[Dict[str, Any]]]:
    """Tier 1 (~1.5s, free): Fetch English captions via youtube-transcript-api."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        proxy_user = os.getenv("WEBSHARE_PROXY_USER")
        proxy_pass = os.getenv("WEBSHARE_PROXY_PASS")
        if proxy_user and proxy_pass:
            from youtube_transcript_api.proxies import WebshareProxyConfig
            ytt_api = YouTubeTranscriptApi(
                proxy_config=WebshareProxyConfig(
                    proxy_username=proxy_user,
                    proxy_password=proxy_pass,
                )
            )
        else:
            ytt_api = YouTubeTranscriptApi()

        try:
            transcript = ytt_api.fetch(
                video_id, languages=["en", "en-US", "en-GB", "en-IN"]
            )
        except Exception:
            t_list = ytt_api.list(video_id)
            chosen = next(iter(t_list), None)
            if chosen is None:
                return None
            transcript = (
                chosen.fetch()
                if chosen.language_code.startswith("en")
                else chosen.translate("en").fetch()
            )

        segs: List[Dict[str, Any]] = []
        for entry in transcript:
            raw_txt = (
                entry.get("text", "")
                if isinstance(entry, dict)
                else getattr(entry, "text", "")
            )
            txt = sanitize_transcript_text(str(raw_txt or "")).strip()
            start = float(
                entry.get("start", 0.0)
                if isinstance(entry, dict)
                else getattr(entry, "start", 0.0)
            )
            dur = float(
                entry.get("duration", 2.0)
                if isinstance(entry, dict)
                else getattr(entry, "duration", 2.0)
            )
            if txt:
                segs.append(
                    {
                        "start_sec": start,
                        "end_sec": start + dur,
                        "text": txt,
                        "avg_logprob": -0.10,
                    }
                )
        if segs:
            print(f"[CAPTIONS FAST] Fetched {len(segs)} segments via youtube-transcript-api")
            return segs
    except Exception as exc:
        print(f"[CAPTIONS WARN] youtube-transcript-api skipped ({exc}); using Gemini video fallback.")
    return None


def _extract_windows_via_gemini_youtube(
    source_url: str,
    window_sec: int = 25,
    user_gemini_key: Optional[str] = None,
) -> tuple[Optional[List[Dict[str, Any]]], str, str]:
    """
    Tier 2 Fallback (Cloud-Safe, Zero Caption Requirement):
    Passes the public YouTube URL across a multi-model Gemini fallback chain
    (gemini-2.5-flash -> gemini-2.5-flash-lite -> gemini-2.0-flash) via Part.from_uri,
    extracting spoken lecture content and on-screen slide text in [MM:SS] intervals.
    Returns (windows, status_msg, model_used).
    """
    from app.gateway.client import _USER_GEMINI_KEY, sanitize_error_message

    settings = get_settings()
    api_key = (
        user_gemini_key
        or _USER_GEMINI_KEY.get()
        or os.getenv("GEMINI_API_KEY")
        or settings.GEMINI_API_KEY
        or ""
    ).strip()
    if not api_key:
        return (
            None,
            "YouTube captions were blocked on cloud IP and GEMINI_API_KEY is not configured for video fallback.",
            "none",
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        canonical_url = f"https://www.youtube.com/watch?v={extract_video_id(source_url)}"

        prompt = (
            "Extract a timestamped chronological outline of every topic, definition, "
            "formula, example, on-screen slide text, and concept taught in this lecture "
            "in 25-second intervals ([MM:SS] topic and explanation).\n\n"
            "Formatting rules:\n"
            "- Output one line per interval starting strictly with [MM:SS] (or [HH:MM:SS] if over 1 hour).\n"
            "- Include specific technical terms, theorem names, equations, and explanations spoken or shown on slides.\n"
            "- Do not include markdown headers, bullet points, or intro/outro commentary."
        )

        raw_text = ""
        used_model = GEMINI_VIDEO_FALLBACK_MODELS[0]
        last_err: Optional[Exception] = None

        for model_name in GEMINI_VIDEO_FALLBACK_MODELS:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[
                            types.Part.from_uri(
                                file_uri=canonical_url,
                                mime_type="video/mp4",
                            ),
                            prompt,
                        ],
                    )
                    candidate_text = (getattr(response, "text", None) or "").strip()
                    if candidate_text:
                        raw_text = candidate_text
                        used_model = model_name
                        break
                except Exception as model_exc:
                    last_err = model_exc
                    err_str = str(model_exc)
                    is_transient = any(
                        code in err_str
                        for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXHAUSTED")
                    )
                    print(f"[GEMINI VIDEO WARN] {model_name} attempt {attempt + 1} failed: {err_str[:160]}")
                    if is_transient and attempt == 0:
                        time.sleep(1.5)
                        continue
                    break
            if raw_text:
                break

        if not raw_text:
            err_msg = sanitize_error_message(
                f"Gemini YouTube URL extraction failed across fallback models: {last_err}"
            )
            print(f"[GEMINI VIDEO ERROR] {err_msg}")
            return None, err_msg, used_model

        line_pattern = re.compile(r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*[-–:]?\s*(.+)$")
        parsed_entries: List[Dict[str, Any]] = []

        for line in raw_text.splitlines():
            clean_line = unicodedata.normalize("NFKC", line).strip()
            if not clean_line:
                continue
            m = line_pattern.match(clean_line)
            if m:
                ts_raw, body = m.group(1), sanitize_transcript_text(m.group(2)).strip()
                if not body:
                    continue
                start_sec = _parse_timestamp_to_sec(ts_raw)
                parsed_entries.append(
                    {
                        "start_sec": start_sec,
                        "end_sec": start_sec + float(window_sec),
                        "timestamp": format_mmss(start_sec),
                        "speech_text": body,
                        "slide_ocr_text": "",
                        "combined_text": body,
                        "avg_logprob": -0.10,
                    }
                )
            elif parsed_entries:
                extra = sanitize_transcript_text(clean_line).strip()
                if extra:
                    parsed_entries[-1]["combined_text"] += f" {extra}"
                    parsed_entries[-1]["speech_text"] += f" {extra}"

        if parsed_entries:
            print(
                f"[GEMINI VIDEO FALLBACK] Extracted {len(parsed_entries)} timestamped windows via {used_model}."
            )
            return parsed_entries, "OK", used_model
        return None, "Could not parse timestamped intervals from Gemini video output.", used_model
    except Exception as exc:
        err_msg = sanitize_error_message(f"Gemini YouTube URL extraction failed: {exc}")
        print(f"[GEMINI VIDEO ERROR] {err_msg}")
        return None, err_msg, "none"


def parse_video_source(
    source: str,
    browser_for_cookies: Optional[str] = None,
    user_gemini_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    2-Tier Cloud-Safe Video Ingestion with Disk Cache:
    0. Instant disk cache hit by video_id (~0.01s).
    1. Fast `youtube-transcript-api` (~1.5s, 0 LLM tokens).
    2. Automatic Fallback across Gemini models (`2.5-flash` -> `2.5-flash-lite` -> `2.0-flash`).
    """
    t_total = time.perf_counter()
    timings: Dict[str, Any] = {}

    settings = get_settings()
    video_id = extract_video_id(source)
    is_url = source.startswith(("http://", "https://"))

    # Tier 0: Instant cache hit by video_id
    cache_path = Path(tempfile.gettempdir()) / f"sga_video_{video_id}.json"
    if is_url and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("passed_guard") and cached.get("windows"):
                cached.setdefault("step_timings", {})["cache_hit"] = True
                cached["step_timings"]["total_ingestion_sec"] = round(
                    time.perf_counter() - t_total, 3
                )
                return cached
        except Exception:
            pass

    title = f"YouTube Lecture ({video_id})"
    duration = 0.0

    # Tier 1: Fast Captions first
    t0 = time.perf_counter()
    raw_segs = _fetch_youtube_captions_fast(video_id) if is_url else None
    ocr_slides: List[Dict[str, Any]] = []
    windows: List[Dict[str, Any]] = []
    mean_lp = -0.10

    if raw_segs:
        duration = max((s["end_sec"] for s in raw_segs), default=600.0)
        if duration > settings.MAX_VIDEO_DURATION_SEC:
            return {
                "video_id": video_id,
                "title": title,
                "duration_sec": duration,
                "passed_guard": False,
                "guard_reason": f"Duration {duration}s exceeds allowed limit ({settings.MAX_VIDEO_DURATION_SEC}s).",
                "windows": [],
                "ocr_slides": [],
                "step_timings": timings,
            }

        guard = check_media_guard(duration, len(raw_segs), mean_lp)
        if not guard.passed:
            return {
                "video_id": video_id,
                "title": title,
                "duration_sec": duration,
                "mean_logprob": mean_lp,
                "passed_guard": False,
                "guard_reason": guard.reason,
                "windows": [],
                "ocr_slides": [],
                "step_timings": timings,
            }
        timings["transcription_sec"] = round(time.perf_counter() - t0, 2)
        timings["transcription_mode"] = "youtube_captions_fast"

        t_merge = time.perf_counter()
        windows = merge_multimodal_windows(
            raw_segs, ocr_slides, window_sec=settings.WINDOW_SECONDS
        )
        timings["window_merge_sec"] = round(time.perf_counter() - t_merge, 2)
    else:
        windows, fallback_err, used_model = _extract_windows_via_gemini_youtube(
            source,
            window_sec=settings.WINDOW_SECONDS,
            user_gemini_key=user_gemini_key,
        )
        windows = windows or []
        timings["transcription_sec"] = round(time.perf_counter() - t0, 2)
        timings["transcription_mode"] = f"{used_model.replace('-', '_')}_youtube_uri"

        if not windows:
            return {
                "video_id": video_id,
                "title": title,
                "duration_sec": duration,
                "passed_guard": False,
                "guard_reason": (
                    f"Could not extract lecture content from this YouTube URL ({fallback_err}). "
                    "Ensure the video is public or paste the transcript directly."
                ),
                "windows": [],
                "ocr_slides": [],
                "step_timings": timings,
            }
        duration = max((w["end_sec"] for w in windows), default=600.0)

    timings["total_ingestion_sec"] = round(time.perf_counter() - t_total, 2)

    result = {
        "video_id": video_id,
        "title": title,
        "duration_sec": duration,
        "mean_logprob": mean_lp,
        "mean_ocr_conf": 0.0,
        "passed_guard": True,
        "guard_reason": "Passed lecture ingestion quality gates.",
        "windows": windows,
        "ocr_slides": ocr_slides,
        "step_timings": timings,
    }

    if is_url:
        try:
            cache_path.write_text(json.dumps(result), encoding="utf-8")
        except Exception:
            pass

    return result


def parse_raw_transcript_text(
    transcript_text: str, title: str = "Pasted Lecture Transcript"
) -> Dict[str, Any]:
    cleaned = sanitize_transcript_text(transcript_text).strip()
    words = cleaned.split()
    segs = []
    for idx in range(0, len(words), 60):
        start_sec = (idx // 60) * 25.0
        segs.append({
            "start_sec": start_sec,
            "end_sec": start_sec + 25.0,
            "text": " ".join(words[idx : idx + 60]),
            "avg_logprob": -0.10,
        })
    windows = merge_multimodal_windows(segs, [], window_sec=25)
    return {
        "video_id": "pasted-transcript",
        "title": title,
        "duration_sec": len(segs) * 25.0,
        "passed_guard": len(cleaned) >= 120,
        "guard_reason": "Passed pasted transcript guard." if len(cleaned) >= 120 else "Transcript too short.",
        "windows": windows,
        "ocr_slides": [],
        "step_timings": {"transcription_mode": "manual_paste"},
    }
