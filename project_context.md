# Syllabus Gap Audit AI — Project & System Architecture Documentation

## 1. Project Overview & Purpose
**Syllabus Gap Audit AI** is a **Forward-RAG Lecture Companion & Fact-Verifier** that aligns a YouTube lecture's spoken transcript and slide content against an authoritative reference PDF (such as a textbook, technical paper, or syllabus). Instead of guessing missing book chapters via brittle negative thresholds, the pipeline extracts the chronological concepts taught in the video, retrieves the exact matching sections from Pinecone via asymmetric dense search, fact-checks the speaker's claims against exact PDF page quotes, and surfaces concrete technical mechanisms from those pages that the lecture simplified or skipped—while cleanly separating external/bonus video topics.

## 2. How to Get Started (Step-by-Step User Workflow)
1. **Select or Upload a Reference PDF:** Upload a PDF textbook, paper, or syllabus into the upload bar on the main screen (which runs 3-tier extraction, parent-child chunking, and Pinecone indexing before activating it) or select one of the pre-indexed sample documents.
2. **Choose Audit Depth Mode:** In the floating AI Composer pill, toggle between **⚡ Fast** (rapid segment-level forward grounding) or **🔭 Deep Research** (thorough multi-excerpt verification with citation checks).
3. **Apply a YouTube Lecture URL:** Paste a YouTube lecture link and choose whether to ground it against the **entire document** or **specific chapters/sections**.
4. **Ask About the PDF:** Ask any question about the active PDF—or click a suggested section chip—to run section-targeted metadata retrieval + asymmetric Pinecone search with exact page citations.
5. **Inspect Grounded Results & Citations:** Review the **Verified Topics & Reference PDF Deep-Dives** (with `[MM:SS] ↔ Page X` mappings and exact textbook quotes), **Video-Only / External Topics**, and the **Verified Document Sources** evidence cards.

## 3. Complete Tech Stack & 4-Stage Pipeline
- **Stage 1 — Multimodal Video & Slide Extraction (`video_loader.py`):**
  - Fast caption extraction via `youtube-transcript-api` (~1.5s) with automatic fallback to **Gemini 2.5 Flash** (`Part.from_uri(..., mime_type="video/mp4")`) to extract timestamped `[MM:SS]` speech and on-screen slide intervals even on cloud IPs.
- **Stage 2 — 3-Tier Deterministic PDF Indexing (`pdf_loader.py` & `splitter.py`):**
  - Extracts native vector text via PyMuPDF (`fitz`), maps exact page-to-subsection boundaries via `doc.get_toc()`, converts vector tables to `[TABLE]` Markdown blocks, runs selective parallel `pytesseract` OCR on diagram pages, and builds hierarchical parent-child chunks (`~140`-word child vectors + `~650`-word parent context) in **Pinecone** using **`BAAI/bge-base-en-v1.5`** (`768-d`).
- **Stage 3 — Forward-RAG Claim Verification (`gap_auditor.py`):**
  - Segments the video transcript into chronological topics (`[MM:SS]`), runs asymmetric forward queries (`is_query=True`) against Pinecone for each video topic, verifies alignment against retrieved PDF excerpts, and extracts deep-dive technical details present in the PDF that the video glossed over.
- **Stage 4 — Citation Grounding & Persistence (`evaluator.py`, `graph.py`, `ui/app.py`):**
  - **LangGraph (`StateGraph`)** orchestrates intent routing (`project_guide`, `pdf_qa`, `media_ingestion -> gap_auditor -> evaluator_critic -> finalizer`), persists runs and sessions in **Neon PostgreSQL**, and streams openly visible Markdown tables and source cards in **Streamlit**.
- **LLM Gateway & BYOK Governance:** Server-configured Gemini and Groq use **Cloudflare AI Gateway** with automatic failover; optional per-request BYOK keys bypass the 5-turn guest quota without persisting credentials.
