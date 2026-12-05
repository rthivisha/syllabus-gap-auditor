# Syllabus Gap Audit AI

**Forward-RAG Lecture Companion & Fact-Verifier** that aligns YouTube lectures (spoken transcript + on-screen slide intervals) against authoritative reference PDFs (textbooks, technical reports, and syllabi).

Instead of guessing missing chapters from negative thresholds, the system extracts chronological topics from the lecture (`[MM:SS]`), runs two-stage asymmetric dense retrieval + cross-encoder reranking against Pinecone, verifies speaker claims against exact PDF page quotes, surfaces supporting technical mechanisms from the reference document, and isolates external/bonus lecture topics.

---

## Architecture Highlights

1. **Multimodal Video Ingestion (`app/ingestion/loaders/video_loader.py`)**
   - Tier 1 fast caption retrieval via `youtube-transcript-api` with automatic fallback to **Gemini 2.5 Flash** (`Part.from_uri(..., mime_type="video/mp4")`) to extract `[MM:SS]` speech and slide intervals even on cloud IPs.
2. **3-Tier Deterministic PDF Indexing (`app/ingestion/loaders/pdf_loader.py`, `app/ingestion/chunking/splitter.py`)**
   - PyMuPDF (`fitz`) text extraction + `doc.get_toc()` page-to-subsection mapping + fast-guarded vector `[TABLE]` Markdown extraction + selective parallel `pytesseract` OCR on diagram pages.
   - Hierarchical parent-child chunking (`~140`-word child chunks embedded with `BAAI/bge-base-en-v1.5` in **Pinecone**, paired with `~650`-word parent context and atomic `[TABLE]`/`[OCR_DIAGRAM_TEXT]` preservation).
3. **Two-Stage Retrieval + Forward-RAG Grounding (`app/agents/nodes/gap_auditor.py`, `app/services/vector/reranker.py`)**
   - **Stage 1 (Dense Recall):** Asymmetric BGE query (`input_type="query"`) retrieving broad Pinecone candidates (`top_k=10` in production / `top_k=15` in benchmark evaluation) gated at cosine similarity `>= 0.35`.
   - **Stage 2 (Cross-Encoder Precision):** FlashRank (`ms-marco-MiniLM-L-12-v2`) reranks candidates capped to `1,800` characters (~450 words) to stay safely inside FlashRank's 512-token window.
   - **Stage 3 (Claim Verification):** Compares lecture segments against top reranked PDF excerpts using Groq via **Cloudflare AI Gateway**, preserving exact page citations and quotes.
4. **Orchestration, UI & Governance (`app/agents/graph.py`, `app/main.py`, `ui/app.py`)**
   - **LangGraph (`StateGraph`)** routes `project_guide`, `pdf_qa`, and `media_ingestion -> gap_auditor -> evaluator_critic -> finalizer`, persisting sessions and audit runs in **Neon PostgreSQL**.

---

## Reproducible RAG Benchmark (`evals/pipeline.py`)

Measured locally with `python -m evals.pipeline` across [`evals/golden_dataset.json`](evals/golden_dataset.json) (`harness-engineering-v4-e81b5a4855`, `sim_threshold = 0.35`, `k = 3`, using `BAAI/bge-base-en-v1.5` + FlashRank `ms-marco-MiniLM-L-12-v2` + `openai/gpt-oss-20b` LLM judge):

| Metric | Score | Notes |
| --- | ---: | --- |
| **Precision@3** | `0.8889` | Two-stage dense (`N=15`) + FlashRank reranking (`k=3`) |
| **Recall@3** | `0.5000` | Unique relevant pages captured within top-3 chunks |
| **MRR** | `1.0000` | Every verified query ranked a relevant PDF page at #1 |
| **NDCG@3** | `0.7660` | Graded relevance with page-level deduplication |
| **Negative Rejection Rate** | `1.0000` | Off-topic / promo control (`he_negative_promo_04`) cleanly rejected at `< 0.35` |
| **Faithfulness** | `1.0000` | Zero hallucinated claims or fabricated citations |
| **Answer Relevance** | `0.6667` | Alignment vs. video topic claim |
| **Answer Correctness** | `0.5400` | Factual F1 overlap against curated `ground_truth_answer` |

---

## Running Locally & Running Evals

1. **Activate the virtual environment** (Windows PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Run the end-to-end retrieval + generation benchmark**:
   ```powershell
   python -m evals.pipeline
   ```
3. **Start the backend & Streamlit UI**:
   ```powershell
   uvicorn app.main:app --reload
   streamlit run ui/app.py
   ```
