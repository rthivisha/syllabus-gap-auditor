import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from app.ingestion.processor import process_and_index_pdf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a local PDF into Neon DB + Pinecone.")
    parser.add_argument("pdf_positional", nargs="?", help="Path to local PDF")
    parser.add_argument("--pdf", dest="pdf_flag", help="Path to local PDF")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass cache, purge stale Pinecone vectors for this doc_id, and re-ingest.",
    )
    args = parser.parse_args()

    raw_path = args.pdf_flag or args.pdf_positional
    if not raw_path:
        print("Usage: python -m scripts.ingest_local --pdf <path_to_pdf> [--force]")
        sys.exit(1)

    pdf_path = Path(raw_path)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    print(f"Ingesting {pdf_path.name} ({pdf_path.stat().st_size / (1024 * 1024):.1f} MB)...")
    result = process_and_index_pdf(
        file_bytes=pdf_path.read_bytes(),
        filename=pdf_path.name,
        uploaded_by="local_cli",
        force=args.force,
    )
    print("Done:", result)
