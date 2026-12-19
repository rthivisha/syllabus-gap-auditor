import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from app.ingestion.loaders.docling_loader import parse_pdf_with_docling


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF using Docling into Neon + Pinecone")
    parser.add_argument("--pdf", required=True, help="Path to local PDF")
    parser.add_argument("--user-id", default="local_docling", help="Owner user_id")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    print(f"[DOCLING] Parsing {pdf_path.name} (layout, tables, formulas, reading order)...")
    try:
        pages = parse_pdf_with_docling(pdf_path)
    except ImportError as exc:
        print("Docling is not installed in this environment. Install it first with: pip install docling")
        raise SystemExit(1) from exc
    print(f"[DOCLING] Extracted {len(pages)} structured Markdown pages.")

    from app.ingestion.processor import ingest_preextracted_pages

    res = ingest_preextracted_pages(
        doc_name=pdf_path.name,
        page_count=len(pages),
        pages=pages,
        uploaded_by=args.user_id,
    )
    print("[DONE] Indexed via Docling:", res)


if __name__ == "__main__":
    main()
