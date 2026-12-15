import sys
from pathlib import Path
from app.ingestion.processor import process_and_index_pdf

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.ingest_local <path_to_pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    print(f"Ingesting {pdf_path.name} ({pdf_path.stat().st_size / (1024 * 1024):.1f} MB)...")
    result = process_and_index_pdf(
        file_bytes=pdf_path.read_bytes(),
        filename=pdf_path.name,
        uploaded_by="local_cli",
    )
    print("Done:", result)
