import pdfplumber
from vectordb.qdrant_store import add_text

def ingest_pdf(file_path: str):
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                add_text(text, source=f"page_{i+1}")
