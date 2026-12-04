import os
import fitz  # PyMuPDF


def _split(text, chunk_size=800, overlap=150):
    start = 0
    while start < len(text):
        yield text[start:start + chunk_size]
        start += chunk_size - overlap


def load_pdf(file_path):
    """PDF -> chunks with page-number location."""
    doc = fitz.open(file_path)
    source = os.path.basename(file_path)
    chunks = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if not text:
            continue
        for piece in _split(text):
            chunks.append({"text": piece, "source": source,
                           "location": f"page {page_num}", "type": "pdf"})
    return chunks


def load_text(text, name):
    """Plain text -> chunks."""
    chunks = []
    for i, piece in enumerate(_split(text.strip()), start=1):
        chunks.append({"text": piece, "source": name,
                       "location": f"part {i}", "type": "text"})
    return chunks