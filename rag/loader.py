"""Reading files and splitting them into chunks that remember their page number."""
import io
import re


def read_pages(name: str, data: bytes):
    """Return a list of (page_number, text) for a PDF or plain-text file."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(1, data.decode("utf-8", errors="ignore"))]


def chunk_pages(source: str, pages, size: int = 800, overlap: int = 150):
    """Split each page into overlapping chunks, preferring to end on a sentence.

    Every chunk is a dict: {"source": file name, "page": page number, "text": ...}.
    Keeping the page number is what lets the chatbot cite exactly where an answer came from.
    """
    chunks = []
    for page_no, text in pages:
        text = re.sub(r"\s+", " ", text).strip()
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                cut = text.rfind(". ", start + size // 2, end)
                if cut != -1:
                    end = cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"source": source, "page": page_no, "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks
