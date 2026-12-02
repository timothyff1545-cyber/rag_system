
import pymupdf


def split_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def process_pdf(content):

    pdf = pymupdf.open(
        stream=content,
        filetype="pdf"
    )

    all_chunks = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text()

        chunks = split_text(text)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "page": page_number
            })

    pdf.close()

    return all_chunks
