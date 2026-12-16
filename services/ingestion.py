import hashlib
import tempfile
import uuid

from data_loader import embed_texts, load_and_chunk_pdf, load_and_chunk_txt
from vector_db import QdrantStorage

# This handles both PDFs and raw text input
def chunk(data, pdf):
    if pdf is not None:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
            file.write(pdf)
            file.flush()
            chunks = load_and_chunk_pdf(file.name)
        content = pdf
    else:
        content = data["raw_text"].strip().encode()
        chunks = load_and_chunk_txt(data["raw_text"])
    if not any(c.strip() for c in chunks):
        raise ValueError("No readable text found")
    source = data.get("source_id") or hashlib.sha256(content).hexdigest()
    return {"chunks": chunks, "source": source, "filename": data.get("filename") or source}


def index_in_vector_db(document):
    source = document["source"]
    chunks = document["chunks"]
    store = QdrantStorage()
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{i}"))
               for i in range(start, start + len(batch))]
        payloads = [{"source": source, "filename": document["filename"], "text": text}
                    for text in batch]
        store.upsert(ids, embed_texts(batch), payloads)
    return {"source_id": source, "upserted": len(chunks)}
