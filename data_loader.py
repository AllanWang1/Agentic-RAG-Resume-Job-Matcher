# Use Llama to load in PDFs
from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

# Chunk the PDFs and embed them and store in the vector database
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_pdf_pages(path: str):
    docs = PDFReader().load_data(file=path)
    texts = []
    for d in docs: 
        if getattr(d, "text", None): 
            texts.append(d.text)
    return texts


def load_and_chunk_pdf(path: str):
    chunks = []
    for t in load_pdf_pages(path):
        chunks.extend(splitter.split_text(t))
    return chunks

def load_and_chunk_txt(raw_text: str): 
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty text provided for chunking.")
    return splitter.split_text(text)

def embed_texts(texts: list[str]) -> list[list[float]]: 
    # Sends to OpenAI to embed the text and return the embeddings
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]
