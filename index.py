from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings

# Use a local embedding model
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Use a local LLM via Ollama (run: ollama pull llama3 first)
Settings.llm = Ollama(model="gemma:2b", request_timeout=300.0)

import os
import chromadb
import fitz                          # PyMuPDF for PDFs
from docx import Document as DocxDocument   # python-docx for DOCX

from llama_index.core import VectorStoreIndex, StorageContext, Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
#from llama_index.embeddings.ollama import OllamaEmbedding

#Settings.llm = Ollama(model="mistral", request_timeout=180.0)
#Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

DATA_DIR   = "./data"
CHROMA_DIR = "./chroma_db"


# DOCX extractor
def extract_docx(filepath):
    doc   = DocxDocument(filepath)
    lines = []

    for para in doc.paragraphs:
        if para.text.strip():
            lines.append(para.text.strip())

    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                lines.append(row_text)

    return "\n".join(lines)


# PDF extractor (normal + OCR fallback)
def extract_pdf(filepath):
    doc  = fitz.open(filepath)
    text = "".join(page.get_text() for page in doc)
    doc.close()

    # Check if text is readable
    readable = sum(1 for c in text if c.isalpha())
    ratio    = readable / max(len(text), 1)

    if ratio < 0.5:
        print(f"  Garbage detected (ratio {ratio:.2f}) - trying OCR...")
        text = extract_pdf_ocr(filepath)

    return text


def extract_pdf_ocr(filepath):
    import pytesseract
    from pdf2image import convert_from_path
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # Windows
    pages     = convert_from_path(filepath, dpi=300)
    full_text = ""
    for i, page in enumerate(pages):
        print(f"  OCR page {i+1}/{len(pages)}...")
        full_text += f"\n--- Page {i+1} ---\n{pytesseract.image_to_string(page)}"
    return full_text


# TXT / MD extractor 
def extract_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# Load all files from ./data 
documents = []

for filename in os.listdir(DATA_DIR):
    filepath = os.path.join(DATA_DIR, filename)
    ext      = filename.lower().split(".")[-1]
    text     = ""

    print(f"\nProcessing: {filename}")

    if ext == "pdf":
        text = extract_pdf(filepath)
    elif ext == "docx":
        text = extract_docx(filepath)
    elif ext in ("txt", "md", "csv"):
        text = extract_txt(filepath)
    else:
        print(f"  Skipping unsupported file type: {ext}")
        continue

    if not text.strip():
        print(f" No text extracted - skipping")
        continue

    print(f" Extracted {len(text):,} characters")
    documents.append(Document(
        text=text,
        metadata={"file_name": filename}
    ))

print(f"\nTotal documents loaded: {len(documents)}")

# Chunk 
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=100)
nodes    = splitter.get_nodes_from_documents(documents)
print(f"Total chunks: {len(nodes)}")

# Preview first chunk  confirm real text
print(f"\nFirst chunk preview:\n{'-'*50}\n{nodes[0].text[:400]}\n{'-'*50}")

# Index into ChromaDB 
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    chroma_client.delete_collection("my_knowledge_base")
    print("\nCleared old index")
except Exception:
    pass

chroma_collection = chroma_client.get_or_create_collection("my_knowledge_base")
vector_store      = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context   = StorageContext.from_defaults(vector_store=vector_store)

VectorStoreIndex(nodes, storage_context=storage_context)
print("\n Indexing complete! Run query.py to test.")