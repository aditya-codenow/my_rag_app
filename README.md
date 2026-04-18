# Local RAG App — CLI
> Ask questions from your own documents using LlamaIndex + ChromaDB + Ollama. Fully local, no cloud, no API costs.

---

## Project Structure

```
my_rag_app/
├── data/               ← put your files here (PDF, DOCX, TXT, etc.)
├── chroma_db/          ← ChromaDB will store vectors here (auto-created)
├── index.py            ← indexing script (run once)
└── query.py            ← query script (run anytime)
```

| File / Folder | Purpose |
|---|---|
| `data/` | Drop your PDF, DOCX, TXT, MD, or CSV files here before indexing |
| `chroma_db/` | Auto-created by ChromaDB — stores all vector embeddings on disk |
| `index.py` | Reads files from `data/`, extracts text, chunks it, embeds it, saves to `chroma_db/` |
| `query.py` | Loads the index from `chroma_db/` and answers questions from the command line |

---

## Pre-installations

### 1. Python 3.9+
Download from https://www.python.org/downloads/

```bash
python --version
```

### 2. Ollama (local LLM engine)
Download from https://ollama.com and install. Ollama starts automatically as a background service — **do not run `ollama serve` manually**.

Pull the models used in this project:

```bash
ollama pull gemma:2b
ollama pull nomic-embed-text
```

Verify Ollama is running:

```bash
curl http://localhost:11434
# Expected: Ollama is running
```

### 3. Python packages

```bash
pip install llama-index
pip install llama-index-llms-ollama
pip install llama-index-embeddings-huggingface
pip install llama-index-vector-stores-chroma
pip install chromadb
pip install pymupdf
pip install python-docx
pip install sentence-transformers
```

For scanned PDFs (OCR support), also install:

```bash
pip install pytesseract pdf2image
```

And the Tesseract OCR engine:
- **Windows:** https://github.com/UB-Mannheim/tesseract/wiki — add to PATH after install
- **Mac:** `brew install tesseract`
- **Linux:** `sudo apt install tesseract-ocr`

---

## How to Run

### Step 1 — Add your files
Copy PDF, DOCX, TXT, MD, or CSV files into the `data/` folder.

### Step 2 — Run the indexer (once)
```bash
python index.py
```

This will:
- Extract text from every file in `data/`
- Auto-switch to OCR if a PDF is scanned/image-based
- Split text into overlapping chunks (512 tokens, 100 overlap)
- Embed each chunk using `BAAI/bge-small-en-v1.5`
- Save all vectors to `chroma_db/` on disk

Successful output looks like:
```
Processing: DietPlan.docx
  Extracted 12,400 characters

Total documents loaded: 1
Total chunks: 47

First chunk preview:
--------------------------------------------------
Breakfast: Oats with fruits and nuts. Lunch: Brown rice...
--------------------------------------------------

Cleared old index
✅ Indexing complete! Run query.py to test.
```

### Step 3 — Query your documents
```bash
python query.py
```

Edit the question inside `query.py`:
```python
response = query_engine.query("Give list of Non-Starchy Vegetables")
print(response)
```

---

## Supported File Types

| Extension | Reader | Notes |
|---|---|---|
| `.pdf` | PyMuPDF + OCR fallback | Auto-detects scanned vs text-based |
| `.docx` | python-docx | Extracts paragraphs and tables |
| `.txt` | built-in `open()` | Plain text, UTF-8 |
| `.md` | built-in `open()` | Markdown files |
| `.csv` | built-in `open()` | Comma-separated data |

---

## Model Configuration

Both `index.py` and `query.py` share the same settings block at the top:

```python
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm         = Ollama(model="gemma:2b", request_timeout=300.0)
```

**Recommended models by available RAM:**

| Model | RAM needed | Pull command |
|---|---|---|
| `gemma:2b` (default) | ~2 GB | `ollama pull gemma:2b` |
| `mistral` | ~5 GB | `ollama pull mistral` |
| `qwen2:7b` | ~5 GB | `ollama pull qwen2:7b` |
| `llama3` | ~6 GB | `ollama pull llama3` |

To switch model, update both files:
```python
Settings.llm = Ollama(model="mistral", request_timeout=180.0)
```

---

## Debugging — Inspect Retrieved Chunks

Uncomment the retriever block in `query.py` to see exactly what context the LLM is reading:

```python
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve("your question here")

for i, node in enumerate(nodes):
    print(f"Chunk {i+1} | Score: {node.score:.3f}")
    print(f"File: {node.metadata.get('file_name', 'unknown')}")
    print(f"Text: {node.text[:300]}")
    print("-" * 50)
```

**Score guide:**

| Score | Meaning |
|---|---|
| `0.80 – 1.0` | Strong match — relevant content found |
| `0.60 – 0.80` | Weak match — loosely related |
| `< 0.60` | Poor match — content likely not in documents |

If chunks show binary garbage (e.g. `/Dest [ 147 0 R /XYZ...]`), the PDF is scanned — OCR will handle it automatically.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ReadTimeout` | Increase `request_timeout=300.0` or switch to a smaller model |
| `model requires more memory` | Switch to `gemma:2b`. Check `ollama list` and remove large models with `ollama rm <name>` |
| `Only one usage of each socket` | Ollama is already running — do not run `ollama serve` again |
| Chunks show binary/garbage text | PDF is scanned. OCR fallback activates automatically via Tesseract |
| `I cannot answer from context` | Ask a more specific question, or increase `similarity_top_k` in `query.py` |
| `ModuleNotFoundError: llama_index.llms.ollama` | Run `pip install llama-index-llms-ollama` |
| `HF_TOKEN warning` | Set `HF_TOKEN=hf_xxx` as an environment variable to avoid HuggingFace rate limits |
| DOCX chunks show `[Content_Types].xml` | Install `python-docx`: `pip install python-docx` |

---

## Tips for Better Results

- Ask **specific questions** rather than vague ones — `"List non-starchy vegetables"` works better than `"summarize"`
- Increase `similarity_top_k` (e.g. to `10`) for complex questions that need more context
- Re-run `index.py` whenever you add or change files in `data/`
- Use `mistral` or `qwen2:7b` instead of `gemma:2b` if you have 6+ GB free RAM
- Scanned PDFs take 2–20 min to OCR depending on page count — this is a one-time cost
- A 30 MB PDF takes roughly 8–15 minutes to index with HuggingFace embeddings

---

## How It Works

**Indexing phase** (`index.py` — run once):
1. Reads every file in `data/` using the appropriate extractor
2. Splits text into overlapping chunks of 512 tokens
3. Converts each chunk to a vector using the embedding model
4. Saves vectors + text + filename metadata to `chroma_db/` on disk

**Query phase** (`query.py` — run any time):
1. Your question is converted to a vector using the same embedding model
2. ChromaDB finds the top-K chunks with highest cosine similarity
3. Retrieved chunks are passed to the LLM as context
4. LLM generates an answer grounded only in your documents

> All processing is 100% local. No data is sent to any external server.
