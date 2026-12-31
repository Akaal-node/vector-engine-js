# Python Vector Search Engine + Personal AI Assistant

A complete Python conversion of **Vector Engine JS + Personal AI Assistant**. It implements three vector search algorithms **from scratch** (Brute Force, KD-Tree, and HNSW), extracts and chunks PDF documents with PyMuPDF, generates local embeddings and answers through Ollama, and exposes an interactive CLI assistant with JSON persistence.

> **Main idea:** Add a PDF → extract text → split into overlapping chunks → generate embeddings → store vectors in a custom index → ask a question → retrieve top-K chunks → generate a grounded answer with a local LLM.

No vector database or ANN libraries (`FAISS`, `ChromaDB`, `Milvus`, `hnswlib`, `Annoy`, `scikit-learn`) and no RAG frameworks (`LangChain`, `LlamaIndex`) are used.

---

## 1. Architecture Overview

```mermaid
flowchart TD
    A["PDF Document"] --> B["pdf_service.py (PyMuPDF)"]
    B --> C["chunk_service.py (120 words, 20 overlap)"]
    C --> D["embedding_service.py (Ollama nomic-embed-text)"]
    D --> E["vector_search_service.py"]
    E --> F["VectorIndexManager (index_manager.py)"]
    F --> G[("In-memory Index: bruteForce / kdTree / hnsw")]
    F --> H[("data/vectors.json")]

    Q["User Question"] --> R["embedding_service.py (search_query:)"]
    R --> S["VectorIndexManager.search()"]
    G --> S
    S --> T["Top-K Chunks (default K=3)"]
    T --> U["llm_service.py (Ollama qwen3.5:2b-q4_K_M)"]
    U --> V["Grounded Answer + Source Passages"]
```

---

## 2. Project Structure

```text
vector-engine-python/
├── src/
│   ├── config.py                    # Central dataclass configuration & env overrides
│   ├── app.py                       # Interactive CLI Personal AI Assistant
│   ├── demo.py                      # HNSW vs Brute Force comparison demo
│   ├── core/
│   │   ├── distance.py              # Validation, dot product, magnitude, L1/L2/cosine
│   │   ├── priority_queue.py        # Custom binary heap PriorityQueue
│   │   ├── brute_force.py           # Exact linear scan vector index
│   │   ├── kd_tree.py               # Balanced KD-Tree with branch pruning
│   │   ├── hnsw.py                  # Multilayer HNSW graph index
│   │   └── index_manager.py         # Unified manager, rebuilds, JSON save/load
│   └── services/
│       ├── pdf_service.py           # PDF text extraction via PyMuPDF
│       ├── chunk_service.py         # Word-based overlapping chunker
│       ├── embedding_service.py     # Ollama embedding client + cache + dim validation
│       ├── vector_search_service.py # Connects embeddings to VectorIndexManager
│       ├── ingestion_service.py     # End-to-end PDF ingestion pipeline
│       ├── llm_service.py           # Ollama LLM answer generator
│       └── rag_service.py           # RAG orchestration + source formatting
├── data/
│   ├── documents/                   # Place PDF files here
│   └── vectors.json                 # Persisted records (created on save)
├── tests/                           # Pytest test suite (56 tests)
├── benchmarks/
│   ├── benchmark_search.py          # Brute Force vs KD-Tree vs HNSW benchmark
│   └── results/                     # Saved JSON & CSV benchmark measurements
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## 3. Technology Stack

| Package | Purpose |
|---|---|
| `numpy` | Vector representation and fast numerical distance math |
| `PyMuPDF` (`pymupdf`) | Selectable text extraction from PDF files |
| `httpx` | Synchronous HTTP communication with local Ollama server |
| `pytest` | Automated unit and integration test suite |

Standard library modules used: `json`, `pathlib`, `os`, `math`, `time`, `dataclasses`, `typing`, `logging`, `random`, `statistics`, `tracemalloc`, `argparse`, `csv`.

---

## 4. Installation & Setup

```powershell
cd vector-engine-python
python -m pip install -r requirements.txt
```

### Ollama Setup (Optional External Runtime Prerequisite)

Ollama is **not** required to import the modules, inspect the source code, run the vector search demo, run benchmarks, or execute the offline unit test suite (all HTTP calls are mocked with `httpx.MockTransport`).

To run the live PDF ingestion and RAG Q&A features in the CLI, install and start [Ollama](https://ollama.com/) locally at `http://localhost:11434`, then pull the two models referenced by the original JavaScript implementation:

```powershell
ollama pull nomic-embed-text:latest
ollama pull qwen3.5:2b-q4_K_M
```

> **Verification note:** Live Ollama integration has **not** been tested on a running daemon in this repository's current build environment. All Ollama request/response contracts (URLs, headers, model names, prefixes, payloads, options, error handling) are verified via offline mocked `httpx` tests.

You can override defaults via environment variables (`OLLAMA_URL`, `EMBEDDING_MODEL`, `LLM_MODEL`, `VECTOR_STORAGE_PATH`, `VECTOR_ALGORITHM`, `VECTOR_METRIC`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `DEFAULT_TOP_K`, `LLM_TEMPERATURE`, `OLLAMA_TIMEOUT`).

---

## 5. How the Components Work

### PDF Ingestion & Chunking
- `extract_pdf_text()` reads selectable text from every page via PyMuPDF and fails loudly for missing, empty, unreadable, or image-only PDFs.
- `chunk_text()` splits text into word windows using the original defaults: **120 words per chunk** and **20 words of overlap**.

### Embeddings (`nomic-embed-text:latest`)
- Uses `search_document:` prefix for document chunks and `search_query:` prefix for user questions.
- Validates returned vector finiteness and dimensionality consistency across requests.
- Caches repeated `(task, text)` lookups in memory to avoid redundant Ollama calls.

### Custom Vector Search Algorithms

| Algorithm | Search Type | Supported Metrics | Update / Delete Behavior |
|---|---|---|---|
| **Brute Force** | Exact (`O(N·d)`) | `euclidean`, `manhattan`, `cosine` | In-place dict overwrite/delete on index; manager rebuilds for uniform semantics |
| **KD-Tree** | Exact with branch pruning | `euclidean`, `manhattan` | Rebuilds balanced median-split tree on insert/update/delete |
| **HNSW** | Approximate multilayer graph | `euclidean`, `manhattan`, `cosine` | Manager maintains records and rebuilds graph on update/delete |

#### HNSW Traversal Flow

```mermaid
flowchart TD
    A["Entry point at maxLayer"] --> B["Greedy search on upper layer"]
    B --> C["Descend one layer"]
    C --> D{"Layer > 0?"}
    D -->|Yes| B
    D -->|No| E["Arrive at layer 0"]
    E --> F["Best-first search with max(k, efSearch)"]
    F --> G["Sort candidates by distance"]
    G --> H["Return top K results"]
```

### JSON Persistence Compatibility
`VectorIndexManager.save()` and `.load()` preserve the original JavaScript `version: 1` schema (`version`, `algorithm`, `options`, `records`) so saved `vectors.json` files are interoperable between the JS and Python engines.

---

## 6. Running the Application

```powershell
# Interactive Personal AI Assistant CLI
python -m src.app

# Quick HNSW vs Brute Force comparison demo
python -m src.demo
```

CLI menu options:
1. Add PDF document
2. Ask a question (retrieves top 3 chunks by default)
3. View documents
4. Delete a document (removes indexed chunks; does not delete the PDF file)
5. Exit

---

## 7. Running Tests & Benchmarks

```powershell
# Run the complete unit test suite (Ollama is mocked)
python -m pytest

# Run search algorithm benchmarks (saves JSON & CSV in benchmarks/results/)
python benchmarks/benchmark_search.py --sizes 1000 --dims 32 --queries 30 --k 10 --ef 50 100 150
```

You can also pass larger sizes such as `--sizes 1000 10000` (and `--skip-kdtree` for very high dimensions).

---

## 8. Current Limitations

- Only reads selectable text from PDFs (no OCR for scanned documents).
- Requires a locally running Ollama daemon for live embedding and LLM calls.
- Uses JSON file persistence instead of a concurrent production database.
- HNSW update/delete rebuilds the graph through `VectorIndexManager` rather than mutating graph edges in place.
- HNSW is approximate and trades latency vs. recall based on `M`, `efConstruction`, and `efSearch`.
- Word-based chunking rather than token-aware or structure-aware splitting.
