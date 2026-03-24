# Movie Recommender — RAG-based Film Recommendation System

A fully local, privacy-preserving movie recommendation system built with Retrieval-Augmented Generation (RAG). Describe what you want to watch in natural language and get grounded recommendations from a database of ~140k films — no hallucinations, no external API calls.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Data Pipeline](#data-pipeline)
- [Retrieval: Semantic Search](#retrieval-semantic-search)
- [Generation: Grounded LLM](#generation-grounded-llm)
- [Logging](#logging)
- [Setup](#setup)
- [Running](#running)

---

## How It Works

Traditional recommendation systems rely on collaborative filtering (what users with similar tastes liked) or keyword matching. This system uses **semantic search** to understand the *meaning* of a user's request, then hands those results to a local LLM that synthesises a grounded recommendation.

```
User query
    │
    ▼
[ Embedding model ]  ──►  dense vector (384-dim)
    │
    ▼
[ ChromaDB ]  ──►  top-k most similar movie documents (cosine similarity)
    │
    ▼
[ Context builder ]  ──►  structured prompt with title, year, genres, synopsis
    │
    ▼
[ Local LLM (Ollama) ]  ──►  grounded recommendation
    │
    ▼
[ JSONL logger ]  ──►  logs/interactions.jsonl
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        rag.py                           │
│                                                         │
│  retrieve(query)                                        │
│    └─► SentenceTransformer.encode(query) → embedding   │
│    └─► ChromaDB.query(embedding, k=5) → top-k docs     │
│                                                         │
│  create_context(docs, meta)                             │
│    └─► formats docs into structured prompt context      │
│                                                         │
│  chat_complete(messages)                                │
│    └─► Ollama local LLM → response string              │
│                                                         │
│  recommend(query, history)                              │
│    └─► orchestrates retrieve → context → LLM → log     │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   scripts/ingest.py                     │
│                                                         │
│  One-time script: reads CSVs → preprocesses →          │
│  encodes → stores in ChromaDB in batches of 5000       │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   src/preprocessing.py                  │
│                                                         │
│  get_data → load_all_data → dedup_data →               │
│  normalize_genre_overview → convert_dict               │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
movie_recommender/
├── base_data/                        # Raw CSV datasets (TMDB)
│   ├── movies_dataset_tmdb_2000_2007.csv
│   ├── movies_dataset_tmdb_2009_2020.csv
│   └── movies_dataset_tmdb_2020_2024.csv
├── chroma_db/                        # Persistent vector store (auto-generated)
├── logs/
│   └── interactions.jsonl            # Interaction logs (auto-generated)
├── scripts/
│   └── ingest.py                     # One-time ingestion script
├── src/
│   ├── __init__.py
│   └── preprocessing.py              # Data loading and cleaning
├── rag.py                            # Core RAG logic
├── test.py                           # Manual test script
└── pyproject.toml
```

---

## Data Pipeline

Data comes from three TMDB CSV exports covering 2000–2024. The ingestion pipeline (`scripts/ingest.py`) runs once to build the vector store.

### Steps

**1. Load** — all CSVs prefixed with `movies_` are discovered and concatenated into a single DataFrame.

**2. Deduplicate & filter** — exact duplicate rows are dropped; any row missing `genres` or `overview` is removed (these fields are essential to the document representation).

**3. Normalise genres** — the pipe-delimited genre string (`"Action|Adventure|Sci-Fi"`) is split into a list and lowercased. Special characters (`/`, `,`, `&`, `-`) are replaced with spaces; non-alphabetic characters are stripped:

```python
re.sub(r"[^a-z\s]", "", re.sub(r"[\/,&\-]", " ", item.strip().lower()))
```

**4. Normalise overview** — the synopsis is lowercased and stripped of non-alphabetic characters. This reduces noise in the embedding input.

**5. Build document string** — each movie is serialised into a single string that becomes the unit stored and searched in ChromaDB:

```
{title} ({year}). {genre1}, {genre2}, .... {normalised overview}
```

**6. Encode** — all documents are encoded in one batch by `SentenceTransformer("all-MiniLM-L6-v2")`, producing a `(N, 384)` float32 matrix.

**7. Ingest in batches** — ChromaDB has a hard limit of 5461 items per `.add()` call. Documents, embeddings, IDs, and metadata are sliced into batches of 5000 and inserted sequentially.

---

## Retrieval: Semantic Search

### Embedding model

The system uses [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) from the `sentence-transformers` library. It maps text to a **384-dimensional dense vector space** where semantically similar texts are geometrically close.

Key properties:
- 22M parameters, very fast on CPU
- Trained on 1B+ sentence pairs with contrastive learning
- Optimised for semantic similarity tasks

### Similarity metric

ChromaDB defaults to **cosine similarity** between the query embedding $\mathbf{q}$ and each stored document embedding $\mathbf{d}_i$:

$$\text{sim}(\mathbf{q}, \mathbf{d}_i) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\| \cdot \|\mathbf{d}_i\|}$$

The top $k=5$ documents with the highest similarity scores are returned.

### Why semantic search over keyword search?

A keyword search for *"a psychopathic businessman hiding a dark secret"* would fail unless those exact words appear in the synopsis. A semantic search understands that this description is conceptually close to *American Psycho*'s synopsis even if the wording differs entirely.

---

## Generation: Grounded LLM

### The hallucination problem

Small LLMs have strong priors from pre-training and will confidently generate plausible-sounding movies that don't exist in the database. The core mitigation strategy is **hard grounding**: the LLM is given only the retrieved candidates and explicitly instructed it cannot go beyond them.

### Prompt structure

Every request is assembled as a multi-turn chat:

```
[system]  STRICT RULES: only recommend from the candidate list...
[user]    Request: {query}
          You MUST only recommend from these candidates:
          Title: Foo (2003)
          Genres: [action, thriller]
          Synopsis: ...

          Title: Bar (1999)
          ...
[assistant] (previous turn, if any)
[user]    (new query)
```

Conversation history is prepended so the model can refine suggestions across turns.

### Model

Currently `qwen2.5:3b` via Ollama. Key generation parameters:

| Parameter     | Value | Effect |
|---------------|-------|--------|
| `temperature` | 0.7   | Moderate creativity; lower = more deterministic |
| `num_ctx`     | 4096  | Context window; fits ~5 movie synopses comfortably |

**Model selection trade-offs:**

| Model | Size | Speed | Instruction following |
|-------|------|-------|-----------------------|
| `smollm2:1.7b` | 1.7B | Very fast | Poor |
| `qwen2.5:3b` | 3B | Fast | Good |
| `phi4-mini` | 3.8B | Fast | Very good |
| `llama3.1:8b` | 8B | Moderate | Excellent |

For this task, instruction-following quality matters most — the model must stay within the retrieved candidate set. `phi4-mini` or `qwen2.5:3b` offer the best speed/compliance balance.

---

## Logging

Every interaction is appended to `logs/interactions.jsonl` as a newline-delimited JSON record:

```json
{
  "id": "uuid4",
  "timestamp": "2025-01-01T12:00:00",
  "model": "qwen2.5:3b",
  "query": "a thriller about identity and memory",
  "retrieved": ["Memento", "Shutter Island", "..."],
  "response": "Based on your request...",
  "latency": 1342
}
```

`latency` is end-to-end milliseconds (retrieval + LLM generation). This log is useful for evaluating retrieval quality and tracking response times over time.

---

## Setup

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv)
- [Ollama](https://ollama.com) running locally

### Install dependencies

```bash
uv sync
```

### Pull an LLM

```bash
ollama pull qwen2.5:3b
```

### Ingest the dataset

Run once to build the ChromaDB vector store (takes a few minutes for ~140k movies):

```bash
uv run python scripts/ingest.py
```

---

## Running

### Test the pipeline

```bash
uv run python test.py
```

### Use as a module

```python
from rag import recommend

response = recommend("a slow-burn psychological horror set in an isolated location", history=[])
print(response)

# multi-turn
history = [{"role": "user", "content": "..."}, {"role": "assistant", "content": response}]
followup = recommend("something more recent", history=history)
```

### Change the model

Edit `OLLAMA_MODEL` in [rag.py](rag.py):

```python
OLLAMA_MODEL = "phi4-mini"  # or llama3.1:8b, qwen2.5:3b, etc.
```

### Example of streamlit app 

![alt text](image.png)