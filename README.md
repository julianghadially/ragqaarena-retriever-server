# ragqa-retriever-server

A standalone, long-running **local** HTTP server for the dense-embedding retriever
used by the LangProBe `RAGQAArenaTech` benchmark.

## Why this exists

The retriever loads a **3.7GB `index.pt` + 557MB corpus** into memory. When that
load lived inside the eval process it was re-paid on every fresh eval run (and even
at import time), causing eval startup to intermittently time out.

This server loads the corpus + index **once at boot** and stays warm. Every eval run
then makes cheap `localhost` HTTP calls instead of loading multiple GB. It also fully
decouples the heavy IO from the optimizable pipeline code, so the CodeEvolver
optimizer can never touch or reload the index.

Hosting is **local-only** by design: retrieval for ~16 concurrent eval threads is
light (one offloaded OpenAI embedding call + one sub-100ms `torch.matmul` per search,
and the matmul releases the GIL so the threaded WSGI server runs them in parallel).
The only real cost is ~8GB resident RAM for the index + corpus.

## Run

```bash
# Install (CPU torch)
uv sync   # or: pip install -e .

# Point at an existing data copy to avoid re-downloading ~4GB, e.g. the
# LangProBe checkout's data dir, then boot:
OPENAI_API_KEY=sk-... \
RAGQA_DATA_DIR=/Users/<you>/Documents/code/LangProBe-CodeEvolver/langProBe/RAGQAArenaTech/data \
  python -m ragqa_retriever
```

The server boots, logs a single index load, then serves on `http://0.0.0.0:8894`.
On first run without `RAGQA_DATA_DIR` files present, it downloads them into `./data`.

## Endpoints

```
GET /api/search?query=<str>&k=<int>
    -> {"query": "<str>", "topk": [{"text": "<passage>", "score": <float>}, ...]}

GET /health
    -> {"status": "ok", "passages": <corpus_len>}
```

```bash
curl 'http://localhost:8894/health'
curl 'http://localhost:8894/api/search?query=install%20docker&k=3'
```

## Environment variables

| Var | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | (required) | Embeds queries via `text-embedding-3-small` |
| `RAGQA_DATA_DIR` | `data` | Dir holding `index.pt` / `test_collection.jsonl` |
| `RAGQA_HOST` | `0.0.0.0` | Bind host |
| `RAGQA_PORT` | `8894` | Bind port |
| `RAGQA_THREADS` | `24` | WSGI worker threads (set ≥ eval `num_threads`) |
| `RAGQA_TORCH_THREADS` | `4` | Per-matmul BLAS threads (avoids CPU oversubscription) |

## Client

The LangProBe `RAGQAArenaTech` pipeline talks to this server via
`RAGQAArenaTech_retrieval.HTTPEmbeddingRetriever`, configured with
`RAGQA_RETRIEVER_URL` (default `http://localhost:8894/api/search`). Start this server
before running any RAGQA eval.

## Load test

```bash
python tests/load_test.py http://localhost:8894
```
