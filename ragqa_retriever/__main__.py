"""Boot the dense retriever once and serve it with a threaded WSGI server.

Usage:
    OPENAI_API_KEY=... python -m ragqa_retriever
    OPENAI_API_KEY=... RAGQA_DATA_DIR=/path/to/data python -m ragqa_retriever

Env vars:
    OPENAI_API_KEY   required -- used to embed queries (text-embedding-3-small)
    RAGQA_DATA_DIR   dir holding index.pt / test_collection.jsonl (default: ./data)
    RAGQA_HOST       bind host (default: 0.0.0.0)
    RAGQA_PORT       bind port (default: 8894)
    RAGQA_THREADS    WSGI worker threads (default: 24)
    RAGQA_TORCH_THREADS  per-matmul BLAS threads (default: 4)
"""

import os
import time

import torch
from waitress import serve

from .retriever import EmbeddingRetriever
from .server import create_app


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "WARNING: OPENAI_API_KEY is not set. The retriever needs it to embed "
            "queries with text-embedding-3-small. Searches will fail without it."
        )

    # Cap per-matmul BLAS fan-out so many concurrent request threads don't each
    # spawn a full-core matmul and oversubscribe the CPU. Concurrency comes from
    # the WSGI thread pool (torch ops release the GIL), not from intra-op threads.
    torch.set_num_threads(int(os.environ.get("RAGQA_TORCH_THREADS", "4")))

    print("Loading corpus + index (once at boot)...")
    t0 = time.perf_counter()
    retriever = EmbeddingRetriever()
    print(
        f"Loaded {len(retriever.corpus)} passages in {time.perf_counter() - t0:.1f}s. "
        "Server is warm; every request now reuses this index."
    )

    app = create_app(retriever)
    host = os.environ.get("RAGQA_HOST", "0.0.0.0")
    port = int(os.environ.get("RAGQA_PORT", "8894"))
    threads = int(os.environ.get("RAGQA_THREADS", "24"))
    print(f"Serving on http://{host}:{port} (threads={threads})")
    serve(app, host=host, port=port, threads=threads)


if __name__ == "__main__":
    main()
