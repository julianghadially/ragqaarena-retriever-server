"""Dense embedding retriever over the LoTTE 'technology' corpus.

The corpus (passages only, no gold labels) plus a precomputed OpenAI-embedding
index, loaded **once at server boot** and shared across every request thread.

This is the heavy infrastructure that used to live inside the LangProBe eval
process (``langProBe/RAGQAArenaTech/RAGQAArenaTech_retrieval.py``). Moving it into
a standalone, long-running server means the 3.7GB ``index.pt`` is loaded a single
time when the server starts and stays warm across every eval run -- instead of
being re-paid on each fresh eval process.

Thread-safety: the retriever is a read-only singleton with no mutable per-call
state. ``search()`` only reads ``self.index``/``self.corpus`` (a torch matmul/topk
and a stateless litellm embed call), so concurrent calls from the WSGI thread pool
are safe.
"""

import os
from pathlib import Path

import requests
import torch
import ujson
from litellm import embedding as Embed

# Where the corpus/index live. Point ``RAGQA_DATA_DIR`` at an existing copy (e.g.
# the LangProBe checkout's ``langProBe/RAGQAArenaTech/data``) to avoid re-downloading
# ~4GB; otherwise files are fetched here on first boot.
DATA_DIR = os.environ.get("RAGQA_DATA_DIR", "data")
CORPUS_URL = "https://huggingface.co/datasets/colbertv2/lotte_passages/resolve/main/technology/test_collection.jsonl"
INDEX_URL = "https://huggingface.co/dspy/cache/resolve/main/index.pt"


def _ensure_file(url: str) -> str:
    """Return the local path for ``url``'s file, downloading only if it is absent.

    No network call is made when the file already exists -- the common case. When a
    download is needed it streams to a ``.part`` file and renames atomically, so a
    file that exists is always complete (no partial-download / size-check dance).
    """
    path = os.path.join(DATA_DIR, os.path.basename(url))
    if os.path.exists(path):
        return path
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{os.path.basename(url)}'...")
    tmp = path + ".part"
    with requests.get(url, stream=True) as r, open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    os.rename(tmp, path)
    print(f"Downloaded '{os.path.basename(url)}'")
    return path


class EmbeddingRetriever:
    """Dense top-k retrieval over the LoTTE 'technology' corpus.

    Embeds queries with OpenAI ``text-embedding-3-small`` and scores them against a
    precomputed passage-embedding index via dot product.
    """

    def __init__(self):
        corpus_path = _ensure_file(CORPUS_URL)
        index_path = _ensure_file(INDEX_URL)
        with open(corpus_path) as f:
            self.corpus = [ujson.loads(line) for line in f]
        # ``mmap=True`` memory-maps the 3.7GB tensor instead of reading it all into
        # RAM up front, so the server is ready to serve quickly after boot.
        self.index = torch.load(index_path, weights_only=True, mmap=True)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top-k passages as dicts: ``{"text": str, "score": float}``.

        Truncation to a max character length is intentionally left to the client so
        server behavior stays identical to the original in-process retriever.
        """
        query_embedding = torch.tensor(
            Embed(input=query, model="text-embedding-3-small").data[0]["embedding"]
        )
        topk_scores, topk_indices = torch.matmul(self.index, query_embedding).topk(k)
        return [
            {"text": self.corpus[idx]["text"], "score": score.item()}
            for idx, score in zip(topk_indices, topk_scores)
        ]
