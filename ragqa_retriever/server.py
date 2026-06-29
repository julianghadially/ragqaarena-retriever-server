"""Flask app exposing the dense embedding retriever over HTTP.

Mirrors the request/response shape of ``colbert-server`` so DSPy/HTTP clients can
treat the two retrieval backends near-identically:

    GET /api/search?query=<str>&k=<int>  -> {"query": ..., "topk": [{"text", "score"}, ...]}
    GET /health                          -> {"status": "ok", "passages": <int>}
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flask import Flask, request

if TYPE_CHECKING:  # pragma: no cover
    from .retriever import EmbeddingRetriever

DEFAULT_K = 5
MAX_K = 100


def create_app(retriever: EmbeddingRetriever) -> Flask:
    """Build a Flask app that serves dense-retrieval search results."""
    app = Flask(__name__)
    counter = {"api": 0}

    def _parse_k(raw) -> int:
        try:
            return max(1, min(int(raw), MAX_K))
        except (TypeError, ValueError):
            return DEFAULT_K

    @app.route("/api/search", methods=["GET"])
    def api_search():
        query = request.args.get("query")
        if not query:
            return {"query": "", "topk": []}
        k = _parse_k(request.args.get("k"))
        counter["api"] += 1
        topk = retriever.search(query, k=k)
        return {"query": query, "topk": topk}

    @app.route("/health", methods=["GET"])
    def health():
        return {"status": "ok", "passages": len(retriever.corpus)}

    return app
