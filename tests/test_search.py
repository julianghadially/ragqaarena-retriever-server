"""Smoke tests for the Flask app, using a fake retriever (no index load)."""

from ragqa_retriever.server import create_app


class FakeRetriever:
    """Stand-in for EmbeddingRetriever so tests don't load the 3.7GB index."""

    corpus = [{"text": f"passage {i}"} for i in range(10)]

    def search(self, query, k=5):
        return [{"text": f"hit for {query} #{i}", "score": 1.0 - i * 0.1} for i in range(k)]


def _client():
    app = create_app(FakeRetriever())
    app.testing = True
    return app.test_client()


def test_health():
    resp = _client().get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body == {"status": "ok", "passages": 10}


def test_search_returns_k_passages():
    resp = _client().get("/api/search?query=install+docker&k=3")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["query"] == "install docker"
    assert len(body["topk"]) == 3
    assert all("text" in d and "score" in d for d in body["topk"])


def test_search_empty_query():
    body = _client().get("/api/search").get_json()
    assert body == {"query": "", "topk": []}


def test_search_k_clamped_and_default():
    # Non-integer k falls back to the default (5).
    assert len(_client().get("/api/search?query=x&k=abc").get_json()["topk"]) == 5
    # Over-large k is clamped to MAX_K (100).
    assert len(_client().get("/api/search?query=x&k=9999").get_json()["topk"]) == 100
