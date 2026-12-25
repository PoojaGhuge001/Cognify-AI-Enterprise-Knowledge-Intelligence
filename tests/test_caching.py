
import pytest

import src.caching.response_cache as cache_module
from src.caching.response_cache import ResponseCache


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cache_module,
        "CACHE_DB_PATH",
        tmp_path / "response_cache.db"
    )
    return ResponseCache(similarity_threshold=0.85)


def test_cache_initializes_empty(cache):
    assert cache.count() == 0


def test_exact_match_cache(cache, monkeypatch):
    monkeypatch.setattr(
        cache,
        "_create_embedding",
        lambda question: [1.0, 0.0]
    )

    response = {
        "answer": "Python handles errors using exceptions.",
        "sources": ["python.org"],
        "retrieved_chunks": []
    }

    cache.set("How to handle errors in Python?", response)
    result = cache.get("How to handle errors in Python?")

    assert result is not None
    assert result["answer"] == response["answer"]
    assert result["cache_type"] == "exact"


def test_semantic_match_cache(cache, monkeypatch):
    def fake_embedding(question):
        if question == "How to handle errors in Python?":
            return [1.0, 0.0]
        return [0.99, 0.01]

    monkeypatch.setattr(cache, "_create_embedding", fake_embedding)

    response = {
        "answer": "Use try and except blocks.",
        "sources": [],
        "retrieved_chunks": []
    }

    cache.set("How to handle errors in Python?", response)
    result = cache.get("How do I handle exceptions in Python?")

    assert result is not None
    assert result["answer"] == response["answer"]
    assert result["cache_type"] == "semantic"



def test_cache_miss_below_threshold(cache, monkeypatch):
    def fake_embedding(question):
        if question == "python question":
            return [1.0, 0.0]
        return [0.0, 1.0]

    monkeypatch.setattr(cache, "_create_embedding", fake_embedding)

    cache.set("Python question", {"answer": "Python answer"})
    result = cache.get("Completely different question")

    assert result is None



def test_cache_clear(cache, monkeypatch):
    monkeypatch.setattr(
        cache,
        "_create_embedding",
        lambda question: [1.0, 0.0]
    )

    cache.set("Python question", {"answer": "Python answer"})
    assert cache.count() == 1

    cache.clear()
    assert cache.count() == 0


def test_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        ResponseCache(similarity_threshold=1.5)
