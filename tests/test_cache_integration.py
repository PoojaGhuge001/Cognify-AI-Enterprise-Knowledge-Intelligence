
from src.generation import answer_generator


def test_generate_answer_uses_exact_cache(monkeypatch):
    cached_response = {
        "answer": "Python uses try-except blocks.",
        "sources": [],
        "retrieved_chunks": [],
        "cache_type": "exact"
    }

    class FakeCache:
        def get(self, question):
            return cached_response

    monkeypatch.setattr(
        answer_generator,
        "get_response_cache",
        lambda: FakeCache()
    )

    def should_not_run(question):
        raise AssertionError("Retrieval should not run on cache hit")

    monkeypatch.setattr(
        answer_generator,
        "hybrid_search",
        should_not_run
    )

    result = answer_generator.generate_answer(
        "How to handle errors?",
        use_cache=True
    )

    assert result["answer"] == cached_response["answer"]
    assert result["cache_type"] == "exact"


def test_generate_answer_can_disable_cache(monkeypatch):
    chunks = [
        {
            "title": "Python Tutorial",
            "source_url": "https://docs.python.org/",
            "text": "Python supports exception handling.",
            "semantic_similarity": 50
        }
    ]

    monkeypatch.setattr(
        answer_generator,
        "hybrid_search",
        lambda question: chunks
    )

    monkeypatch.setattr(
        answer_generator,
        "generate_text",
        lambda prompt, temperature: "Python supports exception handling. [1]"
    )

    result = answer_generator.generate_answer(
        "Explain Python exceptions",
        use_cache=False
    )

    assert "exception handling" in result["answer"]
    assert len(result["sources"]) == 1
