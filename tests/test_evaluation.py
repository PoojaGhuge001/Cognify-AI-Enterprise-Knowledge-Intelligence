
from src.evaluation.evaluation_metrics import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)


def test_recall_at_5():
    results = [
        {"source_url": "https://example.com/page1"},
        {"source_url": "https://example.com/page2"}
    ]

    relevant = ["https://example.com/page1"]

    assert recall_at_k(results, relevant, k=5) == 1.0


def test_reciprocal_rank():
    results = [
        {"source_url": "https://example.com/page2"},
        {"source_url": "https://example.com/page1"}
    ]

    relevant = ["https://example.com/page1"]

    assert reciprocal_rank(results, relevant) == 0.5


def test_ndcg_at_5():
    results = [
        {"source_url": "https://example.com/page1"},
        {"source_url": "https://example.com/page2"}
    ]

    relevant = ["https://example.com/page1"]

    assert ndcg_at_k(results, relevant, k=5) == 1.0


def test_duplicate_documents():
    results = [
        {"source_url": "https://example.com/page1"},
        {"source_url": "https://example.com/page1"}
    ]

    relevant = ["https://example.com/page1"]

    assert reciprocal_rank(results, relevant) == 1.0
    assert ndcg_at_k(results, relevant, k=5) == 1.0


def test_empty_relevant_sources():
    results = [
        {"source_url": "https://example.com/page1"}
    ]

    assert recall_at_k(results, [], k=5) == 0.0
    assert reciprocal_rank(results, []) == 0.0
    assert ndcg_at_k(results, [], k=5) == 0.0
