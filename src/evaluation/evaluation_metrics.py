
import math


def normalize_url(url):
    return url.rstrip("/")


def unique_source_results(retrieved_results):
    """
    Keep only the first retrieved chunk from each source URL.
    Evaluation is performed at page/source level.
    """

    unique_results = []
    seen_sources = set()

    for result in retrieved_results:

        source = normalize_url(result["source_url"])

        if source not in seen_sources:
            seen_sources.add(source)
            unique_results.append(result)

    return unique_results


def recall_at_k(retrieved_results, relevant_sources, k=5):

    if not relevant_sources:
        return 0.0

    retrieved_results = unique_source_results(retrieved_results)

    retrieved_sources = {
        normalize_url(result["source_url"])
        for result in retrieved_results[:k]
    }

    relevant_sources = {
        normalize_url(source)
        for source in relevant_sources
    }

    relevant_found = retrieved_sources.intersection(
        relevant_sources
    )

    return len(relevant_found) / len(relevant_sources)


def reciprocal_rank(retrieved_results, relevant_sources):

    if not relevant_sources:
        return 0.0

    retrieved_results = unique_source_results(retrieved_results)

    relevant_sources = {
        normalize_url(source)
        for source in relevant_sources
    }

    for rank, result in enumerate(retrieved_results, start=1):

        source = normalize_url(result["source_url"])

        if source in relevant_sources:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved_results, relevant_sources, k=5):

    if not relevant_sources:
        return 0.0

    retrieved_results = unique_source_results(retrieved_results)

    relevant_sources = {
        normalize_url(source)
        for source in relevant_sources
    }

    dcg = 0.0

    for rank, result in enumerate(
        retrieved_results[:k], start=1
    ):

        source = normalize_url(result["source_url"])

        relevance = 1 if source in relevant_sources else 0

        dcg += relevance / math.log2(rank + 1)

    ideal_relevant = min(len(relevant_sources), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def evaluate_retrieval(test_queries, search_function, k=5):

    recall_scores = []
    mrr_scores = []
    ndcg_scores = []

    for test_case in test_queries:

        query = test_case["query"]
        relevant_sources = test_case["relevant_sources"]

        print(f"\nEvaluating Query: {query}")

        retrieved_results = search_function(query)

        recall = recall_at_k(
            retrieved_results, relevant_sources, k
        )

        mrr = reciprocal_rank(
            retrieved_results, relevant_sources
        )

        ndcg = ndcg_at_k(
            retrieved_results, relevant_sources, k
        )

        recall_scores.append(recall)
        mrr_scores.append(mrr)
        ndcg_scores.append(ndcg)

        print(f"Recall@{k}: {recall:.4f}")
        print(f"MRR: {mrr:.4f}")
        print(f"nDCG@{k}: {ndcg:.4f}")

    total_queries = len(test_queries)

    if total_queries == 0:
        raise ValueError("Evaluation dataset is empty.")

    results = {
        f"Recall@{k}": sum(recall_scores) / total_queries,
        "MRR": sum(mrr_scores) / total_queries,
        f"nDCG@{k}": sum(ndcg_scores) / total_queries
    }

    print("\n" + "=" * 50)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 50)

    for metric, score in results.items():
        print(f"{metric}: {score:.4f}")

    return results
