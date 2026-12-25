
import json
import io
from pathlib import Path
from contextlib import redirect_stdout

from src.retrieval.semantic_search import semantic_search
from src.retrieval.bm25_search import bm25_search
from src.retrieval.hybrid_retrieval import hybrid_search

from src.evaluation.evaluation_metrics import evaluate_retrieval


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = PROJECT_ROOT / "data" / "evaluation" / "test_queries.json"


def load_test_queries():

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def run_quietly(search_function):

    def wrapper(query):

        # Suppress detailed search output during evaluation
        with redirect_stdout(io.StringIO()):
            results = search_function(query)

        return results

    return wrapper


def main():

    test_queries = load_test_queries()

    print("\n" + "=" * 60)
    print("COGNIFY AI - RETRIEVAL MODEL EVALUATION")
    print("=" * 60)

    search_methods = {
        "Semantic Search": semantic_search,
        "BM25 Search": bm25_search,
        "Hybrid Search": hybrid_search
    }

    all_results = {}

    for method_name, search_function in search_methods.items():

        print("\n" + "#" * 60)
        print(f"Evaluating: {method_name}")
        print("#" * 60)

        results = evaluate_retrieval(
            test_queries,
            run_quietly(search_function),
            k=5
        )

        all_results[method_name] = results

    # Final comparison
    print("\n" + "=" * 70)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 70)

    print(
        f"\n{'Method':<20}"
        f"{'Recall@5':<15}"
        f"{'MRR':<15}"
        f"{'nDCG@5':<15}"
    )

    print("-" * 65)

    for method, scores in all_results.items():

        print(
            f"{method:<20}"
            f"{scores['Recall@5']:<15.4f}"
            f"{scores['MRR']:<15.4f}"
            f"{scores['nDCG@5']:<15.4f}"
        )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
