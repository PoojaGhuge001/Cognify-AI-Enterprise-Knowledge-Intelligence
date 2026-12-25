
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "cache_threshold_dataset.json"
)

RESULT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "cache_threshold_results.json"
)

MODEL_NAME = "all-MiniLM-L6-v2"

THRESHOLDS = [0.65, 0.68, 0.70, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95]


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        pairs = json.load(file)

    if not pairs:
        raise ValueError("Cache threshold dataset is empty.")

    for pair in pairs:
        required = {
            "id",
            "cached_question",
            "new_question",
            "should_hit",
        }

        if not required.issubset(pair):
            raise ValueError(
                f"Missing fields in pair: {pair.get('id')}"
            )

        if not isinstance(pair["should_hit"], bool):
            raise ValueError(
                f"Invalid label in pair: {pair['id']}"
            )

        if (
            pair["cached_question"].strip().lower()
            == pair["new_question"].strip().lower()
        ):
            raise ValueError(
                f"Exact-match pair found: {pair['id']}"
            )

    return pairs


def calculate_metrics(pairs, similarities, threshold):
    tp = fp = tn = fn = 0

    for pair, similarity in zip(pairs, similarities):
        actual = pair["should_hit"]
        predicted = float(similarity) >= threshold

        if actual and predicted:
            tp += 1
        elif not actual and predicted:
            fp += 1
        elif not actual and not predicted:
            tn += 1
        else:
            fn += 1

    total = len(pairs)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )
    accuracy = (tp + tn) / total if total else 0
    false_hit_rate = fp / (fp + tn) if fp + tn else 0
    cache_hit_rate = (tp + fp) / total if total else 0

    return {
        "threshold": threshold,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "false_hit_rate": round(false_hit_rate, 4),
        "cache_hit_rate": round(cache_hit_rate, 4),
    }


def run_experiment():
    pairs = load_dataset()

    model = SentenceTransformer(MODEL_NAME)

    questions = []
    for pair in pairs:
        questions.append(pair["cached_question"])
        questions.append(pair["new_question"])

    embeddings = model.encode(
        questions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    similarities = []

    for index in range(0, len(embeddings), 2):
        score = cosine_similarity(
            [embeddings[index]],
            [embeddings[index + 1]],
        )[0][0]

        similarities.append(float(score))

    results = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            pairs,
            similarities,
            threshold,
        )
        results.append(metrics)

    output = {
        "experiment": "Semantic Cache Threshold Comparison",
        "model": MODEL_NAME,
        "dataset_size": len(pairs),
        "thresholds_tested": THRESHOLDS,
        "results": results,
        "pair_details": [
            {
                "id": pair["id"],
                "cached_question": pair["cached_question"],
                "new_question": pair["new_question"],
                "expected_hit": pair["should_hit"],
                "similarity": round(similarity, 4),
            }
            for pair, similarity in zip(pairs, similarities)
        ],
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nCACHE THRESHOLD EXPERIMENT")
    print("=" * 75)

    for result in results:
        print(
            f"\nThreshold: {result['threshold']}"
            f"\nPrecision: {result['precision']}"
            f"\nRecall: {result['recall']}"
            f"\nF1 Score: {result['f1_score']}"
            f"\nAccuracy: {result['accuracy']}"
            f"\nFalse Hit Rate: {result['false_hit_rate']}"
            f"\nCache Hit Rate: {result['cache_hit_rate']}"
        )

    print("\nRESULTS SAVED:", RESULT_PATH)


if __name__ == "__main__":
    run_experiment()
