
import json
import re
import hashlib
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from src.ingestion.text_chunker import create_chunks
from src.evaluation.evaluation_metrics import (
    evaluate_retrieval,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "python"
TEST_FILE = PROJECT_ROOT / "data" / "evaluation" / "test_queries.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "evaluation" / "chunk_size_results.json"

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
CANDIDATE_K = 10

CONFIGURATIONS = [
    {"name": "Small", "size": 300, "overlap": 50},
    {"name": "Current", "size": 500, "overlap": 75},
    {"name": "Large", "size": 700, "overlap": 100},
]


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def load_documents():
    documents = []

    for path in sorted(RAW_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as file:
            document = json.load(file)

        if document.get("content", "").strip():
            documents.append(document)

    if not documents:
        raise ValueError("No valid raw documents found.")

    return documents


def build_chunks(documents, size, overlap):
    all_chunks = []

    for document in documents:
        texts = create_chunks(
            document["content"],
            chunk_size=size,
            overlap=overlap,
        )

        for index, text in enumerate(texts):
            chunk_id = hashlib.sha256(
                f'{document["document_id"]}_{size}_{overlap}_{index}_{text}'.encode("utf-8")
            ).hexdigest()[:24]

            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "title": document.get("title", ""),
                "source_url": document.get("source_url", ""),
                "domain": document.get("domain", ""),
                "text": text,
                "word_count": len(text.split()),
            })

    return all_chunks


def semantic_search(query, chunks, embeddings, model):
    query_embedding = model.encode(
        query, convert_to_numpy=True
    ).tolist()

    similarities = model.similarity(
        model.encode(
            [query], convert_to_numpy=True
        ),
        embeddings,
    )[0].tolist()

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: similarities[i],
        reverse=True,
    )

    return [
        {
            **chunks[i],
            "rank": rank,
            "similarity": round(float(similarities[i]) * 100, 2),
        }
        for rank, i in enumerate(ranked[:TOP_K], start=1)
    ]


def bm25_search(query, chunks, bm25):
    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: (-scores[i], i),
    )

    return [
        {**chunks[i], "rank": rank, "bm25_score": float(scores[i])}
        for rank, i in enumerate(ranked[:TOP_K], start=1)
    ]


def hybrid_search(query, chunks, embeddings, model, bm25):
    query_embedding = model.encode(
        query, convert_to_numpy=True
    )

    similarities = model.similarity(
        query_embedding, embeddings
    )[0].tolist()

    semantic_ranked = sorted(
        range(len(chunks)),
        key=lambda i: similarities[i],
        reverse=True,
    )[:CANDIDATE_K]

    bm25_scores = bm25.get_scores(tokenize(query))

    bm25_ranked = sorted(
        range(len(chunks)),
        key=lambda i: (-bm25_scores[i], i),
    )[:CANDIDATE_K]

    semantic_ranks = {
        index: rank
        for rank, index in enumerate(semantic_ranked, 1)
    }

    bm25_ranks = {
        index: rank
        for rank, index in enumerate(bm25_ranked, 1)
    }

    candidates = set(semantic_ranked) | set(bm25_ranked)

    fused = []

    for index in candidates:
        score = 0

        if index in semantic_ranks:
            score += 1 / (60 + semantic_ranks[index])

        if index in bm25_ranks:
            score += 1 / (60 + bm25_ranks[index])

        fused.append((index, score))

    fused.sort(key=lambda item: (-item[1], item[0]))

    return [
        {
            **chunks[index],
            "rank": rank,
            "rrf_score": score,
        }
        for rank, (index, score) in enumerate(
            fused[:TOP_K], start=1
        )
    ]


def main():
    print("\nLoading documents and test queries...")

    documents = load_documents()

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        test_queries = json.load(file)

    model = SentenceTransformer(MODEL_NAME)

    all_results = {}

    for config in CONFIGURATIONS:
        name = config["name"]
        size = config["size"]
        overlap = config["overlap"]

        print("\n" + "=" * 60)
        print(f"CHUNK CONFIGURATION: {name}")
        print(f"Size: {size}, Overlap: {overlap}")
        print("=" * 60)

        chunks = build_chunks(documents, size, overlap)

        if not chunks:
            raise ValueError(f"No chunks generated for {name}")

        texts = [chunk["text"] for chunk in chunks]

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        bm25 = BM25Okapi([
            tokenize(text) for text in texts
        ])

        avg_words = sum(
            chunk["word_count"] for chunk in chunks
        ) / len(chunks)

        methods = {
            "Semantic": lambda q: semantic_search(
                q, chunks, embeddings, model
            ),
            "BM25": lambda q: bm25_search(q, chunks, bm25),
            "Hybrid": lambda q: hybrid_search(
                q, chunks, embeddings, model, bm25
            ),
        }

        config_results = {
            "chunk_size": size,
            "overlap": overlap,
            "total_chunks": len(chunks),
            "average_chunk_words": round(avg_words, 2),
            "retrieval": {},
        }

        for method_name, search_function in methods.items():
            print(f"\nEvaluating {method_name}...")

            metrics = evaluate_retrieval(
                test_queries,
                search_function,
                k=5,
            )

            config_results["retrieval"][method_name] = metrics

        all_results[name] = config_results

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 75)
    print("CHUNK SIZE EXPERIMENT SUMMARY")
    print("=" * 75)

    for name, result in all_results.items():
        print(
            f"\n{name}: size={result['chunk_size']}, "
            f"overlap={result['overlap']}, "
            f"chunks={result['total_chunks']}, "
            f"avg_words={result['average_chunk_words']}"
        )

        for method, scores in result["retrieval"].items():
            print(
                f"{method:<10} "
                f"Recall@5={scores['Recall@5']:.4f} "
                f"MRR={scores['MRR']:.4f} "
                f"nDCG@5={scores['nDCG@5']:.4f}"
            )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
