
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ChromaDB storage directory
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Configuration
MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "knowledge_base"

TOP_K = 5
CANDIDATE_K = 10
RRF_CONSTANT = 60


def tokenize(text):
    """Convert text into lowercase tokens."""

    return re.findall(r"\b\w+\b", text.lower())


def hybrid_search(query):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query = query.strip()

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    total_records = collection.count()

    if total_records == 0:
        print("No documents found in database.")
        return []

    # Retrieve complete document corpus for BM25
    corpus_data = collection.get(
        include=["documents", "metadatas"]
    )

    corpus_documents = corpus_data["documents"]
    corpus_metadatas = corpus_data["metadatas"]
    corpus_ids = corpus_data["ids"]

    # Tokenize documents for BM25
    tokenized_corpus = [
        tokenize(document)
        for document in corpus_documents
    ]

    # Initialize BM25
    bm25 = BM25Okapi(tokenized_corpus)

    # ----------------------------------
    # 1. SEMANTIC SEARCH
    # ----------------------------------

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(CANDIDATE_K, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    semantic_ids = semantic_results["ids"][0]
    semantic_distances = semantic_results["distances"][0]

    semantic_ranks = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            semantic_ids, start=1
        )
    }

    semantic_distance_map = {
        chunk_id: distance
        for chunk_id, distance in zip(
            semantic_ids, semantic_distances
        )
    }

    # ----------------------------------
    # 2. BM25 KEYWORD SEARCH
    # ----------------------------------

    tokenized_query = tokenize(query)

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_ranked_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    bm25_ranked_indices = bm25_ranked_indices[
        :min(CANDIDATE_K, total_records)
    ]

    bm25_ids = [
        corpus_ids[index]
        for index in bm25_ranked_indices
    ]

    bm25_ranks = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            bm25_ids, start=1
        )
    }

    bm25_score_map = {
        corpus_ids[index]: float(bm25_scores[index])
        for index in bm25_ranked_indices
    }

    # ----------------------------------
    # 3. RECIPROCAL RANK FUSION
    # ----------------------------------

    all_candidate_ids = set(semantic_ids) | set(bm25_ids)

    fused_results = []

    for chunk_id in all_candidate_ids:

        rrf_score = 0.0

        if chunk_id in semantic_ranks:
            rrf_score += 1 / (
                RRF_CONSTANT + semantic_ranks[chunk_id]
            )

        if chunk_id in bm25_ranks:
            rrf_score += 1 / (
                RRF_CONSTANT + bm25_ranks[chunk_id]
            )

        # Find original document information
        index = corpus_ids.index(chunk_id)

        metadata = corpus_metadatas[index]
        document = corpus_documents[index]

        distance = semantic_distance_map.get(chunk_id)

        similarity = (
            (1 - distance) * 100
            if distance is not None
            else None
        )

        fused_results.append({
            "chunk_id": chunk_id,
            "text": document,
            "title": metadata["title"],
            "source_url": metadata["source_url"],
            "domain": metadata["domain"],
            "semantic_similarity": (
                round(similarity, 2)
                if similarity is not None
                else None
            ),
            "bm25_score": round(
                bm25_score_map.get(chunk_id, 0.0), 4
            ),
            "rrf_score": rrf_score,
            "semantic_rank": semantic_ranks.get(chunk_id),
            "bm25_rank": bm25_ranks.get(chunk_id)
        })

    # Sort by combined RRF score
    fused_results.sort(
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    final_results = fused_results[:TOP_K]

    # ----------------------------------
    # 4. DISPLAY FINAL RESULTS
    # ----------------------------------

    print("\n" + "=" * 60)
    print("COGNIFY AI - HYBRID SEARCH RESULTS")
    print("=" * 60)

    print(f"\nUser Query: {query}")
    print(f"Semantic Candidates: {len(semantic_ids)}")
    print(f"BM25 Candidates: {len(bm25_ids)}")
    print(f"Final Results: {len(final_results)}")

    for rank, result in enumerate(
        final_results, start=1
    ):

        print("\n" + "-" * 60)
        print(f"Result {rank}")
        print("-" * 60)

        print(f"Title: {result['title']}")
        print(f"Domain: {result['domain']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")

        print(
            f"Semantic Rank: {result['semantic_rank']}"
        )

        print(
            f"BM25 Rank: {result['bm25_rank']}"
        )

        print(f"Source: {result['source_url']}")

        print("\nRetrieved Text:")
        print(
            result["text"][:700]
            + ("..." if len(result["text"]) > 700 else "")
        )

    print("\n" + "=" * 60)
    print("HYBRID SEARCH COMPLETED")
    print("=" * 60)

    return final_results


if __name__ == "__main__":

    print("\nWelcome to Cognify AI Hybrid Search!")

    user_query = input(
        "\nEnter your question: "
    )

    hybrid_search(user_query)
