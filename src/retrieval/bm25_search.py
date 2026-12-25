
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ChromaDB storage directory
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "knowledge_base"

TOP_K = 5


def tokenize(text):
    """Convert text into lowercase tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def bm25_search(query):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query = query.strip()

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    # Retrieve complete document corpus
    corpus_data = collection.get(
        include=["documents", "metadatas"]
    )

    corpus_documents = corpus_data["documents"]
    corpus_metadatas = corpus_data["metadatas"]
    corpus_ids = corpus_data["ids"]

    if not corpus_documents:
        print("No documents found in database.")
        return []

    # Tokenize documents
    tokenized_corpus = [
        tokenize(document)
        for document in corpus_documents
    ]

    # Initialize BM25
    bm25 = BM25Okapi(tokenized_corpus)

    # Tokenize query
    tokenized_query = tokenize(query)

    if not tokenized_query:
        raise ValueError("Query contains no searchable words.")

    # Calculate BM25 scores
    scores = bm25.get_scores(tokenized_query)

    # Rank documents by score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (-scores[index], index)
    )

    top_indices = ranked_indices[:TOP_K]

    results = []

    for rank, index in enumerate(top_indices, start=1):

        metadata = corpus_metadatas[index]

        result = {
            "rank": rank,
            "chunk_id": corpus_ids[index],
            "text": corpus_documents[index],
            "title": metadata["title"],
            "source_url": metadata["source_url"],
            "domain": metadata["domain"],
            "bm25_score": round(float(scores[index]), 4)
        }

        results.append(result)

    # Display results
    print("\n" + "=" * 60)
    print("COGNIFY AI - BM25 KEYWORD SEARCH RESULTS")
    print("=" * 60)

    print(f"\nUser Query: {query}")
    print(f"Results Found: {len(results)}")

    for result in results:

        print("\n" + "-" * 60)
        print(f"Result {result['rank']}")
        print("-" * 60)

        print(f"Title: {result['title']}")
        print(f"Domain: {result['domain']}")
        print(f"BM25 Score: {result['bm25_score']}")
        print(f"Source: {result['source_url']}")

        print("\nRetrieved Text:")

        text = result["text"]

        print(
            text[:700] + ("..." if len(text) > 700 else "")
        )

    print("\n" + "=" * 60)
    print("BM25 SEARCH COMPLETED")
    print("=" * 60)

    return results


if __name__ == "__main__":

    print("\nWelcome to Cognify AI BM25 Search!")

    user_query = input("\nEnter your question: ")

    bm25_search(user_query)
