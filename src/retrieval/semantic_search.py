
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ChromaDB storage directory
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Configuration
MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "knowledge_base"
TOP_K = 5


def semantic_search(query):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Access existing collection
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    total_records = collection.count()

    if total_records == 0:
        print("No documents found in database.")
        return []

    # Generate query embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    # Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    ids = results["ids"][0]

    print("\n" + "=" * 55)
    print("COGNIFY AI - SEMANTIC SEARCH RESULTS")
    print("=" * 55)

    print(f"\nUser Query: {query}")
    print(f"Results Found: {len(documents)}")

    retrieved_results = []

    for index, (doc, metadata, distance, chunk_id) in enumerate(
        zip(documents, metadatas, distances, ids),
        start=1
    ):

        # Convert cosine distance to similarity
        similarity = (1 - distance) * 100

        result = {
            "rank": index,
            "chunk_id": chunk_id,
            "text": doc,
            "title": metadata["title"],
            "source_url": metadata["source_url"],
            "domain": metadata["domain"],
            "similarity": round(similarity, 2)
        }

        retrieved_results.append(result)

        print("\n" + "-" * 55)
        print(f"Result {index}")
        print("-" * 55)

        print(f"Title: {result['title']}")
        print(f"Domain: {result['domain']}")
        print(f"Similarity: {result['similarity']}%")
        print(f"Chunk ID: {chunk_id}")
        print(f"Source: {result['source_url']}")

        print("\nRetrieved Text:")
        print(doc[:700] + ("..." if len(doc) > 700 else ""))

    print("\n" + "=" * 55)
    print("SEMANTIC SEARCH COMPLETED")
    print("=" * 55)

    return retrieved_results


if __name__ == "__main__":

    print("\nWelcome to Cognify AI Semantic Search!")

    user_query = input(
        "\nEnter your question: "
    )

    semantic_search(user_query)
