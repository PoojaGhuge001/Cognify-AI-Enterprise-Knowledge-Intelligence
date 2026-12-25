
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input directory containing processed chunks
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

# Persistent ChromaDB storage directory
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Embedding model
MODEL_NAME = "all-MiniLM-L6-v2"

# ChromaDB collection name
COLLECTION_NAME = "knowledge_base"


def generate_embeddings():

    print("\nStarting embedding generation...")

    # Check input directory
    if not CHUNKS_DIR.exists():
        raise FileNotFoundError(
            f"Chunks directory not found: {CHUNKS_DIR}"
        )

    # Load embedding model
    print(f"\nLoading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    # Initialize persistent ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))

    if not chunk_files:
        raise ValueError("No chunk files found.")

    total_chunks = 0

    # Process each chunk file
    for file_path in chunk_files:

        with open(file_path, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        if not isinstance(chunks, list):
            raise ValueError(
                f"Invalid chunk format: {file_path.name}"
            )

        valid_chunks = [
            chunk for chunk in chunks
            if chunk.get("chunk_id") and chunk.get("text")
        ]

        if not valid_chunks:
            continue

        texts = [
            chunk["text"] for chunk in valid_chunks
        ]

        ids = [
            chunk["chunk_id"] for chunk in valid_chunks
        ]

        metadatas = []

        for chunk in valid_chunks:

            metadata = {
                "document_id": str(chunk["document_id"]),
                "title": str(chunk["title"]),
                "source_url": str(chunk["source_url"]),
                "domain": str(chunk["domain"]),
                "chunk_index": int(chunk["chunk_index"]),
                "total_chunks": int(chunk["total_chunks"]),
                "word_count": int(chunk["word_count"])
            }

            metadatas.append(metadata)

        # Generate numerical vectors
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Store chunks and embeddings in ChromaDB
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        total_chunks += len(valid_chunks)

        print(
            f"Processed: {file_path.name} "
            f"({len(valid_chunks)} chunks)"
        )

    print("\n" + "=" * 45)
    print("EMBEDDING GENERATION SUMMARY")
    print("=" * 45)

    print(f"Chunk files processed: {len(chunk_files)}")
    print(f"Total chunks embedded: {total_chunks}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Vector dimensions: 384")
    print(f"Database: ChromaDB")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Database path: {CHROMA_DIR}")

    print("=" * 45)

    print("\nEmbeddings stored successfully!")


if __name__ == "__main__":
    generate_embeddings()
