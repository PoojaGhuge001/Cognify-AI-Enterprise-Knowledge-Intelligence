
import json
import hashlib
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input directory containing raw documents
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "python"

# Output directory for processed chunks
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

# Create output directory
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)


# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


def create_chunks(text, chunk_size=CHUNK_SIZE,
                  overlap=CHUNK_OVERLAP):
    """Split document text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(start + chunk_size, len(words))

        chunk_text = " ".join(words[start:end])

        chunks.append(chunk_text)

        if end == len(words):
            break

    return chunks


def process_document(file_path):
    """Load a raw document and generate its chunks."""

    try:
        document = json.loads(
            file_path.read_text(encoding="utf-8")
        )

        document_id = document["document_id"]
        content = document["content"]

        if not content.strip():
            print(f"Skipping empty document: {file_path.name}")
            return 0

        # Generate chunks
        text_chunks = create_chunks(content)

        total_chunks = len(text_chunks)

        processed_chunks = []

        for index, chunk_text in enumerate(text_chunks):

            # Generate unique chunk ID
            chunk_hash = hashlib.sha256(
                f"{document_id}_{index}_{chunk_text}".encode("utf-8")
            ).hexdigest()

            chunk_id = chunk_hash[:16]

            chunk = {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "title": document.get("title", ""),
                "source_url": document.get("source_url", ""),
                "domain": document.get("domain", ""),
                "chunk_index": index + 1,
                "total_chunks": total_chunks,
                "text": chunk_text,
                "word_count": len(chunk_text.split())
            }

            processed_chunks.append(chunk)

        # Save all chunks of one document
        output_file = CHUNKS_DIR / f"{document_id}_chunks.json"

        output_file.write_text(
            json.dumps(
                processed_chunks,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print(f"\nDocument: {document.get('title', 'Untitled')}")
        print(f"Document ID: {document_id}")
        print(f"Original Words: {len(content.split())}")
        print(f"Total Chunks: {total_chunks}")
        print(f"Saved At: {output_file}")

        return total_chunks

    except (json.JSONDecodeError, KeyError, OSError,
            TypeError, ValueError) as error:

        print(f"Error processing {file_path.name}: {error}")
        return 0


def process_all_documents():
    """Process all available raw JSON documents."""

    document_files = sorted(RAW_DATA_DIR.glob("*.json"))

    if not document_files:
        print("No raw documents found!")
        return

    print("\nStarting text preprocessing and chunking...")
    print(f"Documents found: {len(document_files)}")

    total_documents = 0
    total_chunks = 0

    for file_path in document_files:

        chunks_created = process_document(file_path)

        if chunks_created > 0:
            total_documents += 1
            total_chunks += chunks_created

    print("\n" + "=" * 45)
    print("TEXT CHUNKING SUMMARY")
    print("=" * 45)
    print(f"Documents processed: {total_documents}")
    print(f"Total chunks generated: {total_chunks}")
    print(f"Chunk size: {CHUNK_SIZE} words")
    print(f"Chunk overlap: {CHUNK_OVERLAP} words")
    print(f"Output directory: {CHUNKS_DIR}")
    print("=" * 45)


if __name__ == "__main__":
    process_all_documents()
