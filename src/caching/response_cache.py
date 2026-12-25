
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DB_PATH = PROJECT_ROOT / "data" / "cache" / "response_cache.db"

MODEL_NAME = "all-MiniLM-L6-v2"

# Default semantic similarity threshold.
DEFAULT_SIMILARITY_THRESHOLD = 0.85


class ResponseCache:
    """SQLite-based exact and semantic response cache."""

    def __init__(self, similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD):
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("Similarity threshold must be between 0 and 1.")

        self.similarity_threshold = similarity_threshold
        self.model = None

        CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_database()

    def _connect(self):
        return sqlite3.connect(CACHE_DB_PATH)

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_hash TEXT UNIQUE NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    retrieved_chunks TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _get_model(self):
        if self.model is None:
            self.model = SentenceTransformer(MODEL_NAME)
        return self.model

    @staticmethod
    def _normalize_question(question):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        return " ".join(question.lower().strip().split())

    @staticmethod
    def _question_hash(question):
        return hashlib.sha256(question.encode("utf-8")).hexdigest()

    def _create_embedding(self, question):
        embedding = self._get_model().encode(
            question,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()

    def get(self, question):
        """Check exact match first, then semantic similarity."""

        normalized_question = self._normalize_question(question)
        question_hash = self._question_hash(normalized_question)

        with self._connect() as connection:
            exact = connection.execute(
                """
                SELECT answer, sources, retrieved_chunks
                FROM response_cache
                WHERE question_hash = ?
                """,
                (question_hash,)
            ).fetchone()

            if exact:
                return {
                    "answer": exact[0],
                    "sources": json.loads(exact[1]),
                    "retrieved_chunks": json.loads(exact[2]),
                    "cache_type": "exact"
                }

            records = connection.execute(
                """
                SELECT question, answer, sources,
                       retrieved_chunks, embedding
                FROM response_cache
                """
            ).fetchall()

        if not records:
            return None

        query_embedding = np.array(
            self._create_embedding(normalized_question)
        )

        best_match = None
        best_similarity = -1

        for record in records:
            cached_embedding = np.array(json.loads(record[4]))

            denominator = (
                np.linalg.norm(query_embedding)
                * np.linalg.norm(cached_embedding)
            )

            if denominator == 0:
                continue

            similarity = float(
                np.dot(query_embedding, cached_embedding) / denominator
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = record

        if (
            best_match is not None
            and best_similarity >= self.similarity_threshold
        ):
            return {
                "answer": best_match[1],
                "sources": json.loads(best_match[2]),
                "retrieved_chunks": json.loads(best_match[3]),
                "cache_type": "semantic",
                "similarity": round(best_similarity, 4)
            }

        return None

    def set(self, question, response):
        """Save a generated response and its question embedding."""

        normalized_question = self._normalize_question(question)

        if not isinstance(response, dict) or not response.get("answer"):
            raise ValueError("A valid response with an answer is required.")

        question_hash = self._question_hash(normalized_question)
        embedding = self._create_embedding(normalized_question)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO response_cache
                (question_hash, question, answer, sources,
                 retrieved_chunks, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    question_hash,
                    normalized_question,
                    response["answer"],
                    json.dumps(response.get("sources", [])),
                    json.dumps(response.get("retrieved_chunks", [])),
                    json.dumps(embedding)
                )
            )

    def clear(self):
        """Remove all cached responses."""

        with self._connect() as connection:
            connection.execute("DELETE FROM response_cache")

    def count(self):
        """Return number of cached responses."""

        with self._connect() as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM response_cache"
            ).fetchone()

        return result[0]
