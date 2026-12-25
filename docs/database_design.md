# Cognify AI - Database Design



## 1. Database Overview



Cognify AI uses a hybrid storage architecture consisting of:



- **ChromaDB:** Stores document embeddings, text chunks, and metadata for semantic retrieval.

- **SQLite:** Stores generated response cache records for exact and semantic cache lookup.

- **JSON files:** Store raw documents, processed chunks, and experiment datasets/results.



## 2. ChromaDB Design



**Collection Name:** `knowledge_base`



**Purpose:** Store document chunks, embeddings, and metadata for semantic retrieval.



| Field | Description |

|---|---|

| id | Unique chunk identifier |

| document_id | Original document identifier |

| content | Text content of the chunk |

| embedding | Sentence Transformer vector |

| domain | Document domain |

| source | Original document source |

| page | Page number, if available |

| chunk_index | Position of the chunk |



**Embedding Model:** `all-MiniLM-L6-v2`



**Distance Metric:** Cosine similarity.



## 3. SQLite Database Design



**Database File:** `data/cache/response_cache.db`



**Table:** `response_cache`



| Column | Type | Description |

|---|---|---|

| cache_id | INTEGER | Auto-increment primary key |

| question_hash | TEXT | Unique SHA-256 hash of normalized question |

| question | TEXT | Normalized user question |

| answer | TEXT | Generated answer |

| sources | TEXT | JSON-serialized source information |

| retrieved_chunks | TEXT | JSON-serialized retrieved chunks |

| embedding | TEXT | JSON-serialized question embedding |

| created_at | TIMESTAMP | Cache creation timestamp |



### Cache Operations



- Exact matching uses normalized questions and SHA-256 hashes.

- Semantic matching compares normalized question embeddings using cosine similarity.

- Default semantic similarity threshold is 0.85.

- Cache supports lookup, insertion, clearing, and record counting.

- Abstained responses are not cached.



## 4. Relationships and Data Flow



- One document can contain multiple chunks.

- Each chunk belongs to one source document.

- Each chunk has an associated embedding.

- Each cached response stores its question, answer, sources, retrieved chunks, and embedding.

- The cache is independent of the ChromaDB vector collection.



## 5. Duplicate Detection



A SHA-256 content hash is generated for each document during ingestion.



Identical document content is detected to prevent duplicate ingestion.



## 6. Data Persistence



- ChromaDB uses persistent local storage under `data/chroma_db/`.

- SQLite cache is stored under `data/cache/`.

- Raw and processed document data are stored as JSON files.

- Experiment datasets and results are stored under `data/evaluation/`.



Generated databases and temporary cache files are excluded from Git.



## 7. Design Considerations



- Unique document and chunk identifiers.

- Metadata preservation.

- Duplicate prevention.

- Persistent vector storage.

- Exact and semantic response caching.

- JSON serialization for cached sources and retrieved chunks.

- Separation of retrieval storage and response caching.

- Efficient retrieval and maintainability.



## 8. Scope and Limitations



The current implementation uses ChromaDB and SQLite response caching. A separate SQLite `documents` metadata table is not implemented in the current version.
