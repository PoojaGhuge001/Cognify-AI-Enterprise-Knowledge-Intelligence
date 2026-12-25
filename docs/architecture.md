# Cognify AI - High-Level System Architecture

## 1. Project Overview

Cognify AI is an Enterprise Knowledge Intelligence system based on Retrieval-Augmented Generation (RAG).

The application allows users to ask questions about Python documentation and retrieve relevant information using Semantic Search, BM25 Search, or Hybrid Search. It uses retrieved document context to generate grounded answers with source citations.

The system is developed using Python, Streamlit, Sentence Transformers, ChromaDB, SQLite, and Google Gemini.

## 2. High-Level Architecture

The system consists of two major pipelines:

1. **Document Ingestion Pipeline:** Collects Python documentation, processes the text, generates chunks and embeddings, and stores them in ChromaDB.
2. **User Query Processing Pipeline:** Accepts user questions, checks the cache, retrieves relevant content, and generates answers with citations.

### Architecture Diagram

```mermaid
flowchart TB

    subgraph ING["DOCUMENT INGESTION PIPELINE"]
        A["Official Python Documentation"]
        B["Document Collection"]
        C["Text Extraction"]
        D["Text Cleaning"]
        E["Duplicate Detection"]
        F["Text Chunking"]
        G["Metadata Preservation"]
        H["Embedding Generation"]
        V[("ChromaDB Vector Store")]

        A --> B --> C --> D --> E --> F --> G --> H --> V
    end

    subgraph QUERY["USER QUERY PROCESSING PIPELINE"]
        U["User Question"]
        UI["Streamlit Interface"]
        CACHE["Exact and Semantic Cache"]
        METHOD["Search Method Selection"]
        RET["Semantic / BM25 / Hybrid Retrieval"]
        RANK["Result Ranking"]
        CTX["Retrieved Context"]
        CHECK["Context Relevance Check"]
        LLM["Google Gemini Answer Generation"]
        ANS["Answer with Source Citations"]

        U --> UI --> CACHE
        CACHE -->|"Cache Miss"| METHOD
        METHOD --> RET
        RET --> RANK --> CTX --> CHECK
        CHECK -->|"Sufficient Context"| LLM
        CHECK -->|"Insufficient Context"| ANS
        LLM --> ANS
        ANS --> UI
        CACHE -->|"Cache Hit"| ANS
    end

    V --> RET
```

## 3. Document Ingestion Pipeline

The ingestion pipeline prepares the Python documentation for retrieval.

The main processing stages are:

1. **Document Collection:** Collects official Python documentation pages.
2. **Text Extraction:** Extracts relevant textual content from the collected pages.
3. **Text Cleaning:** Removes unwanted elements and normalizes extracted text.
4. **Duplicate Detection:** Uses content-based hashing to identify duplicate documents.
5. **Text Chunking:** Divides documents into smaller overlapping chunks.
6. **Metadata Preservation:** Maintains document and source-related metadata.
7. **Embedding Generation:** Generates vector representations using the `all-MiniLM-L6-v2` Sentence Transformer model.
8. **Vector Storage:** Stores embeddings and associated metadata in the ChromaDB collection named `knowledge_base`.

The current chunking configuration uses a chunk size of 500 and an overlap of 75.

## 4. User Query Processing Pipeline

The query-processing pipeline handles user questions and generates relevant answers.

1. The user enters a question through the Streamlit interface.
2. The system checks the exact and semantic response cache.
3. If a cached response is available, it is returned.
4. If no cached response is available, the selected retrieval method is used.
5. The application supports Semantic Search, BM25 Search, and Hybrid Search.
6. Retrieved results are ranked and relevant context is prepared.
7. The system checks whether the retrieved context is sufficiently relevant.
8. If sufficient context is available, it is passed to Google Gemini for answer generation.
9. The generated answer includes source citations.
10. Successful generated responses are stored in the cache.
11. The answer and source information are displayed in the Streamlit interface.

If sufficient context is not available, the system avoids generating an unsupported answer.

## 5. Major System Components

| Component | Responsibility |
|---|---|
| Streamlit Interface | Accepts questions and displays search results and answers |
| Document Loader | Collects and extracts documentation content |
| Text Chunker | Divides documents into overlapping chunks |
| Embedding Generator | Generates vector embeddings |
| ChromaDB | Stores document embeddings and metadata |
| Semantic Search | Retrieves semantically similar content |
| BM25 Search | Retrieves keyword-relevant content |
| Hybrid Retrieval | Combines semantic and keyword retrieval |
| Answer Generator | Prepares context and generates grounded answers |
| Gemini Client | Communicates with the Google Gemini model |
| Response Cache | Stores and retrieves exact and semantic cached responses |
| Evaluation Module | Measures retrieval and answer-quality performance |
| Scope Classifier | Experimental in-scope and out-of-scope classification |

## 6. Storage Architecture

The application uses two primary storage mechanisms.

### 6.1 ChromaDB Vector Database

ChromaDB stores document chunks, their embeddings, and associated metadata.

The collection used by the application is:

`knowledge_base`

### 6.2 SQLite Response Cache

SQLite stores cached responses in:

`data/cache/response_cache.db`

The response cache supports exact and semantic query matching.

## 7. Machine Learning Component

An experimental scope classification model is developed using:

- TF-IDF feature extraction
- Logistic Regression
- Train, validation, and test data splits
- Precision, Recall, F1-score, and Confusion Matrix evaluation

The classifier is evaluated separately and is not integrated into the production query-processing pipeline.

## 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| SQLite | Response caching |
| BM25 | Keyword-based retrieval |
| Scikit-learn | Classification and evaluation |
| Google Gemini | Generative answer model |
| Pytest | Automated testing |

## 9. System Design Summary

Cognify AI follows a modular RAG architecture in which document ingestion, retrieval, answer generation, caching, and evaluation are organized into separate components.

This design supports independent testing, easier maintenance, and experimentation with different retrieval and caching strategies.

The scope classification model remains an experimental component and is kept separate from the production RAG pipeline.