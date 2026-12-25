# Cognify AI - Low-Level Design (LLD)

## 1. Introduction

This document describes the internal design and implementation of Cognify AI, an Enterprise Knowledge Intelligence system based on Retrieval-Augmented Generation (RAG).

It explains the responsibilities of individual Python modules, their main functions, data storage, processing workflows, and interactions between components.

The project is organized into modular packages for ingestion, retrieval, generation, caching, classification, and evaluation.

## 2. Project Module Structure

The main source code is organized as follows:

```text
src/
|
|-- ingestion/
|   |-- document_loader.py
|   |-- text_chunker.py
|   |-- embedding_generator.py
|
|-- retrieval/
|   |-- semantic_search.py
|   |-- bm25_search.py
|   |-- hybrid_retrieval.py
|
|-- generation/
|   |-- answer_generator.py
|   |-- gemini_client.py
|
|-- caching/
|   |-- response_cache.py
|
|-- classification/
|   |-- scope_classifier.py
|
|-- evaluation/
    |-- evaluation_metrics.py
    |-- run_evaluation.py
    |-- chunk_size_experiment.py
    |-- cache_threshold_experiment.py
    |-- answer_quality_evaluation.py
```

The application interface is implemented through `app.py` and `app/main.py`.

## 3. Document Ingestion Module

The ingestion module collects and prepares Python documentation for retrieval.

### 3.1 document_loader.py

**Responsibility:** Collects documentation pages and prepares their textual content.

Main functions:

- `clean_text(text)`: Cleans extracted document text.
- `load_existing_hashes()`: Loads existing document hashes for duplicate detection.
- `fetch_document(url, domain, existing_hashes)`: Fetches and processes an individual documentation page.
- `collect_documents(urls, domain)`: Collects documents from the supplied URLs.

### 3.2 text_chunker.py

**Responsibility:** Divides processed documents into smaller text chunks.

Main functions:

- `create_chunks(text, chunk_size, overlap)`: Creates overlapping text chunks.
- `process_document(file_path)`: Processes an individual document.
- `process_all_documents()`: Processes the available documents.

Current chunking configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 500 |
| Chunk overlap | 75 |

### 3.3 embedding_generator.py

**Responsibility:** Generates vector embeddings for processed document chunks.

Main function:

- `generate_embeddings()`: Generates embeddings and stores the resulting document representations in ChromaDB.

Embedding model: `all-MiniLM-L6-v2`.

Vector dimension: 384.

ChromaDB collection: `knowledge_base`.

## 4. Retrieval Module

The retrieval module finds relevant document chunks for a user's question.

The application supports three retrieval methods.

### 4.1 semantic_search.py

**Main function:** `semantic_search(query)`

Uses vector embeddings and semantic similarity to retrieve relevant document chunks from ChromaDB.

### 4.2 bm25_search.py

**Main functions:**

- `tokenize(text)`: Tokenizes text for keyword-based retrieval.
- `bm25_search(query)`: Retrieves relevant documents using BM25 scoring.

### 4.3 hybrid_retrieval.py

**Main functions:**

- `tokenize(text)`: Prepares text for keyword retrieval.
- `hybrid_search(query)`: Combines semantic and keyword retrieval results.

The user can select the retrieval method through the Streamlit interface.

## 5. Answer Generation Module

The generation module prepares retrieved context and produces answers using the configured generative AI service.

### 5.1 answer_generator.py

**Main functions:**

- `get_response_cache()`: Provides access to the response cache.
- `build_context(retrieved_chunks)`: Prepares context from retrieved chunks.
- `is_relevant_context(retrieved_chunks)`: Checks whether retrieved content is sufficiently relevant.
- `generate_answer(question, retrieved_chunks, use_cache)`: Handles the answer-generation workflow.

The answer-generation workflow includes cache lookup, retrieval context preparation, relevance checking, answer generation, and caching successful responses.

If the retrieved context is insufficient, the system avoids generating an unsupported answer.

### 5.2 gemini_client.py

**Main functions:**

- `get_gemini_client()`: Initializes the Gemini client.
- `generate_text(prompt, temperature)`: Sends the prompt to the configured Gemini model and returns the generated text.

API credentials are configured through environment variables rather than being hardcoded in the source code.

## 6. Response Caching Module

### response_cache.py

**Responsibility:** Stores and retrieves previously generated responses to reduce repeated processing.

The module implements the `ResponseCache` class.

Main methods:

| Method | Responsibility |
|---|---|
| `__init__()` | Initializes the cache object and similarity threshold |
| `_connect()` | Establishes the SQLite database connection |
| `_initialize_database()` | Initializes the cache database structure |
| `_get_model()` | Loads the embedding model when required |
| `_normalize_question()` | Normalizes a question for matching |
| `_question_hash()` | Generates a hash for exact query matching |
| `_create_embedding()` | Creates an embedding for a question |
| `get(question)` | Retrieves an exact or semantically matching cached response |
| `set(question, response)` | Stores a question and its response |
| `clear()` | Clears stored cache entries |
| `count()` | Returns the number of cache entries |

Storage location:

`data/cache/response_cache.db`

The cache supports:

1. Exact matching using normalized question hashes.
2. Semantic matching using question embeddings and a similarity threshold.

The production semantic cache threshold is 0.85.

## 7. Experimental Classification Module

### scope_classifier.py

**Responsibility:** Builds and evaluates a supervised model for distinguishing in-scope and out-of-scope questions.

Main functions:

- `load_dataset()`: Loads the labelled classification dataset.
- `split_dataset(questions, labels)`: Splits the data into training, validation, and testing sets.
- `build_classifier()`: Builds the TF-IDF and Logistic Regression classification pipeline.
- `evaluate_classifier(model, X, y, split_name, threshold)`: Evaluates model performance.
- `main()`: Runs the classification experiment.

Evaluation metrics include accuracy, precision, recall, F1-score, and confusion matrix.

The classifier is an experimental component and is not integrated into the production RAG query-processing workflow.

## 8. Evaluation Module

The evaluation package measures retrieval performance and supports experiments.

### 8.1 evaluation_metrics.py

Main functions:

- `normalize_url(url)`: Normalizes source URLs.
- `unique_source_results(retrieved_results)`: Removes duplicate source results.
- `recall_at_k(retrieved_results, relevant_sources, k)`: Calculates Recall@k.
- `reciprocal_rank(retrieved_results, relevant_sources)`: Calculates reciprocal rank.
- `ndcg_at_k(retrieved_results, relevant_sources, k)`: Calculates normalized discounted cumulative gain.
- `evaluate_retrieval(test_queries, search_function, k)`: Evaluates a retrieval method over test queries.

### 8.2 run_evaluation.py

Runs the retrieval evaluation workflow using the test-query dataset and the available retrieval methods.

Main functions:

- `load_test_queries()`
- `run_quietly(search_function)`
- `main()`
- `wrapper(query)`

### 8.3 chunk_size_experiment.py

Evaluates retrieval performance using different chunk sizes and overlap configurations.

Main functions:

- `tokenize(text)`
- `load_documents()`
- `build_chunks(documents, size, overlap)`
- `semantic_search(query, chunks, embeddings, model)`
- `bm25_search(query, chunks, bm25)`
- `hybrid_search(query, chunks, embeddings, model, bm25)`
- `main()`

### 8.4 cache_threshold_experiment.py

Evaluates different semantic cache similarity thresholds using a predefined dataset.

Main functions:

- `load_dataset()`
- `calculate_metrics(pairs, similarities, threshold)`
- `run_experiment()`

The experiment measures classification-style cache matching metrics, including precision, recall, F1-score, accuracy, and false-positive behaviour.

### 8.5 answer_quality_evaluation.py

Evaluates generated answers using an LLM-as-a-judge workflow.

Main functions:

- `load_dataset()`
- `load_existing_results()`
- `create_result(example)`
- `build_judge_prompt(example, generated, expected)`
- `parse_judge_response(response)`
- `is_quota_error(error)`
- `save_results(results)`
- `evaluate_example(example, result, all_results)`
- `main()`

The evaluation considers relevance, faithfulness, hallucination, citation correctness, and scope handling.

Human review fields are available in the evaluation results for recording manual assessments.

## 9. Application Interface

The application interface is implemented using Streamlit.

### app.py

Contains application-level interface support, including:

- `clear_search_state()`: Clears the search-related session state.

### app/main.py

Contains the main Streamlit application interface and its top-level UI workflow.

The interface allows users to:

- Enter a question.
- Select a retrieval method.
- View retrieved document results.
- View generated answers and source information.
- Interact with the available search and answer-generation features.

## 10. Data Storage Design

The application uses the following storage components:

| Storage | Purpose |
|---|---|
| ChromaDB | Stores document embeddings, chunks, and metadata |
| SQLite | Stores cached questions and responses |
| JSON datasets | Store evaluation queries, labelled examples, and experiment data |
| Processed document files | Store prepared document chunks and related information |

Important project paths:

- `data/raw/`: Collected documentation.
- `data/processed/`: Processed document data.
- `data/evaluation/`: Evaluation datasets and results.
- `data/chroma_db/`: Persistent vector database.
- `data/cache/`: SQLite response cache.

## 11. Internal Data Flow

The internal processing sequence is:

1. Documentation is collected and cleaned.
2. Duplicate documents are identified.
3. Documents are divided into overlapping chunks.
4. Chunk embeddings and metadata are stored in ChromaDB.
5. The user submits a question through Streamlit.
6. The response cache is checked.
7. If no cache hit occurs, the selected retrieval method searches the knowledge base.
8. Retrieved chunks are ranked and checked for relevance.
9. Relevant context is passed to the answer-generation module.
10. Gemini generates an answer using the supplied context.
11. The successful response is cached and displayed with source information.

## 12. Error Handling and Testing

The project includes automated tests using Pytest.

The test suite covers major areas such as:

- Evaluation metrics.
- Answer-quality evaluation utilities.
- Response caching.
- Cache integration.
- Semantic cache threshold experiments.
- Scope classification.
- Gemini client behaviour.

The latest recorded test run completed with 34 passing tests.

## 13. Design Limitations

- The current knowledge base is focused on official Python documentation.
- Retrieval experiments use a limited set of test queries and source documents.
- The scope classifier is evaluated separately and is not part of production routing.
- Answer-quality evaluation has a limited completed pilot, and genuine human review remains pending.
- Generated answer quality depends on the retrieved evidence and availability of the configured Gemini service.

## 14. Conclusion

The low-level design follows a modular structure that separates document ingestion, retrieval, answer generation, caching, classification, and evaluation.

This separation supports independent testing and experimentation while keeping the production RAG workflow distinct from experimental machine learning components.