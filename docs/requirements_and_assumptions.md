# Cognify AI - Requirements and Assumptions

## 1. Project Overview

**Project Name:** Cognify AI
**Project Type:** RAG-Based Knowledge Q&A System

**Objective:**

To develop an intelligent knowledge assistant that answers questions using information retrieved from a curated technical knowledge base.

The application uses Retrieval-Augmented Generation (RAG) to generate context-grounded answers with supporting source citations.

## 2. Problem Statement

Users often need to search multiple technical documents to find reliable information.

Cognify AI aims to simplify this process by allowing users to ask questions in natural language and retrieve relevant information from a centralized knowledge base.

## 3. Functional Requirements

1. Collect technical documents from publicly available sources.
2. Extract and clean document text.
3. Split documents into manageable text chunks.
4. Detect duplicate documents using content-based hashing.
5. Preserve document metadata and source URLs.
6. Generate embeddings for document chunks.
7. Store embeddings and metadata in ChromaDB.
8. Retrieve relevant information using semantic and keyword-based search.
9. Support hybrid retrieval by combining semantic and BM25 search.
10. Generate answers using retrieved context and an LLM.
11. Display supporting source citations.
12. Handle unsupported and out-of-scope questions using relevance checks.
13. Implement exact-match and semantic response caching.
14. Train and evaluate a supervised ML scope classification model as an experimental component.
15. Provide a Streamlit-based user interface.
16. Evaluate retrieval performance using Recall@K, MRR and nDCG.
17. Evaluate answer quality using an LLM-as-judge approach and independent AI-assisted review.

## 4. Non-Functional Requirements

- Modular and reusable Python code.
- Repeatable data ingestion.
- Error handling for common application and API failures.
- Reproducible experiments using documented configurations.
- Efficient memory usage suitable for the available hardware.
- Secure API key management using environment variables.
- Clear documentation and setup instructions.
- Automated testing of core functionality.

## 5. Knowledge Domain

**Current knowledge base:**
- Python Programming
- Python language concepts and official documentation.

**Intended future expansion:**
- Machine Learning
- Generative AI
- Additional technical documentation.

The current evaluation results are based on the available curated Python documentation dataset.

## 6. Technical Stack

- Python 3.10
- Streamlit - User interface
- ChromaDB - Vector database
- Sentence Transformers - Text embeddings
- BM25 - Keyword-based retrieval
- Scikit-learn - ML classification and evaluation
- Pandas and NumPy - Data processing
- PyPDF - PDF text extraction support
- BeautifulSoup - HTML content extraction
- Python-dotenv - Environment variable management
- SQLite - Response caching
- Pytest - Automated testing
- Gemini API - LLM-based answer generation

## 7. Constraints and Assumptions

- Development environment: Windows.
- Available RAM: 8 GB.
- Development editor: Visual Studio Code.
- Development time: Approximately 20 working hours (planned).
- CPU-first implementation.
- Publicly available technical documents.
- Lightweight embedding models to reduce hardware requirements.
- Hosted LLM API for answer generation.
- Internet connectivity is required for API-based answer generation.
- LLM API availability and usage quotas may affect answer generation and evaluation.

## 8. Requirement Prioritisation

### P0 - Must Have

- Document ingestion and preprocessing.
- Text chunking and duplicate detection.
- Metadata preservation.
- Embedding generation.
- Vector database integration.
- Working RAG pipeline.
- Source citations.
- Unsupported question handling.
- Basic Streamlit user interface.

### P1 - Should Have

- BM25 and dense retrieval comparison.
- Hybrid retrieval implementation.
- Training and evaluation of an ML model.
- Retrieval performance evaluation.
- Answer quality evaluation.
- Exact and semantic caching.
- Automated unit and integration testing.
- Experiment documentation.

### P2 - Nice to Have

- Advanced reranking.
- Additional embedding models.
- Advanced user interface.
- Additional knowledge domains.
- Larger evaluation datasets and broader human review.

## 9. Success Criteria

- Document ingestion can be repeated without unnecessarily duplicating existing documents.
- Relevant information can be retrieved for supported user queries.
- Generated answers are grounded in retrieved evidence.
- Source citations are displayed with answers.
- Unsupported questions are handled appropriately.
- Retrieval experiments produce measurable evaluation results.
- At least one ML model is trained and evaluated using separate data splits.
- Caching and core functionality are covered by automated tests.
- The application runs successfully.
- Documentation and demonstration are prepared.
- Known experimental limitations are clearly reported.

## 10. Risks and Mitigation

| Risk | Mitigation |
|---|---|
| Limited RAM | Use lightweight models and CPU-friendly processing. |
| Slow LLM inference | Use a suitable hosted API. |
| Poor retrieval quality | Compare chunk sizes and retrieval methods. |
| Hallucinated answers | Use evidence-based prompts and relevance checks. |
| Duplicate documents | Implement content hashing. |
| API failures | Add exception handling and retry mechanisms. |
| Limited evaluation data | Document dataset limitations and expand evaluation in future work. |
| LLM API quota limitations | Limit evaluation calls and preserve intermediate results. |

## 11. Development Timeline

**Total planned time: 20 working hours.**

1. Requirement analysis: 2 hours
2. Data collection and preprocessing: 2 hours
3. Architecture and database design: 2 hours
4. Core implementation: 7 hours
5. Model training and experiments: 3 hours
6. Testing and debugging: 2 hours
7. Documentation and demo: 2 hours

**Total: 20 hours**
