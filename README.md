# Cognify AI — Enterprise Knowledge Intelligence

## 1. Project Overview

Cognify AI is a Python-based Retrieval-Augmented Generation (RAG) system designed to retrieve relevant information from Python documentation and generate context-aware answers.

It combines Semantic Search, BM25 Keyword Search, Hybrid Retrieval, vector embeddings, ChromaDB, and Gemini-powered answer generation.

The system also includes retrieval evaluation, response caching, an experimental scope classifier, and answer-quality evaluation utilities.

## 2. Technologies Used

- Programming Language: Python 3.10
- Frontend: Streamlit
- Embedding Model: Sentence Transformers (`all-MiniLM-L6-v2`)
- Vector Database: ChromaDB
- Keyword Retrieval: BM25 (`rank_bm25`)
- Ranking Technique: Reciprocal Rank Fusion (RRF)
- Generative AI: Google Gemini API
- Classification: TF-IDF and Logistic Regression
- Caching: SQLite and semantic similarity
- Evaluation: Recall@5, MRR, nDCG@5
- Testing: Pytest

## 3. System Architecture

The system follows this workflow:

1. Collect Python documentation from official sources.
2. Clean, preprocess, and deduplicate documents.
3. Split documents into overlapping text chunks.
4. Generate embeddings using Sentence Transformers.
5. Store document embeddings in ChromaDB.
6. Check the response cache for an existing answer.
7. If no cache hit is found, retrieve relevant chunks using Semantic Search, BM25, or Hybrid Search.
8. Generate an answer using Gemini with retrieved context.
9. Display the answer and source citations through Streamlit.
10. Evaluate retrieval performance and run supporting experiments.

## 4. Retrieval Methods

### Semantic Search

Uses sentence embeddings and vector similarity to retrieve semantically relevant document chunks.

### BM25 Search

Uses keyword-based ranking to identify documents relevant to the query.

### Hybrid Search

Combines semantic and keyword retrieval using Reciprocal Rank Fusion (RRF).

## 5. RAG Answer Generation

The answer generation module uses Google Gemini to generate answers based on retrieved documentation.

Features include:

- Context-based answer generation.
- Source citation support.
- Relevance checking before generation.
- Abstention when relevant context is unavailable.
- Response caching to reduce repeated generation requests.

A valid Gemini API key is required for live answer generation.

## 6. Dataset

The knowledge base contains Python documentation covering:

- Errors and Exceptions
- Data Structures
- More Control Flow Tools
- An Informal Introduction to Python

The raw dataset contains five JSON document files representing four unique source pages.

The retrieval evaluation dataset contains 15 queries with manually specified relevant source URLs.

The answer-quality reference dataset contains 40 labelled examples:
- 30 in-scope examples.
- 10 out-of-scope examples.

## 7. Retrieval Evaluation

The retrieval methods were evaluated using Recall@5, Mean Reciprocal Rank (MRR), and nDCG@5.

| Retrieval Method | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| Semantic Search | 1.0000 | 0.9667 | 0.9754 |
| BM25 Search | 0.9333 | 0.8333 | 0.8595 |
| Hybrid Search | 1.0000 | 0.9667 | 0.9754 |

These results are preliminary because the evaluation dataset contains only 15 queries and the corpus contains four unique source pages.

## 8. Chunk-Size Experiment

Three chunk configurations were compared:

| Configuration | Chunk Size | Overlap | Total Chunks |
|---|---:|---:|---:|
| Small | 300 | 50 | 88 |
| Current | 500 | 75 | 53 |
| Large | 700 | 100 | 40 |

Hybrid retrieval achieved the same best Recall@5, MRR, and nDCG@5 with both 500/75 and 700/100 configurations.

The existing 500-word chunk size and 75-word overlap were retained because the larger configuration did not demonstrate a measurable retrieval improvement.

Detailed results are available in `docs/chunk_size_experiment.md`.

## 9. Scope Classification Experiment

An experimental scope classifier was implemented using:

- TF-IDF feature extraction.
- Logistic Regression.
- Stratified 60/20/20 train, validation, and test split.
- Accuracy, precision, recall, F1-score, and confusion matrix evaluation.

The dataset contains 40 examples, which is too small for reliable generalization.

The validation-based decision threshold of 0.45 improved the validation macro F1-score to 0.8545. The test split achieved an F1-score of 1.0000. However, the test split contains only two out-of-scope examples, so this result does not establish reliable generalization.

The classifier remains experimental and is not integrated into production query routing.

Detailed results and error analysis are available in `docs/classification_experiment.md`.

## 10. Response Caching

The response cache uses SQLite and supports:

- Exact-match caching using normalized questions.
- Semantic caching using sentence embeddings.
- Configurable semantic similarity threshold.
- Cache lookup, storage, clearing, and counting.

The default semantic similarity threshold is 0.85.

### Semantic Cache Threshold Experiment

Nine thresholds from 0.65 to 0.95 were compared using 30 manually curated question pairs (15 similar-intent and 15 different-intent pairs).

The best observed threshold was 0.72, achieving an F1-score of 0.9655 and accuracy of 0.9667, with zero false hits on this dataset. This is a preliminary result, not a production guarantee. The production threshold remains 0.85 pending broader validation.

Detailed results are available in `docs/cache_threshold_experiment.md`.

## 11. Answer-Quality Evaluation

The project includes an answer-quality evaluation framework with 40 reference examples.

The evaluation framework supports:

- Answer relevance.
- Faithfulness to retrieved context.
- Hallucination assessment.
- Citation correctness.
- Scope handling.
- LLM-as-a-judge scoring.
- Human review fields and worst-example analysis.

The framework supports resumable evaluation and incremental result saving.

A pilot evaluation was completed on 3 examples using the LLM judge. An independent AI-assisted review was also conducted, with 91.7% exact agreement across the evaluated ratings.

This is a preliminary pilot, not a full evaluation of all 40 examples. The independent review is not human evaluation; genuine human review remains pending.

Detailed pilot results, agreement analysis, limitations, and error analysis are available in `docs/answer_quality_evaluation.md`.

## 12. Application Interface

The Streamlit application provides:

- Question input.
- Retrieval method selection.
- Search functionality.
- Retrieved document titles and source links.
- Retrieval scores and document content.
- Duplicate source filtering.
- RAG answer generation where Gemini API access is available.

## 13. Project Setup

### Step 1: Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep `.env` private. Do not upload the real API key to GitHub.

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 14. Run Evaluation and Experiments

Run retrieval evaluation:

```bash
python -m src.evaluation.run_evaluation
```

Run chunk-size experiment:

```bash
python -m src.evaluation.chunk_size_experiment
```

Run scope classifier experiment:

```bash
python -m src.classification.scope_classifier
```

Run answer-quality evaluation when Gemini API quota is available:

```bash
python -m src.evaluation.answer_quality_evaluation --limit 3
```

## 15. Run Automated Tests

Execute:

```bash
python -m pytest -v
```

The current automated test suite contains 34 passing tests covering:

- Answer-quality evaluation utilities.
- Cache integration.
- Exact and semantic caching.
- Retrieval evaluation metrics.
- Duplicate document handling.
- Empty relevant-source inputs.
- Scope classifier training and evaluation.
- Semantic cache threshold experiment.

## 16. Limitations and Future Improvements

- Expand the knowledge base with more diverse documentation.
- Increase the size of retrieval and answer-quality evaluation datasets.
- Improve out-of-scope classification using a larger balanced dataset.
- Extend LLM-as-a-judge evaluation to the remaining reference examples and complete genuine human review.
- Validate the experimental semantic cache threshold on a larger and more representative dataset.
- Improve retrieval efficiency by reusing loaded models and indexes.
- Support additional enterprise document formats.
- Conduct broader evaluation before production deployment.

## 17. Conclusion

Cognify AI demonstrates an end-to-end knowledge retrieval and RAG workflow combining semantic retrieval, keyword search, hybrid ranking, LLM-based answer generation, and response caching.

The project also includes comparative retrieval experiments, an experimental scope classifier, answer-quality evaluation utilities, and automated tests.

The current implementation is a prototype evaluated on a limited Python documentation dataset. Further testing on larger and more diverse datasets is required before production deployment.
