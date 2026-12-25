# Cognify AI - Experiment Summary Report

## 1. Project Overview

Cognify AI is a Python-based Retrieval-Augmented Generation (RAG) prototype built on Python documentation. It combines semantic retrieval, BM25 keyword search, hybrid ranking, Gemini-based answer generation and response caching.

## 2. Retrieval Evaluation

The retrieval system was evaluated on 15 queries using four unique source pages.

| Method | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| Semantic Search | 1.0000 | 0.9667 | 0.9754 |
| BM25 Search | 0.9333 | 0.8333 | 0.8595 |
| Hybrid Search | 1.0000 | 0.9667 | 0.9754 |

Semantic and Hybrid Search achieved the strongest observed retrieval performance.

## 3. Chunk-Size Experiment

Three configurations were compared: 300/50, 500/75 and 700/100 (chunk size/overlap).

- 300/50: 88 chunks.
- 500/75: 53 chunks.
- 700/100: 40 chunks.

The 500/75 configuration was retained because 700/100 did not improve Hybrid Search metrics, while 300/50 produced lower Hybrid MRR and more chunks.

## 4. Scope Classifier Experiment

A TF-IDF and Logistic Regression classifier was trained using a stratified 60/20/20 split on 40 labelled examples.

- Decision threshold: 0.45
- Validation accuracy: 0.8750
- Validation macro F1-score: 0.8545
- Test accuracy: 1.0000
- Test F1-score: 1.0000

The test set contained only eight examples, including two out-of-scope examples. Therefore, these results are preliminary and do not establish reliable generalization. The classifier is experimental and is not integrated into production query routing.

## 5. Semantic Cache Threshold Experiment

Thirty manually curated question pairs (15 similar-intent and 15 different-intent pairs) were used to compare nine cosine similarity thresholds.

- Best observed threshold: 0.72
- Precision: 1.0000
- Recall: 0.9333
- F1-score: 0.9655
- Accuracy: 0.9667
- False positives: 0

The production threshold remains 0.85 because the experiment dataset is small and does not establish a production-safe threshold.

## 6. Answer-Quality Evaluation

The reference dataset contains 40 labelled examples (30 in-scope and 10 out-of-scope). A pilot evaluation was completed on three examples.

- LLM-as-a-judge average quality score: 4.25/5
- Independent AI-assisted review average: 4.17/5
- Exact agreement: 11/12 ratings (91.7%)
- Genuine human evaluation: Pending

The main observed issue was technically relevant information that was not fully supported by retrieved context or citations.

## 7. Error Analysis and Improvements

The pilot identified evidence-grounding and citation-support weaknesses. Future improvements include retrieving more complete context, ensuring claims are supported by retrieved evidence, expanding evaluation coverage and conducting genuine human review.

## 8. Overall Conclusion and Limitations

The experiments demonstrate a working RAG pipeline with comparative retrieval evaluation, classifier training, semantic caching and automated tests.

The current system is a prototype evaluated on small datasets. The answer-quality evaluation covers only three pilot examples, and the classifier and cache-threshold findings require broader validation before production use.

Further work should include a larger evaluation dataset, genuine human assessment, additional error analysis and broader end-to-end testing.