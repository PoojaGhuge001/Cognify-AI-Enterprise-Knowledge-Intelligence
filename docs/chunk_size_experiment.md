# Chunk Size Experiment Report

## 1. Objective

To evaluate the impact of different word-based chunk sizes and overlap values on retrieval performance in the Cognify AI Enterprise Knowledge Intelligence system.

The experiment compares three chunking configurations using semantic, BM25 and hybrid retrieval methods.

## 2. Experimental Configurations

Three configurations were evaluated:

| Configuration | Chunk Size | Overlap |
|---|---:|---:|
| Small | 300 words | 50 words |
| Current | 500 words | 75 words |
| Large | 700 words | 100 words |

**Embedding Model:** `all-MiniLM-L6-v2`

## 3. Dataset and Methodology

- Source data: 5 Python documentation JSON files.
- Evaluation queries: 15.
- Retrieval methods: Semantic, BM25 and Hybrid.
- Evaluation metrics: Recall@5, Mean Reciprocal Rank (MRR) and nDCG@5.
- Chunking strategy: Word-based overlapping chunks.
- All configurations used the same evaluation queries and relevance labels.
- Embeddings and BM25 indexes were generated in memory for the experiment.
- Existing production chunks and the ChromaDB collection were not modified.
- The experiment used the same embedding model and retrieval evaluation methodology across configurations.

## 4. Results

### 4.1 Chunk Statistics

| Configuration | Total Chunks | Average Words |
|---|---:|---:|
| 300 / 50 | 88 | 296.02 |
| 500 / 75 | 53 | 481.13 |
| 700 / 100 | 40 | 635.00 |

### 4.2 Semantic Search

| Configuration | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| 300 / 50 | 1.0000 | 0.9667 | 0.9754 |
| 500 / 75 | 1.0000 | 0.9667 | 0.9754 |
| 700 / 100 | 1.0000 | 0.9667 | 0.9754 |

### 4.3 BM25 Search

| Configuration | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| 300 / 50 | 0.9333 | 0.8333 | 0.8595 |
| 500 / 75 | 0.9333 | 0.8333 | 0.8595 |
| 700 / 100 | 0.9333 | 0.9000 | 0.9087 |

### 4.4 Hybrid Search

| Configuration | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| 300 / 50 | 1.0000 | 0.9333 | 0.9508 |
| 500 / 75 | 1.0000 | 0.9667 | 0.9754 |
| 700 / 100 | 1.0000 | 0.9667 | 0.9754 |

## 5. Observations

1. Semantic search achieved identical results across all three configurations.
2. BM25 achieved its highest MRR and nDCG with the 700-word configuration.
3. Hybrid retrieval achieved the same best performance with both 500-word and 700-word configurations.
4. The 700-word configuration generated the fewest chunks.
5. The 300-word configuration generated more chunks without improving semantic retrieval performance.
6. The 500-word configuration provided the same hybrid retrieval performance as the 700-word configuration while maintaining a moderate chunk size.

## 6. Conclusion and Decision

The existing configuration of 500 words with 75-word overlap is retained for production.

The 700-word configuration achieved identical Hybrid retrieval metrics but did not demonstrate a measurable improvement over the existing configuration.

The 500 / 75 configuration provides a reasonable balance between chunk granularity, number of chunks and retrieval performance on the available evaluation dataset.

Therefore, changing the production chunking strategy is not justified by the current experiment.

## 7. Limitations

- The evaluation dataset contains only 15 queries.
- The source corpus consists of 5 Python documentation JSON files.
- The corpus and evaluation set are relatively small.
- Results may differ on larger and more diverse datasets.
- No statistical significance testing was performed.
- The experiment evaluates retrieval performance, not final generated-answer quality.
- Results should be treated as preliminary rather than evidence of general performance.

Further evaluation with a larger and more diverse dataset is recommended before making production-wide chunking decisions.