# Semantic Cache Threshold Experiment

## 1. Objective

The objective of this experiment is to evaluate different cosine similarity thresholds for semantic response caching and identify a suitable candidate threshold.

The experiment measures the trade-off between reusing relevant cached responses and avoiding incorrect cache hits.

## 2. Experimental Setup

- Embedding model: `all-MiniLM-L6-v2`
- Embedding dimension: 384
- Similarity metric: Cosine similarity
- Dataset: 30 manually curated question pairs
- Similar-intent pairs: 15
- Different-intent pairs: 15
- Thresholds tested: 0.65, 0.68, 0.70, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95

The dataset contains paraphrased questions and hard-negative examples. Hard negatives cover similar Python topics but require different answers.

The experiment computes embeddings and cosine similarities in memory. It does not modify the production SQLite cache database.

## 3. Evaluation Metrics

- **Precision:** Proportion of predicted cache hits that are correct.
- **Recall:** Proportion of genuinely reusable responses successfully identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Accuracy:** Overall proportion of correct predictions.
- **False Hit Rate:** Proportion of different-intent pairs incorrectly accepted as cache hits.
- **Cache Hit Rate:** Proportion of all evaluated pairs predicted as cache hits.

## 4. Experimental Results

| Threshold | Precision | Recall | F1-score | Accuracy | False Hit Rate | Cache Hit Rate |
|---|---:|---:|---:|---:|---:|---:|
| 0.65 | 0.7500 | 1.0000 | 0.8571 | 0.8333 | 0.3333 | 0.6667 |
| 0.68 | 0.7895 | 1.0000 | 0.8824 | 0.8667 | 0.2667 | 0.6333 |
| 0.70 | 0.8750 | 0.9333 | 0.9032 | 0.9000 | 0.1333 | 0.5333 |
| 0.72 | 1.0000 | 0.9333 | 0.9655 | 0.9667 | 0.0000 | 0.4667 |
| 0.75 | 1.0000 | 0.8667 | 0.9286 | 0.9333 | 0.0000 | 0.4333 |
| 0.80 | 1.0000 | 0.8000 | 0.8889 | 0.9000 | 0.0000 | 0.4000 |
| 0.85 | 1.0000 | 0.5333 | 0.6957 | 0.7667 | 0.0000 | 0.2667 |
| 0.90 | 1.0000 | 0.3333 | 0.5000 | 0.6667 | 0.0000 | 0.1667 |
| 0.95 | 1.0000 | 0.1333 | 0.2353 | 0.5667 | 0.0000 | 0.0667 |

## 5. Best Observed Result

The threshold of 0.72 achieved the highest observed F1-score and accuracy among the tested configurations.

### Confusion Matrix

| Metric | Count |
|---|---:|
| True Positives | 14 |
| False Positives | 0 |
| True Negatives | 15 |
| False Negatives | 1 |

At this threshold:

- 14 of the 15 similar-intent pairs were correctly identified.
- All 15 different-intent pairs were correctly rejected.
- One genuinely reusable pair was missed.
- No incorrect cache hit occurred in this small evaluation dataset.

## 6. Observations

1. Lower thresholds improve recall but can increase false cache hits.
2. Higher thresholds reduce false hits but miss more reusable responses.
3. The 0.72 threshold provided the best observed balance on this dataset.
4. Same-topic questions can have different answer requirements, so topic similarity alone is insufficient to guarantee response reusability.
5. A high similarity score does not guarantee that two questions can safely share the same cached answer.
6. The production threshold of 0.85 is more conservative than the best-performing experimental threshold.

## 7. Production Configuration and Decision

The production semantic cache currently uses a cosine similarity threshold of 0.85.

Although 0.72 achieved better results on the curated experiment dataset, the production threshold has not been changed.

The 0.72 value is considered an experimental candidate rather than a validated production setting.

A threshold change should only be considered after testing on a larger and more representative dataset.

## 8. Limitations

- The dataset contains only 30 manually curated question pairs.
- The dataset is not a large or statistically representative production benchmark.
- The labels represent manually judged answer reusability.
- The results depend on the selected embedding model and question wording.
- Real-world questions may contain ambiguity, context and multiple intents.
- The experiment does not establish a production-safe threshold.
- No statistical significance testing was performed.

## 9. Conclusion

The threshold of 0.72 is the best-performing candidate among the tested values on this preliminary dataset, achieving an F1-score of 0.9655 and accuracy of 0.9667.

However, the existing production cache threshold of 0.85 is retained until broader evaluation confirms that changing it is safe.

Further evaluation should include a larger, independently reviewed dataset and real-world cache-hit monitoring.