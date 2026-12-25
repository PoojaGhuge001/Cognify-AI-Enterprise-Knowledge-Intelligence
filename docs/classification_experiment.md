# Scope Classifier Experiment Report

## 1. Objective

To train and evaluate a supervised machine learning classifier that identifies whether a user question belongs to the available Python knowledge base or is outside its scope.

The experiment uses TF-IDF features and Logistic Regression, with threshold tuning to improve out-of-scope detection.

**Important:** This classifier is an experimental component and is not integrated into the production RAG query-routing pipeline.

## 2. Dataset

The labelled dataset contains 40 question examples.

| Category | Examples |
|---|---:|
| In-scope | 30 |
| Out-of-scope | 10 |
| Total | 40 |

### Dataset Split

| Split | Examples | Percentage |
|---|---:|---:|
| Training | 24 | 60% |
| Validation | 8 | 20% |
| Test | 8 | 20% |
| Total | 40 | 100% |

- Split strategy: Stratified sampling.
- Random state: 42.
- Class distribution is preserved as far as possible across splits.

## 3. Model and Configuration

The following configuration was used:

- Text vectorization: TF-IDF.
- N-gram range: Unigrams and bigrams.
- Classifier: Logistic Regression.
- Class weighting: Balanced.
- Maximum iterations: 1000.
- Selected out-of-scope decision threshold: 0.45.

The classifier uses predicted class probabilities to apply the selected decision threshold.

## 4. Baseline Results

The initial default classification threshold produced weak out-of-scope detection.

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Accuracy | 1.0000 | 0.7500 | 0.7500 |
| Macro Precision | 1.0000 | 0.3750 | 0.3750 |
| Macro Recall | 1.0000 | 0.5000 | 0.5000 |
| Macro F1 | 1.0000 | 0.4286 | 0.4286 |

The baseline model failed to identify out-of-scope examples correctly in the validation and test splits.

## 5. Threshold Tuning

The out-of-scope probability threshold was evaluated using the validation set.

A threshold of 0.45 provided the best observed F1-score among the tested configurations.

| Threshold | OOS Precision | OOS Recall | OOS F1 |
|---:|---:|---:|---:|
| 0.40 | 0.286 | 1.000 | 0.444 |
| 0.45 | 0.667 | 1.000 | 0.800 |
| 0.46 | 0.000 | 0.000 | 0.000 |
| 0.50 | 0.000 | 0.000 | 0.000 |

The selected threshold was 0.45.

Threshold selection was performed using validation data. The test set was kept separate for final evaluation.

## 6. Updated Evaluation Results

After applying the selected threshold, the model achieved the following results:

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Accuracy | 1.0000 | 0.8750 | 1.0000 |
| Macro Precision | 1.0000 | 0.8333 | 1.0000 |
| Macro Recall | 1.0000 | 0.9167 | 1.0000 |
| Macro F1 | 1.0000 | 0.8545 | 1.0000 |

The validation macro F1-score improved from 0.4286 to 0.8545.

These results indicate an improvement on the current dataset, but they should not be interpreted as evidence of production-level reliability.

## 7. Confusion Matrices

Class order: `in_scope`, `out_of_scope`.

### 7.1 Validation Set

| Actual / Predicted | In-scope | Out-of-scope |
|---|---:|---:|
| In-scope | 5 | 1 |
| Out-of-scope | 0 | 2 |

### 7.2 Test Set

| Actual / Predicted | In-scope | Out-of-scope |
|---|---:|---:|
| In-scope | 6 | 0 |
| Out-of-scope | 0 | 2 |

## 8. Error Analysis

- The validation set contains one in-scope question incorrectly classified as out-of-scope.
- Both validation out-of-scope examples were correctly detected.
- All eight test examples were correctly classified at the selected threshold.
- Threshold tuning improved out-of-scope detection on the current validation split.
- The small number of out-of-scope examples makes individual prediction errors highly influential.

## 9. Limitations

- Only 40 labelled examples are available.
- The validation and test sets each contain only two out-of-scope examples.
- The perfect test score is based on a very small sample and does not establish generalization.
- Training accuracy is 100%, so overfitting remains a concern.
- Threshold selection is sensitive to the small validation set.
- More diverse labelled examples and a larger independent test set are required.
- Further evaluation is needed before considering production integration.

## 10. Conclusion

TF-IDF with Logistic Regression provides a working experimental scope-classification baseline.

Validation threshold tuning improved the validation macro F1-score from 0.4286 to 0.8545. The held-out test split achieved 1.0000 accuracy and macro F1 at the selected threshold.

However, the small dataset and the presence of only two out-of-scope examples in the test split limit confidence in these results.

The classifier remains an experimental component and is not integrated into production answer routing. The existing retrieval relevance and abstention mechanism continues to handle unsupported and out-of-scope questions.

## 11. Future Improvements

- Collect more diverse labelled questions.
- Include additional out-of-scope knowledge domains.
- Compare additional classification algorithms.
- Evaluate on a larger independent test set.
- Revisit threshold selection as the dataset grows.
- Evaluate generalization across different question styles and topics.