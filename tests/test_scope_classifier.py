
from src.classification.scope_classifier import (
    split_dataset,
    build_classifier,
    evaluate_classifier,
)


def sample_dataset():
    questions = [
        f"How to use Python feature number {i}?"
        for i in range(30)
    ]
    labels = (
        ["in_scope"] * 20
        + ["out_of_scope"] * 10
    )
    return questions, labels


def test_dataset_split_ratio():
    questions, labels = sample_dataset()

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_dataset(questions, labels)
    )

    assert len(X_train) == 18
    assert len(X_val) == 6
    assert len(X_test) == 6

    assert len(set(X_train + X_val + X_test)) == 30


def test_dataset_split_preserves_classes():
    questions, labels = sample_dataset()

    result = split_dataset(questions, labels)

    for split_labels in result[3:]:
        assert "in_scope" in split_labels
        assert "out_of_scope" in split_labels


def test_classifier_pipeline_structure():
    model = build_classifier()

    assert "tfidf" in model.named_steps
    assert "classifier" in model.named_steps


def test_classifier_training_and_prediction():
    questions = [
        "How to use Python functions?",
        "Explain Python lists",
        "How do Python dictionaries work?",
        "What is Python exception handling?",
        "Who won the football world cup?",
        "What is the weather in London?",
        "Tell me about world history",
        "Who is the president of France?",
    ]

    labels = [
        "in_scope",
        "in_scope",
        "in_scope",
        "in_scope",
        "out_of_scope",
        "out_of_scope",
        "out_of_scope",
        "out_of_scope",
    ]

    model = build_classifier()
    model.fit(questions, labels)

    predictions = model.predict([
        "How do Python functions work?",
        "Who won the football match?",
    ])

    assert len(predictions) == 2
    assert set(predictions).issubset(
        {"in_scope", "out_of_scope"}
    )


def test_evaluation_metrics_structure():
    questions = [
        "How to use Python functions?",
        "Explain Python lists",
        "Who won the football match?",
        "What is the weather today?",
    ]

    labels = [
        "in_scope",
        "in_scope",
        "out_of_scope",
        "out_of_scope",
    ]

    model = build_classifier()
    model.fit(questions, labels)

    result = evaluate_classifier(
        model,
        questions,
        labels,
        "test",
    )

    assert result["split"] == "test"
    assert result["samples"] == 4
    assert 0 <= result["accuracy"] <= 1
    assert "macro_precision" in result
    assert "macro_recall" in result
    assert "macro_f1" in result
    assert len(result["confusion_matrix"]) == 2
    assert "misclassified_examples" in result
