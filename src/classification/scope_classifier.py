
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation"
    / "answer_quality_dataset.json"
)

MODEL_PATH = (
    PROJECT_ROOT / "data" / "evaluation"
    / "scope_classifier.joblib"
)

RESULT_PATH = (
    PROJECT_ROOT / "data" / "evaluation"
    / "scope_classifier_results.json"
)

RANDOM_STATE = 42


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    questions = [item["question"] for item in records]
    labels = [item["scope"] for item in records]

    return questions, labels


def split_dataset(questions, labels):
    # 60% training and 40% temporary data.
    X_train, X_temp, y_train, y_temp = train_test_split(
        questions,
        labels,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    # Divide temporary data equally into validation and test.
    X_validation, X_test, y_validation, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=y_temp
        )
    )

    return (
        X_train, X_validation, X_test,
        y_train, y_validation, y_test
    )


def build_classifier():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])



def evaluate_classifier(model, X, y, split_name, threshold=0.45):
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    oos_index = classes.index("out_of_scope")

    predictions = [
        "out_of_scope" if probability[oos_index] >= threshold
        else "in_scope"
        for probability in probabilities
    ]

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    misclassified = []

    for question, actual, predicted in zip(X, y, predictions):
        if actual != predicted:
            misclassified.append({
                "question": question,
                "actual": actual,
                "predicted": predicted
            })

    return {
        "split": split_name,
        "samples": len(y),
        "decision_threshold": threshold,
        "accuracy": round(accuracy_score(y, predictions), 4),
        "macro_precision": round(precision, 4),
        "macro_recall": round(recall, 4),
        "macro_f1": round(f1, 4),
        "classification_report": classification_report(
            y,
            predictions,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=["in_scope", "out_of_scope"]
        ).tolist(),
        "misclassified_examples": misclassified
    }



def main():
    questions, labels = load_dataset()

    (
        X_train, X_validation, X_test,
        y_train, y_validation, y_test
    ) = split_dataset(questions, labels)

    print("=" * 55)
    print("COGNIFY AI - SCOPE CLASSIFIER")
    print("=" * 55)

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))
    print("Testing samples:", len(X_test))

    model = build_classifier()

    # Train only on training data.
    model.fit(X_train, y_train)

    train_results = evaluate_classifier(
        model, X_train, y_train, "train"
    )

    validation_results = evaluate_classifier(
        model, X_validation, y_validation, "validation"
    )

    test_results = evaluate_classifier(
        model, X_test, y_test, "test"
    )

    joblib.dump(model, MODEL_PATH)

    results = {
        "model": "TF-IDF + Logistic Regression",
        "dataset_size": len(questions),
        "class_distribution": {
            label: labels.count(label)
            for label in sorted(set(labels))
        },
        "split_ratio": "60/20/20",
        "random_state": RANDOM_STATE,
        "decision_threshold": 0.45,
        "results": [
            train_results,
            validation_results,
            test_results
        ],
        "test_confusion_matrix_labels": [
            "in_scope",
            "out_of_scope"
        ],
        "limitations": (
            "Small labelled dataset. Test metrics are preliminary "
            "and should not be treated as production performance."
        )
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    for result in results["results"]:
        print(f"\n{result['split'].upper()} RESULTS")
        print("Accuracy:", result["accuracy"])
        print("Macro Precision:", result["macro_precision"])
        print("Macro Recall:", result["macro_recall"])
        print("Macro F1:", result["macro_f1"])
        print("Confusion Matrix:")
        print(result["confusion_matrix"])

    print("\nMODEL SAVED:", MODEL_PATH)
    print("RESULTS SAVED:", RESULT_PATH)


if __name__ == "__main__":
    main()
