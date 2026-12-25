
import pytest

from src.evaluation.cache_threshold_experiment import calculate_metrics


def test_perfect_predictions():
    pairs = [
        {"should_hit": True},
        {"should_hit": True},
        {"should_hit": False},
        {"should_hit": False},
    ]

    result = calculate_metrics(pairs, [0.9, 0.8, 0.2, 0.1], 0.7)

    assert result["true_positive"] == 2
    assert result["false_positive"] == 0
    assert result["true_negative"] == 2
    assert result["false_negative"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["accuracy"] == 1.0


def test_false_positive():
    pairs = [
        {"should_hit": False},
        {"should_hit": True},
    ]

    result = calculate_metrics(pairs, [0.9, 0.8], 0.7)

    assert result["false_positive"] == 1
    assert result["true_positive"] == 1
    assert result["false_hit_rate"] == 1.0
    assert result["precision"] == 0.5


def test_false_negative():
    pairs = [
        {"should_hit": True},
        {"should_hit": False},
    ]

    result = calculate_metrics(pairs, [0.5, 0.1], 0.7)

    assert result["false_negative"] == 1
    assert result["true_negative"] == 1
    assert result["recall"] == 0.0
    assert result["accuracy"] == 0.5


def test_zero_predicted_cache_hits():
    pairs = [
        {"should_hit": True},
        {"should_hit": False},
    ]

    result = calculate_metrics(pairs, [0.2, 0.1], 0.7)

    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1_score"] == 0
    assert result["cache_hit_rate"] == 0


def test_empty_dataset():
    result = calculate_metrics([], [], 0.7)

    assert result["accuracy"] == 0
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1_score"] == 0
