
import json

import pytest

from src.evaluation.answer_quality_evaluation import (
    load_dataset,
    create_result,
    build_judge_prompt,
    parse_judge_response,
)


def test_load_dataset():
    dataset = load_dataset()

    assert len(dataset) == 40
    assert dataset[0]["question"]
    assert dataset[0]["expected_answer"]


def test_create_result():
    dataset = load_dataset()
    result = create_result(dataset[0])

    assert result["id"] == dataset[0]["id"]
    assert result["generated_answer"] is None
    assert result["quality_score"] is None
    assert result["evaluation_stage"] == "generation_pending"
    assert result["human_review"]["reviewed"] is False


def test_build_judge_prompt():
    dataset = load_dataset()

    generated = {
        "answer": "Python uses try and except for exception handling.",
        "sources": [],
        "retrieved_chunks": []
    }

    prompt = build_judge_prompt(
        dataset[0],
        generated,
        dataset[0]["expected_answer"]
    )

    assert "QUESTION:" in prompt
    assert "GENERATED ANSWER:" in prompt
    assert "RETRIEVED EVIDENCE:" in prompt
    assert "citation_correctness" in prompt


def test_parse_valid_judge_response():
    response = {
        "relevance": 4,
        "faithfulness": 5,
        "hallucination": 5,
        "citation_correctness": 4,
        "scope_handling": 5,
        "reason": "The answer is relevant.",
        "identified_issue": "None"
    }

    result = parse_judge_response(json.dumps(response))

    assert result["relevance"] == 4
    assert result["faithfulness"] == 5


def test_parse_markdown_judge_response():
    response = """```json
    {
        "relevance": 4,
        "faithfulness": 4,
        "hallucination": 5,
        "citation_correctness": 4,
        "scope_handling": 5,
        "reason": "Good answer.",
        "identified_issue": "None"
    }
    ```"""

    result = parse_judge_response(response)

    assert result["relevance"] == 4


def test_parse_invalid_judge_score():
    response = {
        "relevance": 6,
        "faithfulness": 5,
        "hallucination": 5,
        "citation_correctness": 4,
        "scope_handling": 5
    }

    with pytest.raises(ValueError):
        parse_judge_response(json.dumps(response))


def test_parse_invalid_judge_json():
    with pytest.raises(ValueError):
        parse_judge_response("This is not valid JSON.")
