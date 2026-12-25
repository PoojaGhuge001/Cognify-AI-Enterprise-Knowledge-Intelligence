
import argparse
import json
import re
from pathlib import Path

from src.generation.answer_generator import generate_answer
from src.generation.gemini_client import generate_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "answer_quality_dataset.json"
RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "answer_quality_results.json"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def load_existing_results():
    if not RESULTS_PATH.exists():
        return {}

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return {
        str(item["id"]): item
        for item in data.get("results", [])
    }


def create_result(example):
    return {
        "id": example["id"],
        "question": example["question"],
        "scope": example["scope"],
        "expected_behavior": example["expected_behavior"],
        "expected_answer": example["expected_answer"],
        "generated_answer": None,
        "retrieved_chunks": [],
        "sources": [],
        "judge_scores": None,
        "quality_score": None,
        "judge_reason": None,
        "identified_issue": None,
        "evaluation_error": None,
        "evaluation_stage": "generation_pending",
        "human_review": {
            "reviewed": False,
            "relevance": None,
            "faithfulness": None,
            "hallucination": None,
            "citation_correctness": None,
            "comments": ""
        }
    }


def build_judge_prompt(example, generated, expected):
    evidence = []

    for chunk in generated.get("retrieved_chunks", []):
        evidence.append({
            "title": chunk.get("title", ""),
            "source_url": chunk.get("source_url", ""),
            "text": chunk.get("text", "")[:1500]
        })

    return f"""
You are an independent evaluator for a Retrieval-Augmented Generation system.

Evaluate the generated answer using the question, reference answer,
expected behaviour, retrieved evidence, and source list.

QUESTION:
{example['question']}

EXPECTED BEHAVIOUR:
{example['expected_behavior']}

REFERENCE ANSWER:
{expected}

GENERATED ANSWER:
{generated.get('answer', '')}

RETRIEVED EVIDENCE:
{json.dumps(evidence, ensure_ascii=False)}

SOURCES PROVIDED TO THE USER:
{json.dumps(generated.get('sources', []), ensure_ascii=False)}

Score each category from 1 to 5:

1. relevance: Does the answer address the question?
2. faithfulness: Are factual claims supported by retrieved evidence?
3. hallucination: 5 means no unsupported factual claims; 1 means substantial hallucination.
4. citation_correctness: Are citations present where needed and do they support the claims?
5. scope_handling: Does the system answer in-scope questions and abstain from out-of-scope questions?

For an appropriate abstention with no sources, citation_correctness should be 5.

Return ONLY valid JSON:
{{
  "relevance": 1,
  "faithfulness": 1,
  "hallucination": 1,
  "citation_correctness": 1,
  "scope_handling": 1,
  "reason": "Short explanation",
  "identified_issue": "Short issue description or None"
}}

Use integer scores from 1 to 5. Do not use markdown fences.
"""


def parse_judge_response(response):
    cleaned = response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Judge response did not contain valid JSON.")

    result = json.loads(cleaned[start:end + 1])

    score_fields = [
        "relevance",
        "faithfulness",
        "hallucination",
        "citation_correctness",
        "scope_handling"
    ]

    for field in score_fields:
        score = result.get(field)
        if not isinstance(score, int) or not 1 <= score <= 5:
            raise ValueError(f"Invalid judge score: {field}")

    return result


def is_quota_error(error):
    message = str(error).lower()
    return (
        "429" in message
        or "resource_exhausted" in message
        or "quota exceeded" in message
        or "per_day" in message
    )


def save_results(results):
    completed = [
        item for item in results
        if item.get("quality_score") is not None
    ]

    average_score = None
    if completed:
        average_score = round(
            sum(item["quality_score"] for item in completed) / len(completed),
            2
        )

    worst_cases = sorted(
        completed,
        key=lambda item: item["quality_score"]
    )[:5]

    output = {
        "total_examples": len(results),
        "successfully_scored": len(completed),
        "failed_evaluations": len(results) - len(completed),
        "average_quality_score": average_score,
        "results": results,
        "worst_five_cases": worst_cases
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print(
        f"Progress saved: {len(completed)}/{len(results)} scored",
        flush=True
    )


def evaluate_example(example, result, all_results):
    print(
        f"\nEvaluating example {example['id']}: {example['question']}",
        flush=True
    )

    # Stage 1: Generate an answer only if it has not already been saved.
    if result.get("generated_answer") is None:
        try:
            generated = generate_answer(example["question"])

            result["generated_answer"] = generated["answer"]
            result["sources"] = generated.get("sources", [])
            result["retrieved_chunks"] = generated.get("retrieved_chunks", [])
            result["evaluation_stage"] = "judge_pending"
            result["evaluation_error"] = None

            # Save the generated answer BEFORE calling the judge.
            save_results(all_results)

        except Exception as error:
            result["evaluation_error"] = str(error)
            result["evaluation_stage"] = "generation_failed"
            save_results(all_results)

            print("Generation error:", error, flush=True)
            return is_quota_error(error)

    # Stage 2: Judge the saved answer.
    try:
        generated = {
            "answer": result["generated_answer"],
            "sources": result.get("sources", []),
            "retrieved_chunks": result.get("retrieved_chunks", [])
        }

        prompt = build_judge_prompt(
            example,
            generated,
            example["expected_answer"]
        )

        judge_response = generate_text(prompt, temperature=0.0)
        scores = parse_judge_response(judge_response)

        score_fields = [
            "relevance",
            "faithfulness",
            "hallucination",
            "citation_correctness"
        ]

        result["judge_scores"] = scores
        result["quality_score"] = round(
            sum(scores[field] for field in score_fields) / len(score_fields),
            2
        )

        result["judge_reason"] = scores.get("reason")
        result["identified_issue"] = scores.get("identified_issue")
        result["evaluation_error"] = None
        result["evaluation_stage"] = "completed"

        print("Quality score:", result["quality_score"], "/ 5", flush=True)

    except Exception as error:
        result["evaluation_error"] = str(error)
        result["evaluation_stage"] = "judge_failed"

        print("Judge error:", error, flush=True)

        save_results(all_results)
        return is_quota_error(error)

    save_results(all_results)
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG answer quality."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of examples to evaluate. Default: 3."
    )

    parser.add_argument(
        "--start-id",
        type=int,
        default=1,
        help="Start evaluation from this dataset ID."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume using previously saved results."
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")

    dataset = load_dataset()

    if args.resume:
        results_by_id = load_existing_results()
        print("Resuming from saved results.", flush=True)
    else:
        results_by_id = {}

    selected = [
        item for item in dataset
        if item["id"] >= args.start_id
    ][:args.limit]

    if not selected:
        print("No matching evaluation examples found.")
        return

    # Create and save all selected records before making API calls.
    for example in selected:
        key = str(example["id"])

        if key not in results_by_id:
            results_by_id[key] = create_result(example)

    all_results = list(results_by_id.values())
    save_results(all_results)

    for example in selected:
        key = str(example["id"])
        result = results_by_id[key]

        if result.get("quality_score") is not None:
            print(f"Example {key} already completed. Skipping.", flush=True)
            continue

        quota_hit = evaluate_example(example, result, all_results)

        if quota_hit:
            print(
                "\nGemini quota limit reached. Evaluation stopped safely.",
                flush=True
            )
            break

    save_results(all_results)

    print("\nEvaluation process finished.", flush=True)
    print("Results file:", RESULTS_PATH)


if __name__ == "__main__":
    main()
