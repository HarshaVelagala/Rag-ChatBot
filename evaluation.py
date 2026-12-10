"""Deterministic, text-based metrics for evaluating RAG responses."""

import re
from collections import Counter

import pandas as pd

from source_citations import build_retrieved_sources


_CITATION_LABEL = re.compile(r"\[source\s+\d+\]", re.IGNORECASE)
_WORD = re.compile(r"\b\w+\b", re.UNICODE)


def validate_evaluation_cases(rows):
    """Validate question/expected-answer rows and omit completely blank rows."""
    cases = []
    for row_number, row in enumerate(rows, start=1):
        question = _cell_text(row.get("question", ""))
        expected_answer = _cell_text(row.get("expected_answer", ""))
        if not question and not expected_answer:
            continue
        if not question or not expected_answer:
            raise ValueError(
                f"Evaluation row {row_number} needs both a question and expected answer."
            )
        cases.append({"question": question, "expected_answer": expected_answer})

    if not cases:
        raise ValueError("Enter at least one evaluation question and expected answer.")
    return cases


def evaluate_case(question, expected_answer, actual_answer, retrieved_documents):
    """Compare top-source text and generated text against the expected answer."""
    sources = build_retrieved_sources(retrieved_documents)
    top_source = sources[0] if sources else None
    expected_normalized = _normalize(expected_answer)
    source_answer = top_source.answer if top_source else ""
    actual_text = _CITATION_LABEL.sub("", actual_answer or "")

    return {
        "question": question,
        "expected_answer": expected_answer,
        "actual_answer": actual_answer,
        "top_source_question": top_source.question if top_source else "",
        "top_source_answer": top_source.answer if top_source else "",
        "top_source_similarity": (
            top_source.similarity_score if top_source else None
        ),
        "retrieval_exact_match": _normalize(source_answer) == expected_normalized,
        "answer_exact_match": _normalize(actual_text) == expected_normalized,
        "answer_token_f1": _token_f1(expected_answer, actual_text),
        "generation_status": "OK",
    }


def summarize_evaluation(results):
    """Return counts and lexical summary metrics for evaluation records."""
    total = len(results)
    successful = sum(bool(result["retrieval_exact_match"]) for result in results)
    answer_scores = [
        float(result["answer_token_f1"])
        for result in results
        if result.get("generation_status") == "OK"
    ]
    generated_results = [
        result for result in results if result.get("generation_status") == "OK"
    ]
    exact_answer_matches = sum(
        bool(result["answer_exact_match"]) for result in generated_results
    )
    return {
        "total_questions": total,
        "successful_retrievals": successful,
        "failed_retrievals": total - successful,
        "retrieval_accuracy_percent": (successful / total * 100) if total else 0.0,
        "answer_exact_match_percent": (
            exact_answer_matches / len(generated_results) * 100
            if generated_results
            else 0.0
        ),
        "mean_answer_token_f1": (
            sum(answer_scores) / len(answer_scores) if answer_scores else 0.0
        ),
    }


def evaluation_results_csv(results):
    """Serialize evaluation result rows as UTF-8 CSV bytes."""
    return pd.DataFrame(results).to_csv(index=False).encode("utf-8")


def _normalize(text):
    return " ".join(str(text).casefold().split())


def _cell_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def _token_f1(expected_answer, actual_answer):
    expected = Counter(_WORD.findall(_CITATION_LABEL.sub("", expected_answer).casefold()))
    actual = Counter(_WORD.findall(_CITATION_LABEL.sub("", actual_answer).casefold()))
    if not expected or not actual:
        return 0.0

    overlap = sum((expected & actual).values())
    precision = overlap / sum(actual.values())
    recall = overlap / sum(expected.values())
    return (2 * precision * recall / (precision + recall)) if overlap else 0.0
