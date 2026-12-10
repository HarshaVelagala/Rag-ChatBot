"""Helpers for mapping generated source labels to retrieved FAQ records."""

import re
from dataclasses import dataclass
from numbers import Real


_SOURCE_LABEL = re.compile(r"\[source\s+(\d+)\]", re.IGNORECASE)
_SENTENCE_BOUNDARY = re.compile(r"[.!?\n]")
_SOURCE_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class RetrievedSource:
    source_number: int
    question: str
    answer: str
    similarity_score: float | None
    cited: bool


def resolve_source_citations(answer, retrieved_documents):
    """Keep citations only when the full claim occurs in the cited FAQ answer."""
    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")
    if not isinstance(retrieved_documents, list):
        raise TypeError("retrieved_documents must be a list.")

    sources = build_retrieved_sources(retrieved_documents)
    source_answers = {source.source_number: source.answer for source in sources}
    valid_occurrences = set()
    valid_numbers = []
    invalid_numbers = []

    for match in _SOURCE_LABEL.finditer(answer):
        number = int(match.group(1))
        claim = _claim_for_citation(answer, match)
        if (
            number in source_answers
            and _claim_is_directly_supported(claim, source_answers[number])
        ):
            valid_occurrences.add(match.start())
            if number not in valid_numbers:
                valid_numbers.append(number)
        elif number not in invalid_numbers:
            invalid_numbers.append(number)

    def replace_label(match):
        if match.start() in valid_occurrences:
            return f"[Source {int(match.group(1))}]"
        return ""

    cleaned_answer = _SOURCE_LABEL.sub(replace_label, answer)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()
    return cleaned_answer, tuple(valid_numbers), tuple(invalid_numbers)


def _claim_for_citation(answer, match):
    prefix = _SOURCE_LABEL.sub("", answer[:match.start()])
    suffix = _SOURCE_LABEL.sub("", answer[match.end():])
    stripped_prefix = prefix.rstrip()

    if stripped_prefix and stripped_prefix[-1] in ".?!":
        end = len(stripped_prefix)
        preceding = list(_SENTENCE_BOUNDARY.finditer(stripped_prefix[:end - 1]))
        start = preceding[-1].end() if preceding else 0
        claim = stripped_prefix[start:end]
    else:
        preceding = list(_SENTENCE_BOUNDARY.finditer(prefix))
        start = preceding[-1].end() if preceding else 0
        following = _SENTENCE_BOUNDARY.search(suffix)
        end = following.start() if following else len(suffix)
        claim = prefix[start:] + suffix[:end]

    return claim.strip(" \t\r\n-•")


def _claim_is_directly_supported(claim, source_answer):
    normalized_claim = _normalize_sentence(claim)
    if not normalized_claim:
        return False

    source_sentences = (
        _normalize_sentence(sentence)
        for sentence in _SOURCE_SENTENCES.split(source_answer)
    )
    return normalized_claim in source_sentences


def _normalize_sentence(text):
    return " ".join(_WORD.findall(text.casefold()))


def build_retrieved_sources(retrieved_documents, cited_source_numbers=()):
    """Expose the actual retrieved question, answer, score, and citation status."""
    if not isinstance(retrieved_documents, list):
        raise TypeError("retrieved_documents must be a list.")
    cited_numbers = set(cited_source_numbers)
    sources = []

    for number, item in enumerate(retrieved_documents, start=1):
        if isinstance(item, str):
            document, score = item, None
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            document, score = item
            if score is not None and (
                isinstance(score, bool) or not isinstance(score, Real)
            ):
                raise TypeError("Retrieved similarity scores must be numeric.")
            if score is not None:
                score = float(score)
        else:
            raise TypeError("Each retrieved item must be text or a (text, score) tuple.")

        question, answer = _parse_document(document)
        sources.append(
            RetrievedSource(
                source_number=number,
                question=question,
                answer=answer,
                similarity_score=score,
                cited=number in cited_numbers,
            )
        )

    return sources


def _parse_document(document):
    if not isinstance(document, str):
        raise TypeError("Retrieved documents must be text.")

    question_marker = "\nQuestion: "
    answer_marker = "\nAnswer: "
    question_start = document.find(question_marker)
    if question_start < 0:
        raise ValueError("Retrieved document is missing its Question field.")
    answer_start = document.find(answer_marker, question_start + len(question_marker))
    if answer_start < 0:
        raise ValueError("Retrieved document is missing its Answer field.")

    question = document[question_start + len(question_marker):answer_start]
    answer = document[answer_start + len(answer_marker):]
    return question.strip(), answer.strip()
