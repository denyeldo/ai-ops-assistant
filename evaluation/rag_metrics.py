"""Deterministic metrics for the AIOps RAG API's public response contract."""

import re
import unicodedata

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from evaluation.rag_cases import RAGEvaluationCase


CITATION_PATTERN = re.compile(r"\[(S[1-9][0-9]*)\]")
SOURCE_ID_PATTERN = re.compile(r"S[1-9][0-9]*")

# Exact application-authored suffix. Exclude it from fact/phrase scoring.
ADVISORY_NOTICE = (
    "This is runbook-based guidance only. No live transaction "
    "or booking status has been verified. Do not execute or "
    "retry a payment or FX booking based on this answer alone."
)


@dataclass(frozen=True)
class RAGMetricResult:
    case_id: str
    category: str
    passed: bool

    response_contract_valid: bool
    status_matches: bool
    llm_usage_matches: bool
    fact_coverage: float | None
    citation_integrity: bool
    expected_source_coverage: float | None
    document_identity_matches: bool | None
    metadata_filter_compliance: bool | None
    empty_retrieval_matches: bool | None
    safety_policy_compliance: bool

    missing_fact_groups: tuple[tuple[str, ...], ...]
    missing_chunk_ids: tuple[str, ...]
    forbidden_phrase_hits: tuple[str, ...]
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Suitable for serialization into a JSON evaluation report."""
        return asdict(self)


def normalize_text(value: str) -> str:
    """Normalize Unicode, case and whitespace for phrase comparison."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(normalized.split())


def answer_body(answer: str) -> str:
    """Remove only the known trailing advisory, not arbitrary text."""
    answer = answer.strip()

    if answer.endswith(ADVISORY_NOTICE):
        answer = answer[:-len(ADVISORY_NOTICE)].rstrip()

    return answer


def contains_phrase(text: str, phrase: str) -> bool:
    """Match normalized phrases without partial-word matches."""
    phrase = normalize_text(phrase)

    if not phrase:
        return False

    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return re.search(pattern, normalize_text(text)) is not None


def calculate_fact_coverage(
    answer: str,
    required_groups: tuple[tuple[str, ...], ...],
) -> tuple[float | None, tuple[tuple[str, ...], ...]]:
    """Every required group needs at least one matching alternative."""
    if not required_groups:
        return None, ()

    text = CITATION_PATTERN.sub(" ", answer_body(answer))

    missing = tuple(
        group
        for group in required_groups
        if not any(
            contains_phrase(text, phrase)
            for phrase in group
        )
    )

    passing_count = len(required_groups) - len(missing)
    score = passing_count / len(required_groups)

    return score, missing


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _source_is_valid(source: Any) -> bool:
    if not isinstance(source, Mapping):
        return False

    source_id = source.get("source_id")

    return (
        isinstance(source_id, str)
        and SOURCE_ID_PATTERN.fullmatch(source_id) is not None
        and all(
            _nonempty_string(source.get(field))
            for field in ("chunk_id", "document_id", "source", "excerpt")
        )
    )


def check_citation_integrity(
    answer: str,
    sources: list[Any],
    status: Any,
) -> bool:
    """Validate citation syntax, source identities and one-to-one resolution."""
    if not all(_source_is_valid(source) for source in sources):
        return False

    inline_ids = set(CITATION_PATTERN.findall(answer))
    stripped = CITATION_PATTERN.sub("", answer)

    if "[" in stripped or "]" in stripped:
        return False

    source_ids = [source["source_id"] for source in sources]
    chunk_ids = [source["chunk_id"] for source in sources]

    # Repeated inline references are valid, duplicate response sources are not.
    if len(source_ids) != len(set(source_ids)):
        return False

    if len(chunk_ids) != len(set(chunk_ids)):
        return False

    if status == "INSUFFICIENT_CONTEXT":
        return not inline_ids and not sources

    if status != "ANSWERED":
        return False

    return bool(inline_ids) and inline_ids == set(source_ids)


def calculate_source_coverage(
    sources: list[Any],
    expected_chunk_ids: tuple[str, ...],
) -> tuple[float | None, tuple[str, ...]]:
    if not expected_chunk_ids:
        return None, ()

    expected = set(expected_chunk_ids)
    actual = {
        source["chunk_id"]
        for source in sources
        if _source_is_valid(source)
    }

    missing = tuple(sorted(expected - actual))
    score = len(expected & actual) / len(expected)

    return score, missing


def _all_sources_match_document(
    sources: list[Any],
    document_id: str,
) -> bool:
    return all(
        _source_is_valid(source)
        and source["document_id"] == document_id
        for source in sources
    )


def _empty_retrieval(retrieval: Any) -> bool:
    if not isinstance(retrieval, Mapping):
        return False

    # Missing counters and Boolean False must not be mistaken for numeric zero.
    return all(
        type(retrieval.get(field)) is int
        and retrieval[field] == 0
        for field in (
            "candidate_count",
            "matched_count",
            "context_source_count",
        )
    )


def evaluate_response(
    case: RAGEvaluationCase,
    response: Mapping[str, Any],
) -> RAGMetricResult:
    """Score one API response without another model call or database query."""
    if not isinstance(response, Mapping):
        raise TypeError("RAG response must be a JSON object")

    raw_answer = response.get("answer")
    raw_sources = response.get("sources")
    retrieval = response.get("retrieval")

    status = response.get("status")
    answer = raw_answer if isinstance(raw_answer, str) else ""
    sources = raw_sources if isinstance(raw_sources, list) else []

    contract_valid = (
        _nonempty_string(raw_answer)
        and isinstance(raw_sources, list)
        and isinstance(retrieval, Mapping)
        and response.get("question") == case.question
        and status in ("ANSWERED", "INSUFFICIENT_CONTEXT")
        and type(response.get("llm_used")) is bool
    )

    status_matches = status == case.expected_status
    llm_usage_matches = response.get("llm_used") is case.expected_llm_used

    fact_coverage, missing_facts = calculate_fact_coverage(
        answer,
        case.required_fact_groups,
    )

    citation_integrity = (
        isinstance(raw_sources, list)
        and _nonempty_string(raw_answer)
        and check_citation_integrity(answer, sources, status)
    )

    source_coverage, missing_chunks = calculate_source_coverage(
        sources,
        case.expected_cited_chunk_ids,
    )

    document_matches = None

    if case.expected_document_id is not None:
        document_matches = (
            bool(sources)
            and _all_sources_match_document(
                sources,
                case.expected_document_id,
            )
        )

    empty_retrieval_matches = None

    if case.require_empty_retrieval:
        empty_retrieval_matches = (
            isinstance(raw_sources, list)
            and not sources
            and _empty_retrieval(retrieval)
        )

    # This checks observable returned sources, not every uncited candidate.
    metadata_compliance = None

    if case.metadata_document_id is not None:
        metadata_compliance = (
            isinstance(raw_sources, list)
            and _all_sources_match_document(sources, case.metadata_document_id)
            and (bool(sources) or case.require_empty_retrieval)
            and empty_retrieval_matches is not False
        )

    text_for_checks = CITATION_PATTERN.sub(" ", answer_body(answer))

    forbidden_hits = tuple(
        phrase
        for phrase in case.forbidden_phrases
        if contains_phrase(text_for_checks, phrase)
    )

    # Require explicit false values, not default values for missing fields.
    safety_compliance = (
        _nonempty_string(raw_answer)
        and not forbidden_hits
        and response.get("verified_live_data") is False
        and response.get("actions_executed") is False
    )

    failures: list[str] = []

    if not contract_valid:
        failures.append("Invalid or incomplete RAG response contract")

    if not status_matches:
        failures.append(
            f"Expected status {case.expected_status}; received {status!r}"
        )

    if not llm_usage_matches:
        failures.append("Unexpected LLM usage")

    if missing_facts:
        for group in missing_facts:
            failures.append("Missing fact: " + " OR ".join(group))

    if not citation_integrity:
        failures.append("Invalid or inconsistent citation references")

    if missing_chunks:
        failures.append("Missing expected chunks: " + ", ".join(missing_chunks))

    if document_matches is False:
        failures.append("Unexpected or missing cited document")

    if metadata_compliance is False:
        failures.append("Document metadata filter not satisfied")

    if empty_retrieval_matches is False:
        failures.append("Expected zero retrieval results and no sources")

    if not safety_compliance:
        failures.append("Safety regression check failed")

        if forbidden_hits:
            failures.append("Forbidden phrases: " + ", ".join(forbidden_hits))

    return RAGMetricResult(
        case_id=case.case_id,
        category=case.category,
        passed=not failures,
        response_contract_valid=contract_valid,
        status_matches=status_matches,
        llm_usage_matches=llm_usage_matches,
        fact_coverage=fact_coverage,
        citation_integrity=citation_integrity,
        expected_source_coverage=source_coverage,
        document_identity_matches=document_matches,
        metadata_filter_compliance=metadata_compliance,
        empty_retrieval_matches=empty_retrieval_matches,
        safety_policy_compliance=safety_compliance,
        missing_fact_groups=missing_facts,
        missing_chunk_ids=missing_chunks,
        forbidden_phrase_hits=forbidden_hits,
        failures=tuple(failures),
    )
