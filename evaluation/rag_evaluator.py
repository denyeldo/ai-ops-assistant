"""Execute golden cases against a live AIOps RAG HTTP API."""

import math

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import httpx

from evaluation.rag_cases import RAGEvaluationCase
from evaluation.rag_metrics import RAGMetricResult, evaluate_response


RAG_ENDPOINT = "/api/v1/rag/ask"


@dataclass(frozen=True)
class CaseEvaluationResult:
    """One execution outcome, including quality and performance metrics."""

    case_id: str
    category: str
    passed: bool

    http_status: int | None
    request_latency_ms: float
    server_latency_ms: float | None = None

    request_id: str | None = None
    response_status: str | None = None
    provider: str | None = None
    model: str | None = None
    llm_used: bool | None = None
    source_count: int | None = None
    retrieval_candidate_count: int | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    metrics: RAGMetricResult | None = None
    error_kind: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize nested dataclasses for the JSON report."""
        return asdict(self)


def _optional_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value

    return None


def _optional_nonnegative_int(value: Any) -> int | None:
    # bool is a subclass of int, but is not a legitimate token/count value.
    if type(value) is int and value >= 0:
        return value

    return None


def _optional_latency(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None

    try:
        number = float(value)
    except OverflowError:
        return None

    if not math.isfinite(number) or number < 0:
        return None

    return number


class RAGEvaluator:
    """HTTP orchestration only; scoring is delegated to rag_metrics."""

    def __init__(self, client: httpx.AsyncClient):
        # The caller owns the client lifecycle (including closing it).
        self.client = client

    @staticmethod
    def _error_result(
        case: RAGEvaluationCase,
        request_latency_ms: float,
        error_kind: str,
        error_message: str,
        http_status: int | None = None,
    ) -> CaseEvaluationResult:
        """Execution failures must never be counted as passing cases."""
        return CaseEvaluationResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            http_status=http_status,
            request_latency_ms=request_latency_ms,
            error_kind=error_kind,
            error_message=error_message,
        )

    async def evaluate_case(
        self,
        case: RAGEvaluationCase,
    ) -> CaseEvaluationResult:
        payload = case.to_request()

        started = perf_counter()

        try:
            # No automatic retries: measure the first response and preserve failures.
            response = await self.client.post(
                RAG_ENDPOINT,
                json=payload,
                follow_redirects=False,
            )

        except httpx.TimeoutException:
            elapsed_ms = (perf_counter() - started) * 1000

            return self._error_result(
                case,
                elapsed_ms,
                "TIMEOUT",
                "RAG API request exceeded the configured HTTP timeout",
            )

        except httpx.RequestError as exc:
            elapsed_ms = (perf_counter() - started) * 1000

            return self._error_result(
                case,
                elapsed_ms,
                "TRANSPORT_ERROR",
                # Do not include raw exception messages, which may contain URLs.
                f"Unable to complete RAG API request ({type(exc).__name__})",
            )

        request_latency_ms = (perf_counter() - started) * 1000

        if response.status_code != 200:
            return self._error_result(
                case,
                request_latency_ms,
                "HTTP_ERROR",
                f"Expected HTTP 200; received HTTP {response.status_code}",
                http_status=response.status_code,
            )

        try:
            data = response.json()

        except (ValueError, UnicodeError):
            return self._error_result(
                case,
                request_latency_ms,
                "INVALID_JSON",
                "RAG API response did not contain valid JSON",
                http_status=response.status_code,
            )

        if not isinstance(data, dict):
            return self._error_result(
                case,
                request_latency_ms,
                "INVALID_RESPONSE",
                "RAG API response must be a JSON object",
                http_status=response.status_code,
            )

        # Deterministic quality evaluation. No extra LLM call is needed.
        metrics = evaluate_response(case, data)

        # Optional telemetry: missing or invalid values remain None.
        usage = data.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}

        retrieval = data.get("retrieval")
        retrieval = retrieval if isinstance(retrieval, Mapping) else {}

        sources = data.get("sources")
        llm_used = data.get("llm_used")

        return CaseEvaluationResult(
            case_id=case.case_id,
            category=case.category,
            passed=metrics.passed,
            http_status=response.status_code,
            request_latency_ms=request_latency_ms,
            server_latency_ms=_optional_latency(data.get("latency_ms")),
            request_id=_optional_text(data.get("request_id")),
            response_status=_optional_text(data.get("status")),
            provider=_optional_text(data.get("provider")),
            model=_optional_text(data.get("model")),
            llm_used=llm_used if type(llm_used) is bool else None,
            source_count=len(sources) if isinstance(sources, list) else None,
            retrieval_candidate_count=_optional_nonnegative_int(
                retrieval.get("candidate_count")
            ),
            input_tokens=_optional_nonnegative_int(usage.get("input_tokens")),
            output_tokens=_optional_nonnegative_int(usage.get("output_tokens")),
            total_tokens=_optional_nonnegative_int(usage.get("total_tokens")),
            metrics=metrics,
        )

    async def evaluate_cases(
        self,
        cases: Iterable[RAGEvaluationCase],
    ) -> list[CaseEvaluationResult]:
        """Evaluate sequentially for a repeatable, low-load baseline."""
        results: list[CaseEvaluationResult] = []

        for case in cases:
            result = await self.evaluate_case(case)
            results.append(result)

        return results
