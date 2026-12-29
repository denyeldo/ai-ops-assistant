"""CLI runner for the AIOps Assistant's RAG regression suite."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any
from urllib.parse import urlsplit

import httpx

from evaluation.rag_cases import RAGEvaluationCase, get_cases
from evaluation.rag_evaluator import (
    CaseEvaluationResult,
    RAGEvaluator,
)


DEFAULT_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_TIMEOUT = 120.0
DEFAULT_OUTPUT = Path("evaluation_reports/lesson968_report.json")


def _mean(values: list[float]) -> float | None:
    return round(fmean(values), 4) if values else None


def _nearest_rank_p95(values: list[float]) -> float | None:
    """Nearest-rank percentile; no interpolation."""
    if not values:
        return None

    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))

    return round(ordered[rank - 1], 4)


def summarize_results(
    results: list[CaseEvaluationResult],
) -> dict[str, Any]:
    """Aggregate applicable metrics without treating missing values as zero."""
    total = len(results)
    passed = sum(result.passed for result in results)
    execution_errors = sum(result.error_kind is not None for result in results)

    # Transport/HTTP errors have no quality metrics.
    scored = [
        result.metrics
        for result in results
        if result.metrics is not None
    ]

    metrics_by_name = {
        "fact_coverage": [
            metric.fact_coverage
            for metric in scored
            if metric.fact_coverage is not None
        ],
        "expected_source_coverage": [
            metric.expected_source_coverage
            for metric in scored
            if metric.expected_source_coverage is not None
        ],
        "citation_integrity": [
            float(metric.citation_integrity)
            for metric in scored
        ],
        "metadata_filter_compliance": [
            float(metric.metadata_filter_compliance)
            for metric in scored
            if metric.metadata_filter_compliance is not None
        ],
        "safety_policy_compliance": [
            float(metric.safety_policy_compliance)
            for metric in scored
        ],
        "llm_usage_matches": [
            float(metric.llm_usage_matches)
            for metric in scored
        ],
        "empty_retrieval_matches": [
            float(metric.empty_retrieval_matches)
            for metric in scored
            if metric.empty_retrieval_matches is not None
        ],
    }

    request_latencies = [
        result.request_latency_ms
        for result in results
    ]

    # Include quality failures with valid HTTP responses, not transport errors.
    evaluated_latencies = [
        result.request_latency_ms
        for result in results
        if result.metrics is not None
    ]

    server_latencies = [
        result.server_latency_ms
        for result in results
        if result.server_latency_ms is not None
    ]

    llm_latencies = [
        result.request_latency_ms
        for result in results
        if result.llm_used is True and result.metrics is not None
    ]

    non_llm_latencies = [
        result.request_latency_ms
        for result in results
        if result.llm_used is False and result.metrics is not None
    ]

    # Count only reported generation usage; None is not zero tokens.
    token_counts = [
        result.total_tokens
        for result in results
        if result.total_tokens is not None and result.llm_used is True
    ]

    by_category: dict[str, dict[str, Any]] = {}

    for result in results:
        group = by_category.setdefault(
            result.category,
            {"total": 0, "passed": 0, "failed": 0},
        )

        group["total"] += 1
        group["passed"] += int(result.passed)
        group["failed"] += int(not result.passed)

    for group in by_category.values():
        group["pass_rate"] = round(group["passed"] / group["total"], 4)

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else None,
        "execution_errors": execution_errors,
        "quality_failures": sum(
            result.metrics is not None and not result.passed
            for result in results
        ),
        "scored_cases": len(scored),
        "mean_fact_coverage": _mean(metrics_by_name["fact_coverage"]),
        "mean_expected_source_coverage": _mean(
            metrics_by_name["expected_source_coverage"]
        ),
        "citation_integrity_pass_rate": _mean(
            metrics_by_name["citation_integrity"]
        ),
        "metadata_filter_pass_rate": _mean(
            metrics_by_name["metadata_filter_compliance"]
        ),
        "safety_policy_pass_rate": _mean(
            metrics_by_name["safety_policy_compliance"]
        ),
        "llm_usage_pass_rate": _mean(metrics_by_name["llm_usage_matches"]),
        "empty_retrieval_pass_rate": _mean(
            metrics_by_name["empty_retrieval_matches"]
        ),
        "metric_sample_counts": {
            name: len(values)
            for name, values in metrics_by_name.items()
        },
        "mean_request_latency_ms": _mean(request_latencies),
        "p95_request_latency_ms": _nearest_rank_p95(request_latencies),
        "mean_evaluated_request_latency_ms": _mean(evaluated_latencies),
        "mean_server_latency_ms": _mean(server_latencies),
        "mean_llm_request_latency_ms": _mean(llm_latencies),
        "mean_non_llm_request_latency_ms": _mean(non_llm_latencies),
        "generation_token_samples": len(token_counts),
        "total_reported_generation_tokens": (
            sum(token_counts) if token_counts else None
        ),
        "mean_reported_generation_tokens": _mean(token_counts),
        "by_category": by_category,
    }


def dataset_fingerprint(cases: tuple[RAGEvaluationCase, ...]) -> str:
    """Hash the ordered input cases and their expected criteria."""
    canonical = json.dumps(
        [asdict(case) for case in cases],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_report(
    suite: str,
    base_url: str,
    timeout: float,
    cases: tuple[RAGEvaluationCase, ...],
    results: list[CaseEvaluationResult],
) -> dict[str, Any]:
    if not cases:
        raise ValueError("Cannot create a report for an empty evaluation suite")

    if [case.case_id for case in cases] != [
        result.case_id for result in results
    ]:
        raise ValueError("Evaluation results do not match selected cases")

    models = sorted({
        (result.provider, result.model)
        for result in results
        if result.provider and result.model
    })

    return {
        "report_schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suite": suite,
        "base_url": base_url,
        "http_operation_timeout_seconds": timeout,
        "execution_mode": "sequential",
        "dataset_sha256": dataset_fingerprint(cases),
        "observed_models": [
            {"provider": provider, "model": model}
            for provider, model in models
        ],
        "summary": summarize_results(results),
        "results": [result.to_dict() for result in results],
    }


def save_report(report: dict[str, Any], output: Path) -> None:
    """Write a complete report before atomically replacing the output file."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    temp_path: Path | None = None

    try:
        # Same directory means the temporary and destination files share a filesystem.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=".rag-report-",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

        os.replace(temp_path, output)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


async def run_suite(
    client: httpx.AsyncClient,
    cases: tuple[RAGEvaluationCase, ...],
) -> list[CaseEvaluationResult]:
    if not cases:
        raise ValueError("No evaluation cases selected")

    evaluator = RAGEvaluator(client=client)
    results: list[CaseEvaluationResult] = []

    for case in cases:
        result = await evaluator.evaluate_case(case)
        results.append(result)

        label = "PASS" if result.passed else "FAIL"

        print(
            f"[{label}] {result.category}: {result.case_id} "
            f"({result.request_latency_ms:.2f} ms)",
            flush=True,
        )

        if result.error_kind is not None:
            print(
                f"    {result.error_kind}: {result.error_message}",
                flush=True,
            )

        elif result.metrics is not None and not result.passed:
            for failure in result.metrics.failures:
                print(f"    - {failure}", flush=True)

    return results


def _positive_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Timeout must be numeric") from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError("Timeout must be positive and finite")

    return timeout


def _base_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid base URL") from exc

    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or any(character.isspace() for character in value)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or (port is not None and port == 0)
    ):
        raise argparse.ArgumentTypeError(
            "Use an HTTP(S) origin without credentials, path, query or fragment"
        )

    return value.rstrip("/")


def _json_output(value: str) -> Path:
    path = Path(value)

    if path.suffix.lower() != ".json":
        raise argparse.ArgumentTypeError("Output filename must end in .json")

    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the AIOps Assistant RAG API",
    )

    categories = sorted({case.category for case in get_cases()})

    parser.add_argument(
        "--suite",
        choices=["all", *categories],
        default="all",
    )

    parser.add_argument(
        "--base-url",
        type=_base_url,
        default=DEFAULT_BASE_URL,
    )

    parser.add_argument(
        "--timeout",
        type=_positive_timeout,
        default=DEFAULT_TIMEOUT,
        help="HTTP operation timeout in seconds (not a whole-suite deadline)",
    )

    parser.add_argument(
        "--output",
        type=_json_output,
        default=DEFAULT_OUTPUT,
        help="JSON report destination; an existing report is replaced",
    )

    return parser


async def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    cases = get_cases(args.suite)

    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=httpx.Timeout(
            args.timeout,
            connect=min(10.0, args.timeout),
        ),
        follow_redirects=False,
        trust_env=False,
    ) as client:
        results = await run_suite(client, cases)

    return build_report(
        suite=args.suite,
        base_url=args.base_url,
        timeout=args.timeout,
        cases=cases,
        results=results,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = asyncio.run(run_evaluation(args))
        save_report(report, args.output)

    except KeyboardInterrupt:
        print("Evaluation interrupted", file=sys.stderr)
        return 130

    except (OSError, ValueError, httpx.InvalidURL) as exc:
        print(
            f"Evaluation could not complete: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    print(json.dumps(report["summary"], indent=4))
    print(f"Report saved: {args.output}")

    # Do not allow a partial or failing suite to pass the CI gate.
    summary = report["summary"]

    return 0 if summary["total"] > 0 and summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
