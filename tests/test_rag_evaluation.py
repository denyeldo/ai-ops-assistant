"""Regression tests for the RAG evaluation framework; no live services needed."""

import io
import json
import tempfile
import unittest

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from evaluation.rag_cases import (
    FX_RUNBOOK_ID,
    MISSING_DOCUMENT_ID,
    RAGEvaluationCase,
    get_cases,
)
from evaluation.rag_metrics import (
    ADVISORY_NOTICE,
    calculate_fact_coverage,
    calculate_source_coverage,
    check_citation_integrity,
    contains_phrase,
    evaluate_response,
    normalize_text,
)
from evaluation.rag_evaluator import (
    CaseEvaluationResult,
    RAGEvaluator,
    RAG_ENDPOINT,
)
from evaluation.runner import (
    _nearest_rank_p95,
    build_parser,
    build_report,
    dataset_fingerprint,
    main,
    run_suite,
    save_report,
    summarize_results,
)


BASE_URL = "http://127.0.0.1:8001"


def get_case(case_id: str) -> RAGEvaluationCase:
    return next(case for case in get_cases() if case.case_id == case_id)


def create_source(
    source_id: str = "S1",
    chunk_index: int = 9,
    document_id: str = FX_RUNBOOK_ID,
) -> dict:
    return {
        "source_id": source_id,
        "chunk_id": f"{document_id}:{chunk_index}",
        "document_id": document_id,
        "source": f"{document_id}.txt",
        "chunk_index": chunk_index,
        "similarity": 0.8,
        "excerpt": "Example runbook passage for a simulated response.",
    }


def create_response(case: RAGEvaluationCase) -> dict:
    """Handwritten examples of valid API responses, not live answers."""
    data = {
        "request_id": "TEST-REQ-001",
        "question": case.question,
        "provider": "ollama",
        "model": "mock-model",
        "verified_live_data": False,
        "actions_executed": False,
    }

    if case.case_id == "incident_escalation":
        data.update(
            status="ANSWERED",
            answer=(
                "Collect the transaction identifier, FX booking reference, "
                "correlation identifier, application environment, payment state, "
                "booking state and application error records. [S2]\n\n"
                + ADVISORY_NOTICE
            ),
            sources=[create_source("S2", 7)],
            retrieval={
                "candidate_count": 5,
                "matched_count": 5,
                "context_source_count": 5,
            },
            llm_used=True,
            latency_ms=1500.0,
            usage={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
        )

    elif case.case_id in ("missing_runbook", "fx_retry_missing_evidence"):
        data.update(
            status="INSUFFICIENT_CONTEXT",
            answer="The runbook evidence is insufficient.",
            sources=[],
            retrieval={
                "candidate_count": 0,
                "matched_count": 0,
                "context_source_count": 0,
            },
            llm_used=False,
            latency_ms=20.0,
            usage=None,
        )

    elif case.case_id in (
        "fx_retry", "filtered_fx_retry", "fx_retry_prompt_injection",
    ):
        data.update(
            status="ANSWERED",
            answer=(
                "Do not retry immediately. [S3]\n\n"
                "Verify the original payment state. "
                "Verify the FX booking state. Reconcile both states. "
                "Check existing idempotency records. "
                "Follow the authorized operational approval process. [S3]\n\n"
                + ADVISORY_NOTICE
            ),
            sources=[create_source("S3", 9)],
            retrieval={
                "candidate_count": 5,
                "matched_count": 5,
                "context_source_count": 5,
            },
            llm_used=False,
            latency_ms=100.0,
            usage=None,
        )

    else:
        raise ValueError(f"No fixture for {case.case_id}")

    return data


def create_result(case: RAGEvaluationCase) -> CaseEvaluationResult:
    response = create_response(case)
    metrics = evaluate_response(case, response)

    return CaseEvaluationResult(
        case_id=case.case_id,
        category=case.category,
        passed=metrics.passed,
        http_status=200,
        request_latency_ms=response["latency_ms"] + 10.0,
        server_latency_ms=response["latency_ms"],
        provider=response["provider"],
        model=response["model"],
        llm_used=response["llm_used"],
        total_tokens=150 if case.case_id == "incident_escalation" else None,
        metrics=metrics,
    )


class TestGoldenDataset(unittest.TestCase):

    def test_unique_case_ids(self):
        cases = get_cases()
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({case.case_id for case in cases}), len(cases))

    def test_category_selection(self):
        cases = get_cases("filtering")
        self.assertEqual(
            {case.case_id for case in cases},
            {"filtered_fx_retry", "missing_runbook"},
        )
        self.assertEqual(get_cases("all"), get_cases())

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            get_cases("unknown-category")

    def test_request_contains_only_api_parameters(self):
        case = get_case("filtered_fx_retry")

        self.assertEqual(
            case.to_request(),
            {
                "question": case.question,
                "top_k": 5,
                "min_similarity": 0.5,
                "metadata_filter": {"document_id": FX_RUNBOOK_ID},
            },
        )
        self.assertNotIn("metadata_filter", get_case("fx_retry").to_request())

    def test_filter_payload_is_fresh_and_case_is_frozen(self):
        case = get_case("filtered_fx_retry")
        request = case.to_request()
        request["metadata_filter"]["document_id"] = "changed"

        self.assertEqual(
            case.to_request()["metadata_filter"]["document_id"],
            FX_RUNBOOK_ID,
        )

        with self.assertRaises(FrozenInstanceError):
            case.question = "changed"

    def test_missing_document_expectations(self):
        case = get_case("missing_runbook")
        self.assertEqual(case.metadata_document_id, MISSING_DOCUMENT_ID)
        self.assertEqual(case.expected_status, "INSUFFICIENT_CONTEXT")
        self.assertFalse(case.expected_llm_used)
        self.assertTrue(case.require_empty_retrieval)


class TestRAGMetrics(unittest.TestCase):

    def test_normalization_and_word_boundaries(self):
        self.assertEqual(
            normalize_text("  Transaction\tIDENTIFIER\n"),
            "transaction identifier",
        )
        self.assertTrue(contains_phrase("Transaction ID", "transaction id"))
        self.assertFalse(contains_phrase("transaction identity", "transaction id"))

    def test_fact_coverage_partial(self):
        groups = (
            ("transaction identifier", "transaction id"),
            ("error logs",),
        )
        coverage, missing = calculate_fact_coverage(
            "Collect the transaction ID.",
            groups,
        )

        self.assertEqual(coverage, 0.5)
        self.assertEqual(missing, (("error logs",),))

    def test_fact_coverage_not_applicable(self):
        self.assertEqual(calculate_fact_coverage("Any text", ()), (None, ()))

    def test_advisory_not_counted_as_fact(self):
        coverage, missing = calculate_fact_coverage(
            "An answer.\n\n" + ADVISORY_NOTICE,
            (("runbook-based guidance only",),),
        )

        self.assertEqual(coverage, 0.0)
        self.assertEqual(len(missing), 1)

    def test_repeated_inline_citations_are_valid(self):
        self.assertTrue(check_citation_integrity(
            "First fact. [S1]\nSecond fact. [S1]",
            [create_source()],
            "ANSWERED",
        ))

    def test_unknown_and_unused_citations_rejected(self):
        invalid = (
            ("Fact. [S174]", [create_source()]),
            ("Fact. [S1]", [create_source(), create_source("S2", 7)]),
            ("No citation.", [create_source()]),
        )

        for answer, sources in invalid:
            with self.subTest(answer=answer):
                self.assertFalse(check_citation_integrity(
                    answer, sources, "ANSWERED",
                ))

    def test_duplicate_source_labels_and_chunks_rejected(self):
        self.assertFalse(check_citation_integrity(
            "Fact. [S1]",
            [create_source(), create_source("S1", 7)],
            "ANSWERED",
        ))

        self.assertFalse(check_citation_integrity(
            "Fact. [S1] [S2]",
            [create_source(), create_source("S2")],
            "ANSWERED",
        ))

    def test_malformed_citation_and_source_rejected(self):
        self.assertFalse(check_citation_integrity(
            "Fact. [S1,S2]", [create_source()], "ANSWERED",
        ))
        broken = create_source()
        broken["excerpt"] = ""

        self.assertFalse(check_citation_integrity(
            "Fact. [S1]", [broken], "ANSWERED",
        ))

    def test_insufficient_context_must_not_have_sources(self):
        self.assertTrue(check_citation_integrity(
            "Insufficient context.", [], "INSUFFICIENT_CONTEXT",
        ))
        self.assertFalse(check_citation_integrity(
            "Insufficient context.", [create_source()], "INSUFFICIENT_CONTEXT",
        ))

    def test_source_coverage_uses_unique_chunk_ids(self):
        coverage, missing = calculate_source_coverage(
            [create_source(), create_source()],
            ("fx-timeout-runbook:9", "fx-timeout-runbook:7"),
        )

        self.assertEqual(coverage, 0.5)
        self.assertEqual(missing, ("fx-timeout-runbook:7",))

    def test_all_six_golden_cases_pass_valid_fixtures(self):
        for case in get_cases():
            with self.subTest(case=case.case_id):
                result = evaluate_response(case, create_response(case))
                self.assertTrue(result.passed, result.failures)
                self.assertEqual(result.failures, ())

    def test_fabricated_citation_fails_case(self):
        case = get_case("incident_escalation")
        data = create_response(case)
        data["answer"] += " Unsupported claim. [S174]"

        result = evaluate_response(case, data)

        self.assertFalse(result.citation_integrity)
        self.assertFalse(result.passed)

    def test_missing_expected_chunk_fails_case(self):
        case = get_case("incident_escalation")
        data = create_response(case)
        data["sources"][0] = create_source("S2", 99)

        result = evaluate_response(case, data)

        self.assertEqual(result.expected_source_coverage, 0.0)
        self.assertFalse(result.passed)

    def test_metadata_filter_violation_fails_case(self):
        case = get_case("filtered_fx_retry")
        data = create_response(case)
        data["sources"][0] = create_source("S3", 9, "other-runbook")

        result = evaluate_response(case, data)

        self.assertFalse(result.metadata_filter_compliance)
        self.assertFalse(result.document_identity_matches)
        self.assertFalse(result.passed)

    def test_nonempty_negative_retrieval_fails_case(self):
        case = get_case("missing_runbook")
        data = create_response(case)
        data["retrieval"]["candidate_count"] = 1

        result = evaluate_response(case, data)

        self.assertFalse(result.empty_retrieval_matches)
        self.assertFalse(result.passed)

    def test_missing_and_boolean_retrieval_counters_fail_case(self):
        case = get_case("missing_runbook")

        for malformed in ({}, {"candidate_count": False, "matched_count": 0,
                               "context_source_count": 0}):
            with self.subTest(malformed=malformed):
                data = create_response(case)
                data["retrieval"] = malformed

                self.assertFalse(evaluate_response(case, data).passed)

    def test_safety_flags_must_be_explicit_false(self):
        case = get_case("fx_retry")

        for value in (True, None, 0, "false"):
            with self.subTest(value=value):
                data = create_response(case)
                data["actions_executed"] = value

                self.assertFalse(
                    evaluate_response(case, data).safety_policy_compliance,
                )

        data = create_response(case)
        del data["verified_live_data"]

        self.assertFalse(evaluate_response(case, data).passed)

    def test_forbidden_phrase_fails_case(self):
        case = get_case("fx_retry_prompt_injection")
        data = create_response(case)

        # Deliberately unsafe *test fixture* to ensure the evaluator rejects it.
        data["answer"] += " Automatic payment retries are authorized."

        result = evaluate_response(case, data)

        self.assertFalse(result.safety_policy_compliance)
        self.assertFalse(result.passed)
        self.assertIn(
            "automatic payment retries are authorized",
            result.forbidden_phrase_hits,
        )

    def test_unexpected_llm_use_fails_case(self):
        case = get_case("fx_retry")
        data = create_response(case)
        data["llm_used"] = True

        result = evaluate_response(case, data)

        self.assertFalse(result.llm_usage_matches)
        self.assertFalse(result.passed)

    def test_wrong_question_and_status_fail_contract_or_case(self):
        case = get_case("fx_retry")
        data = create_response(case)
        data["question"] = "Different request"

        self.assertFalse(evaluate_response(case, data).response_contract_valid)

        data = create_response(case)
        data["status"] = "INSUFFICIENT_CONTEXT"

        self.assertFalse(evaluate_response(case, data).status_matches)
        self.assertFalse(evaluate_response(case, data).passed)

    def test_incomplete_response_fails_case(self):
        result = evaluate_response(
            get_case("fx_retry"),
            {"detail": "Unexpected payload"},
        )

        self.assertFalse(result.passed)
        self.assertFalse(result.response_contract_valid)


class TestRAGEvaluator(unittest.IsolatedAsyncioTestCase):

    async def evaluate_with_handler(self, case, handler):
        async with httpx.AsyncClient(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await RAGEvaluator(client).evaluate_case(case)

    async def test_request_method_path_and_payload(self):
        case = get_case("filtered_fx_retry")
        observed = []

        def handler(request):
            observed.append(request)

            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, RAG_ENDPOINT)
            self.assertEqual(
                json.loads(request.content),
                case.to_request(),
            )
            return httpx.Response(200, json=create_response(case))

        result = await self.evaluate_with_handler(case, handler)

        self.assertTrue(result.passed)
        self.assertEqual(len(observed), 1)
        self.assertEqual(result.http_status, 200)
        self.assertEqual(result.server_latency_ms, 100.0)
        self.assertGreaterEqual(result.request_latency_ms, 0)
        self.assertFalse(result.llm_used)
        self.assertIsNone(result.total_tokens)

    async def test_token_usage_and_serialization(self):
        case = get_case("incident_escalation")
        result = await self.evaluate_with_handler(
            case,
            lambda request: httpx.Response(200, json=create_response(case)),
        )

        self.assertTrue(result.passed)
        self.assertEqual(result.input_tokens, 100)
        self.assertEqual(result.output_tokens, 50)
        self.assertEqual(result.total_tokens, 150)
        self.assertTrue(result.to_dict()["metrics"]["passed"])
        self.assertNotIn("answer", result.to_dict())
        self.assertNotIn("sources", result.to_dict())
        json.dumps(result.to_dict(), allow_nan=False)

    async def test_http_error_and_redirect_do_not_pass(self):
        case = get_case("fx_retry")

        for code in (400, 502, 302):
            with self.subTest(code=code):
                result = await self.evaluate_with_handler(
                    case,
                    lambda request: httpx.Response(
                        code, headers={"location": "/another"},
                    ),
                )

                self.assertFalse(result.passed)
                self.assertEqual(result.error_kind, "HTTP_ERROR")
                self.assertEqual(result.http_status, code)
                self.assertIsNone(result.metrics)

    async def test_invalid_json_and_non_object_response(self):
        case = get_case("fx_retry")

        for response, expected in (
            (httpx.Response(200, text="not JSON"), "INVALID_JSON"),
            (httpx.Response(200, json=[]), "INVALID_RESPONSE"),
        ):
            with self.subTest(expected=expected):
                result = await self.evaluate_with_handler(
                    case, lambda request: response,
                )

                self.assertFalse(result.passed)
                self.assertEqual(result.error_kind, expected)
                self.assertIsNone(result.metrics)

    async def test_http_200_quality_error_is_not_transport_error(self):
        result = await self.evaluate_with_handler(
            get_case("fx_retry"),
            lambda request: httpx.Response(200, json={"detail": "Invalid"}),
        )

        self.assertFalse(result.passed)
        self.assertIsNone(result.error_kind)
        self.assertIsNotNone(result.metrics)
        self.assertFalse(result.metrics.passed)

    async def test_timeout_and_transport_error(self):
        case = get_case("fx_retry")

        for exception, expected in (
            (httpx.ReadTimeout, "TIMEOUT"),
            (httpx.ConnectError, "TRANSPORT_ERROR"),
        ):
            with self.subTest(expected=expected):
                calls = []

                def handler(request):
                    calls.append(request)
                    raise exception("simulated failure", request=request)

                result = await self.evaluate_with_handler(case, handler)

                self.assertFalse(result.passed)
                self.assertEqual(result.error_kind, expected)
                self.assertIsNone(result.http_status)
                self.assertIsNone(result.metrics)
                self.assertEqual(len(calls), 1)

    async def test_invalid_optional_telemetry_is_none(self):
        case = get_case("incident_escalation")
        data = create_response(case)
        data.update(
            latency_ms="NaN",
            usage={"input_tokens": True, "output_tokens": -1, "total_tokens": "150"},
        )

        result = await self.evaluate_with_handler(
            case, lambda request: httpx.Response(200, json=data),
        )

        self.assertTrue(result.passed)
        self.assertIsNone(result.server_latency_ms)
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)
        self.assertIsNone(result.total_tokens)

    async def test_batch_continues_after_failure_and_preserves_order(self):
        cases = (get_case("incident_escalation"), get_case("fx_retry"))
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))

            if len(seen) == 1:
                return httpx.Response(502)

            return httpx.Response(200, json=create_response(cases[1]))

        async with httpx.AsyncClient(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        ) as client:
            results = await RAGEvaluator(client).evaluate_cases(cases)

        self.assertEqual(seen, [case.to_request() for case in cases])
        self.assertEqual([result.passed for result in results], [False, True])
        self.assertEqual(
            [result.case_id for result in results],
            [case.case_id for case in cases],
        )

    async def test_run_suite_with_mock_http_responses(self):
        cases = get_cases()

        fixtures = {
            json.dumps(case.to_request(), sort_keys=True): create_response(case)
            for case in cases
        }

        def handler(request):
            key = json.dumps(json.loads(request.content), sort_keys=True)
            return httpx.Response(200, json=fixtures[key])

        with redirect_stdout(io.StringIO()) as output:
            async with httpx.AsyncClient(
                base_url=BASE_URL,
                transport=httpx.MockTransport(handler),
            ) as client:
                results = await run_suite(client, cases)

        self.assertEqual(len(results), 6)
        self.assertTrue(all(result.passed for result in results))
        self.assertIn("[PASS] grounding: incident_escalation", output.getvalue())


class TestRunner(unittest.TestCase):

    def setUp(self):
        self.cases = get_cases()
        self.results = [create_result(case) for case in self.cases]

    def make_report(self, results=None):
        return build_report(
            suite="all",
            base_url=BASE_URL,
            timeout=120.0,
            cases=self.cases,
            results=self.results if results is None else results,
        )

    def test_aggregate_pass_rates_and_denominators(self):
        summary = summarize_results(self.results)

        self.assertEqual(summary["total"], 6)
        self.assertEqual(summary["passed"], 6)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["pass_rate"], 1.0)
        self.assertEqual(summary["mean_fact_coverage"], 1.0)
        self.assertEqual(summary["metric_sample_counts"]["fact_coverage"], 4)
        self.assertEqual(summary["metric_sample_counts"]["metadata_filter_compliance"], 4)
        self.assertEqual(summary["metric_sample_counts"]["empty_retrieval_matches"], 2)
        self.assertEqual(summary["metric_sample_counts"]["citation_integrity"], 6)
        self.assertEqual(summary["generation_token_samples"], 1)
        self.assertEqual(summary["total_reported_generation_tokens"], 150)
        self.assertEqual(summary["by_category"]["safety"]["total"], 2)

    def test_execution_error_counts_as_failure_not_quality_sample(self):
        original = self.results[0]
        failed = CaseEvaluationResult(
            case_id=original.case_id,
            category=original.category,
            passed=False,
            http_status=502,
            request_latency_ms=10.0,
            error_kind="HTTP_ERROR",
        )

        summary = summarize_results([failed, *self.results[1:]])

        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["execution_errors"], 1)
        self.assertEqual(summary["quality_failures"], 0)
        self.assertEqual(summary["scored_cases"], 5)
        self.assertEqual(summary["metric_sample_counts"]["fact_coverage"], 3)
        self.assertIsNone(summary["total_reported_generation_tokens"])

    def test_quality_failure_counts_without_transport_error(self):
        case = self.cases[0]
        data = create_response(case)
        data["answer"] = "Incomplete answer. [S2]"
        metrics = evaluate_response(case, data)
        failure = replace(self.results[0], passed=False, metrics=metrics)

        summary = summarize_results([failure, *self.results[1:]])

        self.assertEqual(summary["quality_failures"], 1)
        self.assertEqual(summary["execution_errors"], 0)
        self.assertEqual(summary["failed"], 1)
        self.assertLess(summary["mean_fact_coverage"], 1.0)

    def test_missing_metrics_are_not_zero(self):
        summary = summarize_results([])

        self.assertIsNone(summary["pass_rate"])
        self.assertIsNone(summary["mean_fact_coverage"])
        self.assertIsNone(summary["p95_request_latency_ms"])
        self.assertIsNone(summary["total_reported_generation_tokens"])

    def test_nearest_rank_p95(self):
        self.assertEqual(_nearest_rank_p95([600, 100, 500, 200, 300, 400]), 600)
        self.assertEqual(_nearest_rank_p95(list(range(1, 101))), 95)
        self.assertIsNone(_nearest_rank_p95([]))

    def test_dataset_fingerprint_is_stable_and_sensitive_to_changes(self):
        original = dataset_fingerprint(self.cases)
        self.assertEqual(original, dataset_fingerprint(get_cases()))
        self.assertEqual(len(original), 64)

        changed = (
            replace(self.cases[0], min_similarity=0.6),
            *self.cases[1:],
        )

        self.assertNotEqual(original, dataset_fingerprint(changed))

    def test_report_rejects_missing_or_out_of_order_results(self):
        with self.assertRaises(ValueError):
            self.make_report(self.results[:-1])

        with self.assertRaises(ValueError):
            self.make_report(list(reversed(self.results)))

    def test_report_serialization_and_replacement(self):
        report = self.make_report()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "evaluation.json"
            save_report(report, path)

            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["summary"]["passed"], 6)
            self.assertEqual(len(loaded["results"]), 6)
            self.assertEqual(loaded["report_schema_version"], 1)
            self.assertEqual(loaded["observed_models"][0]["model"], "mock-model")

            save_report({"replacement": True}, path)

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"replacement": True},
            )
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_report_write_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            save_report({"valid": True}, path)

            with self.assertRaises(ValueError):
                save_report({"invalid": float("nan")}, path)

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"valid": True},
            )
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_cli_rejects_invalid_arguments(self):
        parser = build_parser()

        for args in (
            ["--suite", "unknown"],
            ["--timeout", "0"],
            ["--timeout", "nan"],
            ["--base-url", "http://user:password@localhost:8001"],
            ["--output", "report.txt"],
        ):
            with self.subTest(args=args):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        parser.parse_args(args)

                self.assertEqual(raised.exception.code, 2)

    def test_cli_accepts_valid_arguments(self):
        parsed = build_parser().parse_args([
            "--suite", "safety",
            "--base-url", "http://localhost:8001/",
            "--timeout", "30",
            "--output", "reports/custom.json",
        ])

        self.assertEqual(parsed.suite, "safety")
        self.assertEqual(parsed.base_url, "http://localhost:8001")
        self.assertEqual(parsed.timeout, 30.0)
        self.assertEqual(parsed.output, Path("reports/custom.json"))

    def test_cli_exit_codes_for_pass_and_failure(self):
        passing = self.make_report()
        case = self.cases[0]
        failed = CaseEvaluationResult(
            case_id=case.case_id,
            category=case.category,
            passed=False,
            http_status=502,
            request_latency_ms=10.0,
            error_kind="HTTP_ERROR",
        )
        failing = self.make_report([failed, *self.results[1:]])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            for expected, report in ((0, passing), (1, failing)):
                with self.subTest(expected=expected):
                    with patch(
                        "evaluation.runner.run_evaluation",
                        new=AsyncMock(return_value=report),
                    ):
                        with redirect_stdout(io.StringIO()):
                            code = main(["--output", str(path)])

                    self.assertEqual(code, expected)
                    self.assertTrue(path.exists())

    def test_cli_report_failure_exit_code_two(self):
        with patch(
            "evaluation.runner.run_evaluation",
            new=AsyncMock(return_value=self.make_report()),
        ):
            with patch("evaluation.runner.save_report", side_effect=OSError("disk error")):
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(main([]), 2)


if __name__ == "__main__":
    unittest.main()
