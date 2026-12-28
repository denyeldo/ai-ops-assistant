import asyncio
import unittest

from types import SimpleNamespace

from unittest.mock import (
    AsyncMock,
    MagicMock,
)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from pydantic import ValidationError

from app.schemas.chat import ChatRequest

from app.schemas.tool_incident import (
    ToolExecutionRecord,
    ToolEvidence,
    ToolIncidentResponse,
)

from app.tools.tool_executor import ToolExecutor

from app.chains.tool_incident_chain import (
    ToolIncidentChain,
    ToolIncidentChainResult,
    ToolIncidentChainError,
)

from app.services.tool_incident_service import (
    ToolIncidentService,
    ToolIncidentAnalysisError,
    ToolIncidentAnalysisTimeoutError,
)

from app.controllers.tool_incident_controller import (
    router,
)


# Common test helpers


def create_request(
    service_name="payment-service",
    environment="production",
):

    return ChatRequest(
        message="Investigate FX service timeout",
        service_name=service_name,
        environment=environment,
    )


def create_tool_call(
    name="get_service_health",
    call_id="call_001",
    arguments=None,
):

    if arguments is None:

        arguments = {
            "service_name": "fx-service",
            "environment": "production",
        }

    return {
        "name": name,
        "id": call_id,
        "args": arguments,
        "type": "tool_call",
    }


def create_tool_message(
    *tool_calls,
):

    return AIMessage(
        content="",
        tool_calls=list(tool_calls),
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )


def create_final_message():

    return AIMessage(
        content=(
            "Incident investigation completed."
        ),
        usage_metadata={
            "input_tokens": 150,
            "output_tokens": 30,
            "total_tokens": 180,
        },
    )


def create_chain(
    responses,
):

    mock_model = MagicMock()

    bound_model = MagicMock()

    mock_model.bind_tools.return_value = (
        bound_model
    )

    bound_model.ainvoke = AsyncMock(
        side_effect=list(responses)
    )

    mock_model.ainvoke = AsyncMock(
        side_effect=list(responses)
    )

    llm_client = SimpleNamespace(
        chat_model=mock_model,
    )

    chain = ToolIncidentChain(
        llm_client=llm_client,
        tool_executor=ToolExecutor(),
    )

    return (
        chain,
        bound_model,
        mock_model,
    )


def create_evidence():

    return ToolEvidence(
        evidence_id="E1",
        tool_call_id="call_001",
        tool_name="get_service_health",
        result={
            "service_name": "fx-service",
            "environment": "production",
            "lookup_status": "FOUND",
            "data_source": "SIMULATED",
            "verified_live_data": False,
            "data": {
                "status": "DEGRADED",
                "latency_ms": 3500,
            },
        },
    )


def create_response(
    **overrides,
):

    data = {
        "request_id": "TEST-001",
        "message": "Incident investigation completed",
        "service_name": "payment-service",
        "environment": "production",
        "provider": "mock",
        "model": "mock-model",
        "latency_ms": 10.5,
        "llm_calls": 1,
    }

    data.update(overrides)

    return ToolIncidentResponse(
        **data
    )


def create_service(
    chain,
    timeout=2.0,
):

    settings = SimpleNamespace(
        llm_provider="mock",
        llm_model="mock-model",
        llm_timeout=timeout,
    )

    return ToolIncidentService(
        settings=settings,
        tool_incident_chain=chain,
    )


# Test tool executor


class TestToolExecutor(
    unittest.IsolatedAsyncioTestCase
):

    async def test_successful_execution(self):

        executor = ToolExecutor()

        result = await executor.execute(
            tool_name="get_service_health",
            arguments={
                "service_name": "fx-service",
                "environment": "production",
            },
            request=create_request(),
        )

        self.assertEqual(
            result.status,
            "SUCCESS",
        )

        self.assertEqual(
            result.data["lookup_status"],
            "FOUND",
        )

        self.assertFalse(
            result.data["verified_live_data"]
        )

    async def test_rejected_tool_requests(self):

        executor = ToolExecutor()

        cases = [

            (
                "restart_service",
                {},
                "UNKNOWN_TOOL",
            ),

            (
                "get_recent_errors",
                {
                    "service_name": "payment-service",
                    "environment": "production",
                    "limit": 100,
                },
                "INVALID_ARGUMENTS",
            ),

            (
                "get_service_health",
                {
                    "service_name": "fx-service",
                    "environment": "production",
                    "unexpected": True,
                },
                "INVALID_ARGUMENTS",
            ),

            (
                "get_service_health",
                {
                    "service_name": "account-service",
                    "environment": "production",
                },
                "SCOPE_VIOLATION",
            ),

            (
                "get_service_health",
                {
                    "service_name": "fx-service",
                    "environment": "staging",
                },
                "SCOPE_VIOLATION",
            ),
        ]

        for name, arguments, expected in cases:

            with self.subTest(
                tool=name,
                error=expected,
            ):

                result = await executor.execute(
                    tool_name=name,
                    arguments=arguments,
                    request=create_request(),
                )

                self.assertEqual(
                    result.status,
                    "REJECTED",
                )

                self.assertEqual(
                    result.error_code,
                    expected,
                )

                self.assertIsNone(
                    result.data
                )

    async def test_missing_scope(self):

        executor = ToolExecutor()

        result = await executor.execute(
            tool_name="get_service_health",
            arguments={
                "service_name": "fx-service",
                "environment": "production",
            },
            request=create_request(
                service_name=None,
                environment=None,
            ),
        )

        self.assertEqual(
            result.error_code,
            "SCOPE_NOT_AVAILABLE",
        )

    async def test_service_not_found(self):

        executor = ToolExecutor()

        result = await executor.execute(
            tool_name="get_service_health",
            arguments={
                "service_name": "unknown-service",
                "environment": "production",
            },
            request=create_request(
                service_name="unknown-service"
            ),
        )

        self.assertEqual(
            result.status,
            "SUCCESS",
        )

        self.assertEqual(
            result.data["lookup_status"],
            "NOT_FOUND",
        )

        self.assertIsNone(
            result.data["data"]
        )

    async def test_known_service_without_errors(self):

        executor = ToolExecutor()

        result = await executor.execute(
            tool_name="get_recent_errors",
            arguments={
                "service_name": "account-service",
                "environment": "production",
            },
            request=create_request(
                service_name="account-service"
            ),
        )

        self.assertEqual(
            result.data["lookup_status"],
            "FOUND",
        )

        self.assertEqual(
            result.data["error_count"],
            0,
        )

        self.assertEqual(
            result.data["errors"],
            [],
        )


# Test tool-calling chain


class TestToolIncidentChain(
    unittest.IsolatedAsyncioTestCase
):

    async def test_successful_tool_loop(self):

        chain, bound_model, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call()
                ),
                create_final_message(),
            ]
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertEqual(
            result.llm_calls,
            2,
        )

        self.assertEqual(
            len(result.tool_executions),
            1,
        )

        self.assertEqual(
            len(result.evidence),
            1,
        )

        self.assertEqual(
            result.evidence[0].evidence_id,
            "E1",
        )

        self.assertEqual(
            result.usage.total_tokens,
            300,
        )

        messages = (
            bound_model.ainvoke.call_args.args[0]
        )

        self.assertIsInstance(
            messages[-2],
            AIMessage,
        )

        self.assertIsInstance(
            messages[-1],
            ToolMessage,
        )

        self.assertEqual(
            messages[-1].tool_call_id,
            "call_001",
        )

    async def test_multiple_tools_in_one_round(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call(),

                    create_tool_call(
                        name="get_recent_errors",
                        call_id="call_002",
                        arguments={
                            "service_name": "payment-service",
                            "environment": "production",
                        },
                    ),
                ),
                create_final_message(),
            ]
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertEqual(
            result.llm_calls,
            2,
        )

        self.assertEqual(
            len(result.tool_executions),
            2,
        )

        self.assertEqual(
            len(result.evidence),
            2,
        )

        self.assertEqual(
            result.evidence[1].evidence_id,
            "E2",
        )

    async def test_rejected_tool_has_no_evidence(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call(
                        name="restart_service",
                        arguments={},
                    )
                ),
                create_final_message(),
            ]
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertEqual(
            result.tool_executions[0].status,
            "REJECTED",
        )

        self.assertEqual(
            result.tool_executions[0].error_code,
            "UNKNOWN_TOOL",
        )

        self.assertEqual(
            len(result.evidence),
            0,
        )

    async def test_missing_scope_disables_tools(self):

        chain, bound_model, model = create_chain(
            [
                create_final_message()
            ]
        )

        result = await chain.analyze(
            create_request(
                service_name=None,
                environment=None,
            )
        )

        bound_model.ainvoke.assert_not_awaited()

        model.ainvoke.assert_awaited_once()

        self.assertEqual(
            len(result.tool_executions),
            0,
        )

    async def test_missing_lookup_has_no_evidence(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call(
                        arguments={
                            "service_name": "unknown-service",
                            "environment": "production",
                        }
                    )
                ),
                create_final_message(),
            ]
        )

        result = await chain.analyze(
            create_request(
                service_name="unknown-service"
            )
        )

        self.assertEqual(
            result.tool_executions[0].lookup_status,
            "NOT_FOUND",
        )

        self.assertEqual(
            len(result.evidence),
            0,
        )

    async def test_missing_token_usage(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call()
                ),

                AIMessage(
                    content="Analysis completed"
                ),
            ]
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertIsNone(
            result.usage
        )

    async def test_duplicate_tool_call_id(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call()
                ),

                create_tool_message(
                    create_tool_call()
                ),
            ]
        )

        with self.assertRaisesRegex(
            ToolIncidentChainError,
            "Duplicate tool call ID",
        ):

            await chain.analyze(
                create_request()
            )

    async def test_maximum_tool_rounds(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call()
                ),

                create_tool_message(
                    create_tool_call(
                        call_id="call_002"
                    )
                ),
            ]
        )

        chain.MAX_TOOL_ROUNDS = 1

        with self.assertRaisesRegex(
            ToolIncidentChainError,
            "Maximum tool rounds exceeded",
        ):

            await chain.analyze(
                create_request()
            )

    async def test_maximum_total_tool_calls(self):

        chain, _, _ = create_chain(
            [
                create_tool_message(
                    create_tool_call(),

                    create_tool_call(
                        call_id="call_002"
                    ),
                )
            ]
        )

        chain.MAX_TOTAL_TOOL_CALLS = 1

        with self.assertRaisesRegex(
            ToolIncidentChainError,
            "Maximum total tool calls exceeded",
        ):

            await chain.analyze(
                create_request()
            )

    async def test_truncated_response(self):

        chain, _, _ = create_chain(
            [
                AIMessage(
                    content="Incomplete response",
                    response_metadata={
                        "done_reason": "length",
                    },
                )
            ]
        )

        with self.assertRaisesRegex(
            ToolIncidentChainError,
            "Model response was truncated",
        ):

            await chain.analyze(
                create_request()
            )


# Test evidence validation


class TestEvidenceSchema(unittest.TestCase):

    def test_rejected_execution_cannot_have_evidence(self):

        with self.assertRaises(
            ValidationError
        ):

            ToolExecutionRecord(
                tool_call_id="call_001",
                tool_name="get_service_health",
                status="REJECTED",
                latency_ms=0.5,
                error_code="SCOPE_VIOLATION",
                evidence_id="E1",
            )

    def test_orphan_evidence_rejected(self):

        with self.assertRaises(
            ValidationError
        ):

            create_response(
                evidence=[
                    create_evidence()
                ]
            )

    def test_mismatched_evidence_rejected(self):

        execution = ToolExecutionRecord(
            tool_call_id="call_002",
            tool_name="get_service_health",
            status="SUCCESS",
            latency_ms=0.5,
            lookup_status="FOUND",
            evidence_id="E1",
        )

        with self.assertRaises(
            ValidationError
        ):

            create_response(
                tool_executions=[
                    execution
                ],
                evidence=[
                    create_evidence()
                ],
            )


# Test service layer


class TestToolIncidentService(
    unittest.IsolatedAsyncioTestCase
):

    async def test_successful_analysis(self):

        chain = AsyncMock()

        chain.analyze.return_value = (
            ToolIncidentChainResult(
                message="Analysis completed",
                usage=None,
                llm_calls=1,
                tool_executions=[],
                evidence=[],
            )
        )

        service = create_service(
            chain
        )

        response = await service.analyze(
            create_request()
        )

        self.assertEqual(
            response.answer_mode,
            "ADVISORY_ONLY",
        )

        self.assertEqual(
            response.llm_calls,
            1,
        )

        self.assertFalse(
            response.actions_executed
        )

        self.assertTrue(
            response.request_id
        )

    async def test_chain_failure(self):

        chain = AsyncMock()

        chain.analyze.side_effect = (
            ToolIncidentChainError(
                "Tool execution limit exceeded"
            )
        )

        service = create_service(
            chain
        )

        with self.assertRaises(
            ToolIncidentAnalysisError
        ):

            await service.analyze(
                create_request()
            )

    async def test_service_timeout(self):

        async def slow_analysis(request):

            await asyncio.sleep(1)

        chain = AsyncMock()

        chain.analyze.side_effect = (
            slow_analysis
        )

        service = create_service(
            chain,
            timeout=0.01,
        )

        with self.assertRaises(
            ToolIncidentAnalysisTimeoutError
        ):

            await service.analyze(
                create_request()
            )


# Test REST controller


class TestToolIncidentController(unittest.TestCase):

    def setUp(self):

        self.app = FastAPI()

        self.app.include_router(
            router
        )

        self.service = AsyncMock()

        self.service.analyze.return_value = (
            create_response()
        )

        self.app.state.tool_incident_service = (
            self.service
        )

        self.client = TestClient(
            self.app
        )

    def tearDown(self):

        self.client.close()

    def test_successful_response(self):

        response = self.client.post(
            "/api/v1/incidents/investigate",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json()["answer_mode"],
            "ADVISORY_ONLY",
        )

        self.assertFalse(
            response.json()["actions_executed"]
        )

    def test_invalid_request(self):

        response = self.client.post(
            "/api/v1/incidents/investigate",
            json={
                "message": "x",
            },
        )

        self.assertEqual(
            response.status_code,
            422,
        )

    def test_model_failure(self):

        self.service.analyze.side_effect = (
            ToolIncidentAnalysisError(
                "Model failure"
            )
        )

        response = self.client.post(
            "/api/v1/incidents/investigate",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            502,
        )

    def test_service_unavailable(self):

        self.app.state.tool_incident_service = None

        response = self.client.post(
            "/api/v1/incidents/investigate",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            503,
        )

    def test_timeout_response(self):

        self.service.analyze.side_effect = (
            ToolIncidentAnalysisTimeoutError(
                "Timeout"
            )
        )

        response = self.client.post(
            "/api/v1/incidents/investigate",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            504,
        )


if __name__ == "__main__":

    unittest.main()
