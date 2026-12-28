import asyncio
import unittest

from types import SimpleNamespace

from unittest.mock import (
    AsyncMock,
    MagicMock,
)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from pydantic import ValidationError

from app.schemas.chat import ChatRequest
from app.schemas.incident import IncidentAnalysis

from app.chains.structured_incident_chain import (
    StructuredIncidentChain,
    StructuredIncidentChainResult,
    StructuredOutputError,
)

from app.services.incident_analysis_service import (
    IncidentAnalysisService,
    StructuredIncidentAnalysisError,
    StructuredIncidentAnalysisTimeoutError,
)

from app.controllers.incident_controller import (
    router,
)


def create_analysis():

    return IncidentAnalysis(
        incident_summary="FX service request timed out",
        category="DOWNSTREAM_TIMEOUT",
        possible_causes=[
            "High downstream latency",
        ],
        recommended_checks=[
            "Review FX service logs",
        ],
        missing_information=[
            "Correlation ID",
        ],
    )


def create_request():

    return ChatRequest(
        message="Investigate FX service timeout",
        service_name="payment-service",
        environment="production",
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

    return IncidentAnalysisService(
        settings=settings,
        structured_incident_chain=chain,
    )


class TestIncidentSchema(unittest.TestCase):

    def test_valid_schema(self):

        analysis = create_analysis()

        self.assertEqual(
            analysis.category,
            "DOWNSTREAM_TIMEOUT",
        )

    def test_invalid_category(self):

        data = create_analysis().model_dump()

        data["category"] = "INVALID_CATEGORY"

        with self.assertRaises(ValidationError):

            IncidentAnalysis.model_validate(
                data
            )

    def test_missing_required_field(self):

        data = create_analysis().model_dump()

        del data["incident_summary"]

        with self.assertRaises(ValidationError):

            IncidentAnalysis.model_validate(
                data
            )

    def test_extra_field_rejected(self):

        data = create_analysis().model_dump()

        data["invented_status"] = "SUCCESS"

        with self.assertRaises(ValidationError):

            IncidentAnalysis.model_validate(
                data
            )

    def test_invalid_causes_type(self):

        data = create_analysis().model_dump()

        data["possible_causes"] = "Invalid string"

        with self.assertRaises(ValidationError):

            IncidentAnalysis.model_validate(
                data
            )

    def test_maximum_causes(self):

        data = create_analysis().model_dump()

        data["possible_causes"] = [
            "Cause"
        ] * 6

        with self.assertRaises(ValidationError):

            IncidentAnalysis.model_validate(
                data
            )


class TestStructuredChain(
    unittest.IsolatedAsyncioTestCase
):

    def create_chain(
        self,
        result,
    ):

        chat_model = MagicMock()

        chat_model.with_structured_output.return_value = (
            RunnableLambda(
                lambda _: result
            )
        )

        llm_client = SimpleNamespace(
            chat_model=chat_model,
        )

        chain = StructuredIncidentChain(
            llm_client=llm_client,
        )

        chat_model.with_structured_output.assert_called_once_with(
            IncidentAnalysis,
            method="json_schema",
            include_raw=True,
        )

        return chain

    async def test_successful_structured_output(self):

        analysis = create_analysis()

        raw = AIMessage(
            content=analysis.model_dump_json(),
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
        )

        chain = self.create_chain(
            {
                "raw": raw,
                "parsed": analysis,
                "parsing_error": None,
            }
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertIsInstance(
            result.analysis,
            IncidentAnalysis,
        )

        self.assertEqual(
            result.usage.total_tokens,
            150,
        )

    async def test_parsing_failure(self):

        chain = self.create_chain(
            {
                "raw": AIMessage(
                    content="Invalid output"
                ),
                "parsed": None,
                "parsing_error": ValueError(
                    "Invalid JSON"
                ),
            }
        )

        with self.assertRaises(
            StructuredOutputError
        ):

            await chain.analyze(
                create_request()
            )

    async def test_truncated_response(self):

        analysis = create_analysis()

        chain = self.create_chain(
            {
                "raw": AIMessage(
                    content=analysis.model_dump_json(),
                    response_metadata={
                        "done_reason": "length"
                    },
                ),
                "parsed": analysis,
                "parsing_error": None,
            }
        )

        with self.assertRaises(
            StructuredOutputError
        ):

            await chain.analyze(
                create_request()
            )

    async def test_missing_token_usage(self):

        analysis = create_analysis()

        chain = self.create_chain(
            {
                "raw": AIMessage(
                    content=analysis.model_dump_json()
                ),
                "parsed": analysis,
                "parsing_error": None,
            }
        )

        result = await chain.analyze(
            create_request()
        )

        self.assertIsNone(
            result.usage
        )


class TestIncidentAnalysisService(
    unittest.IsolatedAsyncioTestCase
):

    async def test_successful_analysis(self):

        chain = AsyncMock()

        chain.analyze.return_value = (
            StructuredIncidentChainResult(
                analysis=create_analysis(),
            )
        )

        service = create_service(
            chain
        )

        response = await service.analyze(
            create_request()
        )

        self.assertEqual(
            response.analysis.category,
            "DOWNSTREAM_TIMEOUT",
        )

        self.assertEqual(
            response.severity,
            "UNKNOWN",
        )

        self.assertFalse(
            response.verified_live_data
        )

        self.assertFalse(
            response.actions_executed
        )

        self.assertGreaterEqual(
            response.latency_ms,
            0,
        )

        self.assertTrue(
            response.request_id
        )

    async def test_invalid_output(self):

        chain = AsyncMock()

        chain.analyze.side_effect = (
            StructuredOutputError(
                "Invalid model output"
            )
        )

        service = create_service(
            chain
        )

        with self.assertRaises(
            StructuredIncidentAnalysisError
        ):

            await service.analyze(
                create_request()
            )

    async def test_timeout(self):

        async def slow_analysis(request):

            await asyncio.sleep(1)

        chain = AsyncMock()

        chain.analyze.side_effect = slow_analysis

        service = create_service(
            chain,
            timeout=0.01,
        )

        with self.assertRaises(
            StructuredIncidentAnalysisTimeoutError
        ):

            await service.analyze(
                create_request()
            )


class TestIncidentController(unittest.TestCase):

    def setUp(self):

        self.app = FastAPI()

        self.app.include_router(
            router
        )

        self.chain = AsyncMock()

        self.chain.analyze.return_value = (
            StructuredIncidentChainResult(
                analysis=create_analysis(),
            )
        )

        self.app.state.incident_analysis_service = (
            create_service(
                self.chain
            )
        )

        self.client = TestClient(
            self.app
        )

    def tearDown(self):

        self.client.close()

    def test_successful_response(self):

        response = self.client.post(
            "/api/v1/incidents/analyze",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        body = response.json()

        self.assertEqual(
            body["analysis"]["category"],
            "DOWNSTREAM_TIMEOUT",
        )

        self.assertFalse(
            body["actions_executed"]
        )

    def test_invalid_request(self):

        response = self.client.post(
            "/api/v1/incidents/analyze",
            json={
                "message": "x"
            },
        )

        self.assertEqual(
            response.status_code,
            422,
        )

    def test_model_failure(self):

        self.chain.analyze.side_effect = (
            StructuredOutputError(
                "Invalid model output"
            )
        )

        response = self.client.post(
            "/api/v1/incidents/analyze",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            502,
        )

    def test_service_unavailable(self):

        self.app.state.incident_analysis_service = None

        response = self.client.post(
            "/api/v1/incidents/analyze",
            json=create_request().model_dump(
                mode="json"
            ),
        )

        self.assertEqual(
            response.status_code,
            503,
        )

    def test_timeout_response(self):

        self.chain.analyze.side_effect = TimeoutError(
            "Timeout"
        )

        response = self.client.post(
            "/api/v1/incidents/analyze",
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
