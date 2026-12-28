import asyncio
import logging

from time import perf_counter
from uuid import uuid4

from app.config.settings import Settings

from app.schemas.chat import ChatRequest
from app.schemas.incident import IncidentAnalysisResponse

from app.chains.structured_incident_chain import (
    StructuredIncidentChain,
    StructuredOutputError,
)


logger = logging.getLogger(__name__)


class StructuredIncidentAnalysisError(RuntimeError):
    pass


class StructuredIncidentAnalysisTimeoutError(
    StructuredIncidentAnalysisError
):
    pass


class IncidentAnalysisService:

    def __init__(
        self,
        settings: Settings,
        structured_incident_chain: StructuredIncidentChain,
    ):

        self.settings = settings

        self.structured_incident_chain = (
            structured_incident_chain
        )

    async def analyze(
        self,
        request: ChatRequest,
    ) -> IncidentAnalysisResponse:

        request_id = str(uuid4())

        start_time = perf_counter()

        logger.info(
            "Structured incident analysis started "
            "request_id=%s",
            request_id,
        )

        try:

            async with asyncio.timeout(
                self.settings.llm_timeout
            ):

                result = await (
                    self.structured_incident_chain.analyze(
                        request
                    )
                )

        except TimeoutError as exc:

            logger.warning(
                "Incident analysis timed out "
                "request_id=%s",
                request_id,
            )

            raise StructuredIncidentAnalysisTimeoutError(
                "Incident analysis timed out"
            ) from exc

        except StructuredOutputError as exc:

            logger.warning(
                "Invalid structured output "
                "request_id=%s",
                request_id,
            )

            raise StructuredIncidentAnalysisError(
                "Model returned invalid structured output"
            ) from exc

        except Exception as exc:

            logger.error(
                "Incident analysis failed "
                "request_id=%s error_type=%s",
                request_id,
                type(exc).__name__,
            )

            raise StructuredIncidentAnalysisError(
                "Incident analysis failed"
            ) from exc

        latency_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        response = IncidentAnalysisResponse(
            request_id=request_id,
            service_name=request.service_name,
            environment=request.environment,
            analysis=result.analysis,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            latency_ms=latency_ms,
            usage=result.usage,
            severity="UNKNOWN",
            answer_mode="ADVISORY_ONLY",
            verified_live_data=False,
            actions_executed=False,
        )

        logger.info(
            "Structured incident analysis completed "
            "request_id=%s latency_ms=%.2f",
            request_id,
            latency_ms,
        )

        return response
