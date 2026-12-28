import asyncio
import logging

from time import perf_counter
from uuid import uuid4

from app.config.settings import Settings

from app.schemas.chat import ChatRequest

from app.schemas.tool_incident import (
    ToolIncidentResponse,
)

from app.chains.tool_incident_chain import (
    ToolIncidentChain,
    ToolIncidentChainError,
)


logger = logging.getLogger(__name__)


class ToolIncidentAnalysisError(RuntimeError):
    pass


class ToolIncidentAnalysisTimeoutError(
    ToolIncidentAnalysisError
):
    pass


class ToolIncidentService:

    def __init__(
        self,
        settings: Settings,
        tool_incident_chain: ToolIncidentChain,
    ):

        self.settings = settings

        self.tool_incident_chain = tool_incident_chain

    async def analyze(
        self,
        request: ChatRequest,
    ) -> ToolIncidentResponse:

        request_id = str(uuid4())

        start_time = perf_counter()

        logger.info(
            "Tool incident analysis started "
            "request_id=%s",
            request_id,
        )

        try:

            async with asyncio.timeout(
                self.settings.llm_timeout
            ):

                result = await (
                    self.tool_incident_chain.analyze(
                        request
                    )
                )

            latency_ms = round(
                (perf_counter() - start_time) * 1000,
                2,
            )

            response = ToolIncidentResponse(
                request_id=request_id,
                message=result.message,
                service_name=request.service_name,
                environment=request.environment,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
                latency_ms=latency_ms,
                usage=result.usage,
                llm_calls=result.llm_calls,
                tool_executions=result.tool_executions,
                evidence=result.evidence,
                verified_live_data=False,
                actions_executed=False,
            )

        except TimeoutError as exc:

            logger.warning(
                "Tool incident analysis timed out "
                "request_id=%s",
                request_id,
            )

            raise ToolIncidentAnalysisTimeoutError(
                "Tool incident analysis timed out"
            ) from exc

        except ToolIncidentChainError as exc:

            logger.warning(
                "Tool incident chain failed "
                "request_id=%s",
                request_id,
            )

            raise ToolIncidentAnalysisError(
                "Unable to complete tool incident analysis"
            ) from exc

        except Exception as exc:

            logger.error(
                "Tool incident analysis failed "
                "request_id=%s error_type=%s",
                request_id,
                type(exc).__name__,
            )

            raise ToolIncidentAnalysisError(
                "Tool incident analysis failed"
            ) from exc

        logger.info(
            "Tool incident analysis completed "
            "request_id=%s "
            "latency_ms=%.2f "
            "llm_calls=%s "
            "tool_calls=%s "
            "evidence_count=%s",
            request_id,
            response.latency_ms,
            response.llm_calls,
            response.tool_call_count,
            response.evidence_count,
        )

        return response
