import asyncio
import logging
import time

from uuid import uuid4

from app.config.settings import Settings

from app.chains.incident_chain import (
    IncidentChain,
)

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
)


logger = logging.getLogger(__name__)


class IncidentAnalysisError(RuntimeError):

    pass


class IncidentAnalysisTimeoutError(
    IncidentAnalysisError
):

    pass


class ChatService:

    def __init__(
        self,
        settings: Settings,
        incident_chain: IncidentChain,
    ):

        self.settings = settings

        self.incident_chain = incident_chain

    async def chat(
        self,
        request: ChatRequest,
    ) -> ChatResponse:

        # ---------------------------------------------
        # Generate unique request ID
        # ---------------------------------------------

        request_id = str(uuid4())

        # ---------------------------------------------
        # Start processing timer
        # ---------------------------------------------

        start_time = time.perf_counter()

        logger.info(
            "Incident analysis started. request_id=%s",
            request_id,
        )

        try:

            # Enforce a deadline for the entire chain.

            async with asyncio.timeout(
                self.settings.llm_timeout
            ):

                result = await self.incident_chain.analyze(
                    request
                )

        except TimeoutError as exc:

            logger.warning(
                "Incident analysis timed out. request_id=%s",
                request_id,
            )

            raise IncidentAnalysisTimeoutError(
                "Incident analysis timed out"
            ) from exc

        except Exception as exc:

            logger.error(
                "Incident analysis failed. "
                "request_id=%s error_type=%s",
                request_id,
                type(exc).__name__,
            )

            raise IncidentAnalysisError(
                "Unable to analyze incident"
            ) from exc

        # ---------------------------------------------
        # Calculate processing latency
        # ---------------------------------------------

        latency_ms = round(
            (
                time.perf_counter()
                - start_time
            ) * 1000,
            2,
        )

        # ---------------------------------------------
        # Construct structured response
        # ---------------------------------------------

        response = ChatResponse(
            request_id=request_id,

            message=result.message,

            service_name=request.service_name,

            environment=request.environment,

            provider=self.settings.llm_provider,

            model=self.settings.llm_model,

            latency_ms=latency_ms,

            usage=result.usage,

            answer_mode="ADVISORY_ONLY",

            verified_live_data=False,

            actions_executed=False,
        )

        logger.info(
            "Incident analysis completed. "
            "request_id=%s latency_ms=%.2f",
            request_id,
            latency_ms,
        )

        return response