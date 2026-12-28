import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config.settings import get_settings

from app.clients.llm_client import LLMClient

from app.chains.incident_chain import IncidentChain

from app.chains.structured_incident_chain import (
    StructuredIncidentChain,
)

from app.chains.tool_incident_chain import (
    ToolIncidentChain,
)

from app.tools.tool_executor import ToolExecutor

from app.services.chat_service import ChatService

from app.services.incident_analysis_service import (
    IncidentAnalysisService,
)

from app.services.tool_incident_service import (
    ToolIncidentService,
)

from app.controllers.chat_controller import (
    router as chat_router,
)

from app.controllers.incident_controller import (
    router as incident_router,
)

from app.controllers.tool_incident_controller import (
    router as tool_incident_router,
)


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s %(levelname)s "
        "%(name)s - %(message)s"
    ),
)


logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting %s",
        settings.app_name,
    )

    # Initialize shared LLM client

    llm_client = LLMClient(
        settings=settings,
    )

    # Initialize tool executor

    tool_executor = ToolExecutor()

    # Initialize chains

    incident_chain = IncidentChain(
        llm_client=llm_client,
    )

    structured_incident_chain = StructuredIncidentChain(
        llm_client=llm_client,
    )

    tool_incident_chain = ToolIncidentChain(
        llm_client=llm_client,
        tool_executor=tool_executor,
    )

    # Initialize services

    chat_service = ChatService(
        settings=settings,
        incident_chain=incident_chain,
    )

    incident_analysis_service = IncidentAnalysisService(
        settings=settings,
        structured_incident_chain=structured_incident_chain,
    )

    tool_incident_service = ToolIncidentService(
        settings=settings,
        tool_incident_chain=tool_incident_chain,
    )

    # Register dependencies in application state

    app.state.chat_service = chat_service

    app.state.incident_analysis_service = (
        incident_analysis_service
    )

    app.state.tool_incident_service = (
        tool_incident_service
    )

    try:

        logger.info(
            "Application services initialized"
        )

        logger.info(
            "Available incident tools: %s",
            tool_executor.available_tools(),
        )

        yield

    finally:

        app.state.chat_service = None

        app.state.incident_analysis_service = None

        app.state.tool_incident_service = None

        logger.info(
            "Application shutdown completed"
        )


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)


app.include_router(
    chat_router
)

app.include_router(
    incident_router
)

app.include_router(
    tool_incident_router
)


@app.get("/health")
def health():

    return {
        "status": "UP",
        "application": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
    }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=settings.app_port,
    )
