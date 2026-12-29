import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config.settings import get_settings

from app.clients.llm_client import LLMClient
from app.clients.embedding_client import EmbeddingClient

from app.chains.incident_chain import IncidentChain

from app.chains.structured_incident_chain import (
    StructuredIncidentChain,
)

from app.chains.tool_incident_chain import (
    ToolIncidentChain,
)

from app.chains.rag_chain import RAGChain

from app.rag.vector_store import RunbookVectorStore

from app.rag.context_builder import RAGContextBuilder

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

from app.controllers.rag_controller import (
    router as rag_router,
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

    vector_store: RunbookVectorStore | None = None

    try:

        # -----------------------------------------
        # Initialize shared LLM client
        # -----------------------------------------

        llm_client = LLMClient(
            settings=settings,
        )

        # -----------------------------------------
        # Initialize existing tool executor
        # -----------------------------------------

        tool_executor = ToolExecutor()

        # -----------------------------------------
        # Initialize existing chains
        # -----------------------------------------

        incident_chain = IncidentChain(
            llm_client=llm_client,
        )

        structured_incident_chain = (
            StructuredIncidentChain(
                llm_client=llm_client,
            )
        )

        tool_incident_chain = ToolIncidentChain(
            llm_client=llm_client,
            tool_executor=tool_executor,
        )

        # -----------------------------------------
        # Initialize existing services
        # -----------------------------------------

        chat_service = ChatService(
            settings=settings,
            incident_chain=incident_chain,
        )

        incident_analysis_service = (
            IncidentAnalysisService(
                settings=settings,
                structured_incident_chain=(
                    structured_incident_chain
                ),
            )
        )

        tool_incident_service = ToolIncidentService(
            settings=settings,
            tool_incident_chain=tool_incident_chain,
        )

        # -----------------------------------------
        # Initialize RAG embedding client
        # -----------------------------------------

        embedding_client = EmbeddingClient(
            settings=settings,
        )

        # -----------------------------------------
        # Initialize persistent vector store
        # -----------------------------------------

        vector_store = await RunbookVectorStore.create(
            embedding_client=embedding_client,
        )

        logger.info(
            "Vector store initialized: %s.%s",
            vector_store.settings.schema_name,
            vector_store.settings.table,
        )

        # -----------------------------------------
        # Initialize RAG context builder
        # -----------------------------------------

        context_builder = RAGContextBuilder(
            max_context_chars=6000,
            max_sources=5,
        )

        # -----------------------------------------
        # Initialize RAG chain
        # Reuse the existing ChatOllama instance
        # -----------------------------------------

        rag_chain = RAGChain(
            vector_store=vector_store,
            chat_model=llm_client.chat_model,
            context_builder=context_builder,
        )

        # -----------------------------------------
        # Register dependencies in application state
        # -----------------------------------------

        app.state.chat_service = chat_service

        app.state.incident_analysis_service = (
            incident_analysis_service
        )

        app.state.tool_incident_service = (
            tool_incident_service
        )

        app.state.vector_store = vector_store

        app.state.rag_chain = rag_chain

        logger.info(
            "Application services initialized"
        )

        logger.info(
            "Available incident tools: %s",
            tool_executor.available_tools(),
        )

        logger.info(
            "RAG chain initialized successfully"
        )

        # Application accepts requests here

        yield

    finally:

        logger.info(
            "Shutting down application services"
        )

        # Remove application-level references

        app.state.chat_service = None

        app.state.incident_analysis_service = None

        app.state.tool_incident_service = None

        app.state.rag_chain = None

        app.state.vector_store = None

        # Release PostgreSQL connection pool

        if vector_store is not None:

            await vector_store.close()

            logger.info(
                "Vector store connections closed"
            )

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

app.include_router(
    rag_router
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
