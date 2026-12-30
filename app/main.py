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

from contextlib import asynccontextmanager as _investigation_asynccontextmanager
from app.controllers.investigation_controller import (
    router as investigation_router,
)
from app.graphs.bounded_incident_triage_graph import (
    build_bounded_incident_triage_graph,
)
from app.graphs.checkpoint_store import open_checkpoint_store
from app.services.checkpointed_incident_service import (
    CheckpointedIncidentService,
)
from app.tools.tool_executor import ToolExecutor as InvestigationToolExecutor

import logging as _approval_logging
import os as _approval_os
from contextlib import asynccontextmanager as _approval_asynccontextmanager
from app.config.settings import get_settings as _approval_get_settings
from app.controllers.approval_incident_controller import (
    router as approval_incident_router,
)
from app.graphs.approval_checkpoint_store import open_approval_checkpoint_store
from app.graphs.approval_incident_triage_graph import (
    build_approval_incident_triage_graph,
)
from app.services.approval_incident_service import ApprovalIncidentService
from app.tools.tool_executor import ToolExecutor as ApprovalToolExecutor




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


# BEGIN LESSON 9.7.6 INVESTIGATION LIFESPAN
@_investigation_asynccontextmanager
async def lifespan_with_investigations(application):
    """Extend the existing lifecycle without recreating its resources."""

    application.state.investigation_service = None

    # Existing LLM, RAG, vector store and service initialization.
    async with lifespan(application) as existing_state:

        rag_chain = getattr(
            application.state,
            "rag_chain",
            None,
        )

        if rag_chain is None:

            raise RuntimeError(
                "The existing lifespan must initialize app.state.rag_chain"
            )

        # This context owns the PostgreSQL checkpoint connection pool.
        async with open_checkpoint_store() as checkpointer:

            graph = build_bounded_incident_triage_graph(
                chat_model=rag_chain.chat_model,
                rag_chain=rag_chain,
                tool_executor=InvestigationToolExecutor(),
                checkpointer=checkpointer,
            )

            investigation_service = CheckpointedIncidentService(
                graph=graph,
            )

            application.state.investigation_service = (
                investigation_service
            )

            try:

                # Preserve any lifespan state returned by the old context.
                yield existing_state

            finally:

                # Remove the public service reference before pool shutdown.
                application.state.investigation_service = None


# END LESSON 9.7.6 INVESTIGATION LIFESPAN


# BEGIN LESSON 9.7.7 APPROVAL LIFESPAN
@_approval_asynccontextmanager
async def lifespan_with_approvals(application):
    """Extend Lesson 9.7.6 with an opt-in, isolated approval store."""

    logger = _approval_logging.getLogger(__name__)

    application.state.approval_demo_enabled = False
    application.state.approval_incident_service = None

    # Preserve every existing application resource and its cleanup.
    async with lifespan_with_investigations(application) as existing_state:

        if _approval_os.environ.get("AIOPS_APPROVAL_DEMO") != "1":
            logger.info("Local approval demo disabled")
            yield existing_state
            return

        settings = _approval_get_settings()

        if settings.app_env not in {"development", "test"}:
            raise RuntimeError(
                "AIOPS_APPROVAL_DEMO requires development or test environment"
            )

        rag_chain = getattr(application.state, "rag_chain", None)

        if rag_chain is None:
            raise RuntimeError("Existing lifespan must initialize rag_chain")

        if getattr(application.state, "investigation_service", None) is None:
            raise RuntimeError("Lesson 9.7.6 investigation service is unavailable")

        # Separate pool and aiops_approval search path. No setup() or DDL
        # at startup; the store must have been initialized explicitly.
        async with open_approval_checkpoint_store() as approval_checkpointer:

            graph = build_approval_incident_triage_graph(
                chat_model=rag_chain.chat_model,
                rag_chain=rag_chain,
                tool_executor=ApprovalToolExecutor(),
                checkpointer=approval_checkpointer,
            )

            service = ApprovalIncidentService(graph=graph)

            # Expose the service only after all initialization succeeds.
            try:
                application.state.approval_incident_service = service
                application.state.approval_demo_enabled = True

                logger.info("Local approval investigation service initialized")

                yield existing_state

            finally:
                # Disable routes before closing the associated pool.
                application.state.approval_demo_enabled = False
                application.state.approval_incident_service = None

                logger.info("Local approval investigation service stopped")


# END LESSON 9.7.7 APPROVAL LIFESPAN


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan_with_approvals,
)


app.include_router(approval_incident_router)


app.include_router(investigation_router)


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
