"""Lesson 9.7.3, part 1: reuse the existing grounded RAG chain in LangGraph."""

import asyncio
import json
import logging

from typing import Literal
from typing_extensions import NotRequired

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from app.chains.rag_chain import RAGChain
from app.graphs.incident_triage_graph import (
    database_guidance,
    fx_guidance,
    normalize_question,
    route_incident,
)
from app.graphs.llm_incident_triage_graph import (
    LLMIncidentClassifier,
    LLMIncidentTriageState,
    clarify_incident,
)
from app.schemas.rag import RAGRequest
from app.schemas.runbook_filter import RunbookMetadataFilter


logger = logging.getLogger(__name__)

RAGStatus = Literal[
    "NOT_RUN",
    "ANSWERED",
    "INSUFFICIENT_CONTEXT",
    "RAG_ERROR",
]


class RAGIncidentTriageState(LLMIncidentTriageState):
    """Graph state enriched with the outcome of the existing RAG chain."""

    rag_attempted: NotRequired[bool]
    rag_status: NotRequired[RAGStatus]
    rag_llm_used: NotRequired[bool | None]
    rag_request_id: NotRequired[str | None]
    sources: NotRequired[list[dict]]
    retrieval: NotRequired[dict | None]


def initialize_incident(state: RAGIncidentTriageState) -> dict:
    """Validate the input before any I/O and initialize RAG output fields."""
    normalized = normalize_question(state)

    # Reuse the API's question validation (including its length limit).
    RAGRequest(question=state["question"].strip())

    return {
        **normalized,
        "rag_attempted": False,
        "rag_status": "NOT_RUN",
        "rag_llm_used": None,
        "rag_request_id": None,
        "sources": [],
        "retrieval": None,
    }


class RAGInvestigationNodes:
    """Adapter between graph state and our previously implemented RAGChain."""

    FX_DOCUMENT_ID = "fx-timeout-runbook"

    def __init__(self, rag_chain: RAGChain):
        self.rag_chain = rag_chain

    async def _investigate(
        self,
        state: RAGIncidentTriageState,
        fallback_guidance: str,
        metadata_filter: RunbookMetadataFilter | None = None,
    ) -> dict:
        # Keep the original question so the chain can apply its existing
        # retry restrictions. Do not replace it with an LLM-generated query.
        request = RAGRequest(
            question=state["question"].strip(),
            top_k=5,
            min_similarity=0.5,
            metadata_filter=metadata_filter,
        )

        try:
            response = await self.rag_chain.ask(request)

            # Preserve the original response's validated citations and
            # retrieval metadata. Do not let another LLM rewrite them.
            result = {
                "rag_attempted": True,
                "rag_status": response.status,
                "rag_llm_used": response.llm_used,
                "rag_request_id": response.request_id,
                "sources": [
                    source.model_dump(mode="json")
                    for source in response.sources
                ],
                "retrieval": response.retrieval.model_dump(mode="json"),
            }

            if response.status == "ANSWERED":
                return {
                    **result,
                    "guidance": response.answer,
                }

            return {
                **result,
                "guidance": (
                    response.answer
                    + "\n\nGeneral triage guidance (not runbook-verified): "
                    + fallback_guidance
                ),
            }

        except Exception as exc:
            # Fail closed if retrieval, the provider, or generation fails.
            # Do not expose exception payloads or guess evidence.
            logger.warning(
                "RAG investigation failed: %s",
                type(exc).__name__,
            )
            return {
                "rag_attempted": True,
                "rag_status": "RAG_ERROR",
                "rag_llm_used": None,
                "rag_request_id": None,
                "sources": [],
                "retrieval": None,
                "guidance": (
                    "Runbook investigation is unavailable. "
                    "General triage guidance (not runbook-verified): "
                    + fallback_guidance
                ),
            }

    async def investigate_fx(
        self,
        state: RAGIncidentTriageState,
    ) -> dict:
        """Retrieve only the known FX runbook for this branch."""
        return await self._investigate(
            state=state,
            fallback_guidance=fx_guidance(state)["guidance"],
            metadata_filter=RunbookMetadataFilter(
                document_id=self.FX_DOCUMENT_ID,
            ),
        )

    async def investigate_database(
        self,
        state: RAGIncidentTriageState,
    ) -> dict:
        """Retrieve relevant runbook evidence for a database incident.

        No database runbook ID is assumed. The next lesson file adds
        scoped service-health and recent-error tools to this branch.
        """
        return await self._investigate(
            state=state,
            fallback_guidance=database_guidance(state)["guidance"],
        )


def finalize_rag_incident(state: RAGIncidentTriageState) -> dict:
    """Apply an application-controlled safety notice to every result."""
    return {
        "guidance": (
            state["guidance"]
            + "\n\nAdvisory only: no live service, payment or booking "
              "state has been verified. This workflow does not authorize "
              "retries, rebooking, restarts or other operational changes."
        ),
        "answer_mode": "ADVISORY_ONLY",
        "verified_live_data": False,
        "actions_executed": False,
    }


def build_rag_incident_triage_graph(
    chat_model: ChatOllama,
    rag_chain: RAGChain,
):
    """Compile once with shared application dependencies."""
    classifier = LLMIncidentClassifier(chat_model)
    investigation = RAGInvestigationNodes(rag_chain)

    builder = StateGraph(RAGIncidentTriageState)

    builder.add_node("initialize_incident", initialize_incident)
    builder.add_node("classify_incident", classifier.classify)
    builder.add_node("investigate_fx", investigation.investigate_fx)
    builder.add_node(
        "investigate_database",
        investigation.investigate_database,
    )
    builder.add_node("request_clarification", clarify_incident)
    builder.add_node("finalize_response", finalize_rag_incident)

    builder.add_edge(START, "initialize_incident")
    builder.add_edge("initialize_incident", "classify_incident")

    builder.add_conditional_edges(
        "classify_incident",
        route_incident,
        {
            "fx": "investigate_fx",
            "database": "investigate_database",
            "clarify": "request_clarification",
        },
    )

    builder.add_edge("investigate_fx", "finalize_response")
    builder.add_edge("investigate_database", "finalize_response")
    builder.add_edge("request_clarification", "finalize_response")
    builder.add_edge("finalize_response", END)

    return builder.compile()


async def main() -> None:
    """Use the existing FastAPI lifespan to initialize actual pgvector RAG."""
    from app.main import app

    # This enters application startup without binding another HTTP port.
    # Shutdown is automatically called when this context exits.
    async with app.router.lifespan_context(app):
        rag_chain = getattr(app.state, "rag_chain", None)

        if not isinstance(rag_chain, RAGChain):
            raise RuntimeError(
                "Expected an initialized RAGChain at app.state.rag_chain. "
                "Check the existing RAG dependency registration in main.py."
            )

        graph = build_rag_incident_triage_graph(
            chat_model=rag_chain.chat_model,
            rag_chain=rag_chain,
        )

        questions = (
            "Can I retry the payment after an FX booking timeout?",
            "How do I investigate a PostgreSQL connection timeout?",
            "Something is not working.",
        )

        for question in questions:
            result = await graph.ainvoke({"question": question})
            print(json.dumps(result, indent=4))
            print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
