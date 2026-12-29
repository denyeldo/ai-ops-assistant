"""Lesson 9.7.1: a deterministic, advisory-only LangGraph workflow."""

import json
import re

from typing import Literal
from typing_extensions import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

# Enum for all the incident category
IncidentCategory = Literal[
    "FX_TIMEOUT",
    "DATABASE_INCIDENT",
    "NEEDS_CLARIFICATION",
]

# class defined as TypedDict defined shared workflow state
class IncidentTriageState(TypedDict):
    """Shared workflow context. Only the question is required at entry."""

    question: str
    normalized_question: NotRequired[str]
    category: NotRequired[IncidentCategory]
    guidance: NotRequired[str]
    answer_mode: NotRequired[Literal["ADVISORY_ONLY"]]
    llm_used: NotRequired[bool]
    verified_live_data: NotRequired[bool]
    actions_executed: NotRequired[bool]

# Normalize the question state.get(question)
def normalize_question(state: IncidentTriageState) -> dict:
    """Validate and normalize the user input."""
    question = state.get("question")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty incident question is required")

    return {
        "normalized_question": " ".join(question.casefold().split()),
    }

#method basically finds if the question and returns find category or classification
def classify_incident(state: IncidentTriageState) -> dict:
    """Use simple rules for the tutorial, not a verified diagnosis."""
    question = state["normalized_question"]

    mentions_fx = bool(re.search(
        r"\b(?:fx|foreign exchange)\b",
        question,
    ))
    mentions_timeout = bool(re.search(
        r"\b(?:timeout|timeouts|timed out|time out|time-out)\b",
        question,
    ))
    mentions_database = bool(re.search(
        r"\b(?:database|postgresql|postgres|db|sql)\b",
        question,
    ))

    fx_timeout = mentions_fx and mentions_timeout

    # Ambiguous cases must not be forced into one diagnostic category.
    if fx_timeout and not mentions_database:
        category: IncidentCategory = "FX_TIMEOUT"
    elif mentions_database and not mentions_fx:
        category = "DATABASE_INCIDENT"
    else:
        category = "NEEDS_CLARIFICATION"

    return {"category": category}

# category or classification will return the route
def route_incident(
    state: IncidentTriageState,
) -> Literal["fx", "database", "clarify"]:
    """Select exactly one outgoing branch."""
    category = state["category"]

    if category == "FX_TIMEOUT":
        return "fx"

    if category == "DATABASE_INCIDENT":
        return "database"

    return "clarify"

# guiadance would trigger  the respective steps
def fx_guidance(state: IncidentTriageState) -> dict:
    """Placeholder for a later RAG-backed investigation node."""
    return {
        "guidance": (
            "A reported FX timeout does not establish that a booking failed. "
            "Consult the approved runbook and verify the original payment "
            "and FX booking states before any authorized recovery decision. "
            "This workflow does not authorize retries or execute payments."
        ),
    }


def database_guidance(state: IncidentTriageState) -> dict:
    """Placeholder for later read-only operational tools and RAG."""
    return {
        "guidance": (
            "Collect the affected service, environment, relevant database "
            "error message, correlation identifier and recent service health "
            "information. The underlying cause is not yet verified."
        ),
    }


def request_clarification(state: IncidentTriageState) -> dict:
    """Ask for evidence rather than guess the incident category."""
    return {
        "guidance": (
            "Please specify the affected service, observed error and "
            "environment. If both FX and database symptoms are present, "
            "identify which operation reported the error first if known."
        ),
    }


def finalize_response(state: IncidentTriageState) -> dict:
    """Every branch terminates in an explicitly advisory-only response."""
    return {
        "answer_mode": "ADVISORY_ONLY",
        "llm_used": False,
        "verified_live_data": False,
        "actions_executed": False,
    }

# create triage graph
def build_incident_triage_graph():
    """Define and compile the graph once, then invoke for each question."""
    builder = StateGraph(IncidentTriageState)

    builder.add_node("normalize_question", normalize_question)
    builder.add_node("classify_incident", classify_incident)
    builder.add_node("fx_guidance", fx_guidance)
    builder.add_node("database_guidance", database_guidance)
    builder.add_node("request_clarification", request_clarification)
    builder.add_node("finalize_response", finalize_response)

    builder.add_edge(START, "normalize_question")
    builder.add_edge("normalize_question", "classify_incident")

    builder.add_conditional_edges(
        "classify_incident",
        route_incident,
        {
            "fx": "fx_guidance",
            "database": "database_guidance",
            "clarify": "request_clarification",
        },
    )

    builder.add_edge("fx_guidance", "finalize_response")
    builder.add_edge("database_guidance", "finalize_response")
    builder.add_edge("request_clarification", "finalize_response")

    builder.add_edge("finalize_response", END)

    return builder.compile()


def main() -> None:
    graph = build_incident_triage_graph()

    questions = (
        "Investigate an FX booking timeout.",
        "Investigate a PostgreSQL connection error.",
        "Something is not working.",
    )

    for question in questions:
        result = graph.invoke({"question": question})

        print(json.dumps(result, indent=4))
        print()


if __name__ == "__main__":
    main()
