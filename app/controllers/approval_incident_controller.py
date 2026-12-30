"""Lesson 9.7.7: local REST API for advisory human approval.

This is a local demonstration, not an authenticated reviewer API.
All routes are disabled unless the application explicitly enables demo mode.
Bind the demo application to loopback; do not expose it via a reverse proxy.
"""

import logging

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from ipaddress import ip_address
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.approval import (
    ApprovalDecisionRequest,
    ApprovalResponse,
)
from app.schemas.investigation import (
    InvestigationEnvironment,
    ReadOnlyToolName,
)
from app.services.approval_incident_service import (
    ApprovalIncidentService,
    ApprovalIncidentView,
    ApprovalWorkflowBusyError,
    ApprovalWorkflowConflictError,
    ApprovalWorkflowError,
    ApprovalWorkflowExecutionError,
    ApprovalWorkflowNotFoundError,
)


logger = logging.getLogger(__name__)

APPROVAL_API_PREFIX = "/api/v1/approval-investigations"
NO_STORE = {"Cache-Control": "no-store"}


# -----------------------------------------------------------
# HTTP input contract
# -----------------------------------------------------------

class ApprovalInvestigationStartRequest(BaseModel):
    """Only caller-controlled investigation inputs; no approval state."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2000)

    service_name: str | None = Field(
        default=None, min_length=1, max_length=100,
    )

    environment: InvestigationEnvironment | None = None

    tool_options: dict[ReadOnlyToolName, dict[str, Any]] = Field(
        default_factory=dict,
    )

    @field_validator("tool_options")
    @classmethod
    def validate_tool_scope(
        cls, options: dict[ReadOnlyToolName, dict[str, Any]],
    ) -> dict[ReadOnlyToolName, dict[str, Any]]:

        for arguments in options.values():
            if {"service_name", "environment"}.intersection(arguments):
                raise ValueError("Tool options cannot override investigation scope")

        return options


# -----------------------------------------------------------
# HTTP error contract and route-level controls
# -----------------------------------------------------------

def approval_http_error(
    *,
    status_code: int,
    error_code: str,
    message: str,
    thread_id: str | None = None,
) -> HTTPException:

    detail = {"error_code": error_code, "message": message}

    if thread_id is not None:
        detail["thread_id"] = thread_id

    return HTTPException(
        status_code=status_code,
        detail=detail,
        headers=dict(NO_STORE),
    )


def _is_loopback(request: Request) -> bool:

    if request.client is None:
        return False

    try:
        address = ip_address(request.client.host)
        # Also handle an IPv4 loopback address represented as IPv6.
        mapped = getattr(address, "ipv4_mapped", None)
        return (mapped or address).is_loopback
    except ValueError:
        return False


class LocalApprovalRoute(APIRoute):
    """Restrict the local demo and suppress raw validation input in errors."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:

        original_handler = super().get_route_handler()

        async def handler(request: Request) -> Response:

            # Fail closed unless startup explicitly enables this demo.
            if getattr(request.app.state, "approval_demo_enabled", False) is not True:
                raise approval_http_error(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    error_code="APPROVAL_DEMO_DISABLED",
                    message="The local approval demo is not enabled",
                )

            if not _is_loopback(request):
                raise approval_http_error(
                    status_code=status.HTTP_403_FORBIDDEN,
                    error_code="LOCAL_DEMO_ONLY",
                    message="The approval demo only accepts direct loopback requests",
                )

            try:
                response = await original_handler(request)

            except RequestValidationError as exc:
                # FastAPI's default validation details may echo the supplied
                # question, reviewer reason, or other invalid input.
                raise approval_http_error(
                    status_code=422,
                    error_code="INVALID_APPROVAL_REQUEST",
                    message="Request validation failed; check the API schema",
                ) from exc

            except HTTPException as exc:
                exc.headers = {
                    **(exc.headers or {}),
                    **NO_STORE,
                }
                raise

            except Exception as exc:
                # This also covers dependency failures or response serialization
                # outside the endpoint's service-error translation.
                logger.error(
                    "Approval HTTP operation failed type=%s",
                    type(exc).__name__,
                )
                raise approval_http_error(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="APPROVAL_OPERATION_FAILED",
                    message="Approval operation failed; inspect status before retrying",
                ) from exc

            response.headers.update(NO_STORE)

            return response

        return handler


router = APIRouter(
    prefix=APPROVAL_API_PREFIX,
    tags=["Approval Investigations (Local Demo)"],
    route_class=LocalApprovalRoute,
    responses={
        403: {"description": "Local demo only"},
        404: {"description": "Approval investigation not found"},
        409: {"description": "Approval workflow conflict"},
        422: {"description": "Invalid request"},
        500: {"description": "Approval operation failed"},
        503: {"description": "Approval demo unavailable"},
    },
)


# -----------------------------------------------------------
# Dependency injection
# -----------------------------------------------------------

def get_approval_incident_service(
    request: Request,
) -> ApprovalIncidentService:

    service = getattr(
        request.app.state,
        "approval_incident_service",
        None,
    )

    if service is None:
        raise approval_http_error(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="APPROVAL_SERVICE_UNAVAILABLE",
            message="Approval incident service is unavailable",
        )

    return service


ApprovalServiceDependency = Annotated[
    ApprovalIncidentService,
    Depends(get_approval_incident_service),
]


# -----------------------------------------------------------
# Service exception translation
# -----------------------------------------------------------

def translate_approval_error(exc: ApprovalWorkflowError) -> HTTPException:

    if isinstance(exc, ApprovalWorkflowNotFoundError):
        return approval_http_error(
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="APPROVAL_INVESTIGATION_NOT_FOUND",
            message="Approval investigation not found",
            thread_id=exc.thread_id,
        )

    if isinstance(exc, ApprovalWorkflowBusyError):
        return approval_http_error(
            status_code=status.HTTP_409_CONFLICT,
            error_code="APPROVAL_WORKFLOW_BUSY",
            message="Approval workflow execution is already in progress",
            thread_id=exc.thread_id,
        )

    if isinstance(exc, ApprovalWorkflowConflictError):
        return approval_http_error(
            status_code=status.HTTP_409_CONFLICT,
            error_code="APPROVAL_CONFLICT",
            message="Decision or review is inconsistent with the current approval state",
            thread_id=exc.thread_id,
        )

    if isinstance(exc, ApprovalWorkflowExecutionError):
        logger.error(
            "Approval execution failed thread_id=%s cause_type=%s",
            exc.thread_id, type(exc.__cause__).__name__,
        )
        return approval_http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="APPROVAL_EXECUTION_FAILED",
            message="Approval execution failed; inspect workflow status before retrying",
            thread_id=exc.thread_id,
        )

    return approval_http_error(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="APPROVAL_OPERATION_FAILED",
        message="Approval operation failed",
        thread_id=exc.thread_id,
    )


@contextmanager
def handle_approval_errors(
    operation: str,
    thread_id: UUID | None = None,
) -> Iterator[None]:

    try:
        yield

    except ApprovalWorkflowError as exc:
        raise translate_approval_error(exc) from exc

    except HTTPException:
        raise

    except Exception as exc:
        # Never log or return raw provider responses, proposal or review text.
        logger.error(
            "Approval operation failed operation=%s thread_id=%s type=%s",
            operation, thread_id, type(exc).__name__,
        )
        raise approval_http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="APPROVAL_OPERATION_FAILED",
            message="Approval operation failed; inspect status before retrying",
            thread_id=str(thread_id) if thread_id is not None else None,
        ) from exc


# -----------------------------------------------------------
# Endpoint 1: start a new approval investigation
# -----------------------------------------------------------

@router.post(
    "",
    response_model=ApprovalIncidentView,
    status_code=status.HTTP_201_CREATED,
    summary="Start an incident investigation requiring human review",
)
async def start_approval_investigation(
    payload: ApprovalInvestigationStartRequest,
    response: Response,
    service: ApprovalServiceDependency,
) -> ApprovalIncidentView:

    with handle_approval_errors("start"):
        result = await service.start(payload.model_dump(mode="python"))

        response.headers["Location"] = (
            f"{APPROVAL_API_PREFIX}/{result.thread_id}"
        )

        return result


# -----------------------------------------------------------
# Endpoint 2: general status (no unapproved recommendation)
# -----------------------------------------------------------

@router.get(
    "/{thread_id}",
    response_model=ApprovalIncidentView,
    summary="Inspect approval investigation status",
)
async def inspect_approval_investigation(
    thread_id: UUID,
    service: ApprovalServiceDependency,
) -> ApprovalIncidentView:

    with handle_approval_errors("inspect", thread_id):
        return await service.inspect(thread_id)


# -----------------------------------------------------------
# Endpoint 3: reviewer/audit view (contains the proposal)
# -----------------------------------------------------------

@router.get(
    "/{thread_id}/approval",
    response_model=ApprovalResponse,
    summary="Read proposal for local human review",
    description=(
        "Local demo only: includes the draft proposal and any saved decision. "
        "Reviewer identity is not authenticated."
    ),
)
async def get_pending_approval(
    thread_id: UUID,
    service: ApprovalServiceDependency,
) -> ApprovalResponse:

    with handle_approval_errors("review", thread_id):
        return await service.get_approval(thread_id)


# -----------------------------------------------------------
# Endpoint 4: submit a human decision and resume
# -----------------------------------------------------------

@router.post(
    "/{thread_id}/decision",
    response_model=ApprovalIncidentView,
    summary="Submit an advisory approval or rejection",
)
async def submit_approval_decision(
    thread_id: UUID,
    decision: ApprovalDecisionRequest,
    service: ApprovalServiceDependency,
) -> ApprovalIncidentView:

    with handle_approval_errors("decision", thread_id):
        return await service.submit_decision(thread_id, decision)
