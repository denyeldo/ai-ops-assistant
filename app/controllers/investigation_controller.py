"""HTTP endpoints for local checkpointed incident investigations."""

import logging

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)

from app.schemas.investigation import (
    InvestigationCheckpointResponse,
    InvestigationErrorDetail,
    InvestigationHistoryResponse,
    InvestigationResponse,
    InvestigationStartRequest,
)

from app.services.checkpointed_incident_service import (
    CheckpointedIncidentService,
    HumanInputRequiredError,
    InvestigationBusyError,
    InvestigationExecutionError,
    InvestigationNotFoundError,
    InvestigationNotResumableError,
    InvestigationServiceError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/investigations",
    tags=["Investigations"],
    responses={
        500: {"description": "Investigation operation failed"},
        503: {"description": "Investigation service is unavailable"},
    },
)


# -----------------------------------------------------------
# Dependency injection
# -----------------------------------------------------------

def get_investigation_service(
    request: Request,
    response: Response,
) -> CheckpointedIncidentService:
    """Retrieve the single service created during application startup."""

    service = getattr(
        request.app.state,
        "investigation_service",
        None,
    )

    if service is None:

        raise investigation_http_error(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="INVESTIGATION_SERVICE_UNAVAILABLE",
            message="Investigation service is unavailable",
        )

    # Investigation responses may contain operational evidence.
    response.headers["Cache-Control"] = "no-store"

    return service


InvestigationServiceDependency = Annotated[
    CheckpointedIncidentService,
    Depends(get_investigation_service),
]


# -----------------------------------------------------------
# HTTP exception handling
# -----------------------------------------------------------

def investigation_http_error(
    *,
    status_code: int,
    error_code: str,
    message: str,
    thread_id: str | None = None,
) -> HTTPException:

    detail = InvestigationErrorDetail(
        error_code=error_code,
        message=message,
        thread_id=thread_id,
    )

    return HTTPException(
        status_code=status_code,
        detail=detail.model_dump(
            mode="json",
            exclude_none=True,
        ),
        headers={"Cache-Control": "no-store"},
    )


def translate_service_error(
    exc: InvestigationServiceError,
) -> HTTPException:

    thread_id = exc.thread_id

    if isinstance(exc, InvestigationNotFoundError):

        return investigation_http_error(
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="INVESTIGATION_NOT_FOUND",
            message="Investigation checkpoint not found",
            thread_id=thread_id,
        )

    if isinstance(exc, InvestigationBusyError):

        return investigation_http_error(
            status_code=status.HTTP_409_CONFLICT,
            error_code="INVESTIGATION_BUSY",
            message="Investigation execution is already in progress",
            thread_id=thread_id,
        )

    # HumanInputRequiredError extends InvestigationNotResumableError.
    # Check the more specific exception first.
    if isinstance(exc, HumanInputRequiredError):

        return investigation_http_error(
            status_code=status.HTTP_409_CONFLICT,
            error_code="HUMAN_INPUT_REQUIRED",
            message="An explicit human-input operation is required",
            thread_id=thread_id,
        )

    if isinstance(exc, InvestigationNotResumableError):

        return investigation_http_error(
            status_code=status.HTTP_409_CONFLICT,
            error_code="INVESTIGATION_NOT_RESUMABLE",
            message="Investigation has no pending work available to resume",
            thread_id=thread_id,
        )

    if isinstance(exc, InvestigationExecutionError):

        logger.error(
            "Investigation execution failed thread_id=%s cause_type=%s",
            thread_id,
            type(exc.__cause__).__name__,
        )

        return investigation_http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVESTIGATION_EXECUTION_FAILED",
            message="Investigation execution or checkpoint retrieval failed",
            thread_id=thread_id,
        )

    logger.error(
        "Unexpected investigation service error thread_id=%s type=%s",
        thread_id,
        type(exc).__name__,
    )

    return investigation_http_error(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="INVESTIGATION_OPERATION_FAILED",
        message="Investigation operation failed",
        thread_id=thread_id,
    )


@contextmanager
def handle_investigation_errors(
    operation: str,
    thread_id: str | None = None,
) -> Iterator[None]:
    """Keep exception translation consistent across the four endpoints."""

    try:

        yield

    except InvestigationServiceError as exc:

        raise translate_service_error(exc) from exc

    except HTTPException:

        raise

    except Exception as exc:

        # Unexpected DB, provider and response-validation errors must
        # not disclose raw exception details or input evidence to clients.
        logger.error(
            "Investigation operation failed operation=%s thread_id=%s type=%s",
            operation,
            thread_id,
            type(exc).__name__,
        )

        raise investigation_http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVESTIGATION_OPERATION_FAILED",
            message="Investigation operation failed",
            thread_id=thread_id,
        ) from exc


# -----------------------------------------------------------
# Start a new investigation
# -----------------------------------------------------------

@router.post(
    "",
    response_model=InvestigationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a checkpointed investigation",
)
async def start_investigation(
    payload: InvestigationStartRequest,
    request: Request,
    response: Response,
    service: InvestigationServiceDependency,
) -> InvestigationResponse:

    with handle_investigation_errors("start"):

        result = await service.start(
            payload=payload.to_graph_input(),
            pause_after_first_pass=payload.pause_after_first_pass,
        )

        investigation = InvestigationResponse.model_validate(
            result
        )

        # Return the relative URL of the newly created resource.
        response.headers["Location"] = request.url_for(
            "inspect_investigation",
            thread_id=str(investigation.thread_id),
        ).path

        return investigation


# -----------------------------------------------------------
# Inspect the latest checkpoint
# -----------------------------------------------------------

@router.get(
    "/{thread_id}",
    response_model=InvestigationResponse,
    summary="Inspect the latest investigation checkpoint",
    name="inspect_investigation",
    responses={
        404: {"description": "Investigation not found"},
    },
)
async def inspect_investigation(
    thread_id: UUID,
    service: InvestigationServiceDependency,
) -> InvestigationResponse:

    with handle_investigation_errors("inspect", str(thread_id)):

        result = await service.inspect(
            thread_id=str(thread_id),
        )

        return InvestigationResponse.model_validate(
            result
        )


# -----------------------------------------------------------
# Resume the existing investigation
# -----------------------------------------------------------

@router.post(
    "/{thread_id}/resume",
    response_model=InvestigationResponse,
    summary="Resume a saved investigation",
    responses={
        404: {"description": "Investigation not found"},
        409: {"description": "Investigation cannot currently resume"},
    },
)
async def resume_investigation(
    thread_id: UUID,
    service: InvestigationServiceDependency,
) -> InvestigationResponse:

    with handle_investigation_errors("resume", str(thread_id)):

        # No new incident payload is accepted when resuming.
        result = await service.resume(
            thread_id=str(thread_id),
        )

        return InvestigationResponse.model_validate(
            result
        )


# -----------------------------------------------------------
# Retrieve checkpoint history
# -----------------------------------------------------------

@router.get(
    "/{thread_id}/history",
    response_model=InvestigationHistoryResponse,
    summary="Retrieve investigation checkpoint history",
    responses={
        404: {"description": "Investigation history not found"},
    },
)
async def get_investigation_history(
    thread_id: UUID,
    service: InvestigationServiceDependency,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=100,
            description="Maximum number of checkpoint summaries",
        ),
    ] = 20,
) -> InvestigationHistoryResponse:

    with handle_investigation_errors("history", str(thread_id)):

        checkpoints = await service.history(
            thread_id=str(thread_id),
            limit=limit,
        )

        return InvestigationHistoryResponse(
            thread_id=thread_id,
            checkpoints=[
                InvestigationCheckpointResponse.model_validate(
                    checkpoint
                )
                for checkpoint in checkpoints
            ],
        )
