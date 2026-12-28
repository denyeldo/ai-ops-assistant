from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
)

from app.schemas.chat import ChatRequest

from app.schemas.tool_incident import (
    ToolIncidentResponse,
)

from app.services.tool_incident_service import (
    ToolIncidentService,
    ToolIncidentAnalysisError,
    ToolIncidentAnalysisTimeoutError,
)


router = APIRouter(
    prefix="/api/v1/incidents",
    tags=["Tool Incident Investigation"],
)


async def get_tool_incident_service(
    request: Request,
) -> ToolIncidentService:

    service = getattr(
        request.app.state,
        "tool_incident_service",
        None,
    )

    if service is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Tool incident investigation "
                "service unavailable"
            ),
        )

    return service


@router.post(
    "/investigate",
    response_model=ToolIncidentResponse,
)
async def investigate_incident(
    request: ChatRequest,
    service: Annotated[
        ToolIncidentService,
        Depends(get_tool_incident_service),
    ],
) -> ToolIncidentResponse:

    try:

        return await service.analyze(
            request
        )

    except ToolIncidentAnalysisTimeoutError as exc:

        raise HTTPException(
            status_code=504,
            detail="Incident investigation timed out",
        ) from exc

    except ToolIncidentAnalysisError as exc:

        raise HTTPException(
            status_code=502,
            detail="Unable to complete incident investigation",
        ) from exc
