from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
)

from app.schemas.chat import ChatRequest

from app.schemas.incident import (
    IncidentAnalysisResponse,
)

from app.services.incident_analysis_service import (
    IncidentAnalysisService,
    StructuredIncidentAnalysisError,
    StructuredIncidentAnalysisTimeoutError,
)


router = APIRouter(
    prefix="/api/v1/incidents",
    tags=["Incident Analysis"],
)


async def get_incident_analysis_service(
    request: Request,
) -> IncidentAnalysisService:

    service = getattr(
        request.app.state,
        "incident_analysis_service",
        None,
    )

    if service is None:

        raise HTTPException(
            status_code=503,
            detail="Incident analysis service unavailable",
        )

    return service


@router.post(
    "/analyze",
    response_model=IncidentAnalysisResponse,
)
async def analyze_incident(
    request: ChatRequest,
    service: Annotated[
        IncidentAnalysisService,
        Depends(get_incident_analysis_service),
    ],
) -> IncidentAnalysisResponse:

    try:

        return await service.analyze(
            request
        )

    except StructuredIncidentAnalysisTimeoutError as exc:

        raise HTTPException(
            status_code=504,
            detail="Incident analysis timed out",
        ) from exc

    except StructuredIncidentAnalysisError as exc:

        raise HTTPException(
            status_code=502,
            detail="Unable to generate incident analysis",
        ) from exc
