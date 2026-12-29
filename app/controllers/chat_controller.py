from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
)

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
)

from app.services.chat_service import (
    ChatService,
    IncidentAnalysisError,
    IncidentAnalysisTimeoutError,
)


router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Chat"],
)


# -----------------------------------------------------
# Dependency injection
# -----------------------------------------------------

async def get_chat_service(
    request: Request,
) -> ChatService:

    service = getattr(
        request.app.state,
        "chat_service",
        None,
    )

    if service is None:

        raise HTTPException(
            status_code=503,
            detail="Chat service is not initialized",
        )

    return service


# -----------------------------------------------------
# Chat endpoint
# -----------------------------------------------------

@router.post(
    "",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,

    service: Annotated[
        ChatService,
        Depends(get_chat_service),
    ],
) -> ChatResponse:

    try:

        return await service.chat(
            request
        )

    except IncidentAnalysisTimeoutError as exc:

        raise HTTPException(
            status_code=504,
            detail="Incident analysis timed out",
        ) from exc

    except IncidentAnalysisError as exc:

        raise HTTPException(
            status_code=502,
            detail="Unable to analyze incident",
        ) from exc