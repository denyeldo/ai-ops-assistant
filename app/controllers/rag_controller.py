import logging

from typing import Annotated

import httpx

from ollama import ResponseError

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)

from sqlalchemy.exc import SQLAlchemyError

from app.schemas.rag import (
    RAGRequest,
    RAGResponse,
)

from app.chains.rag_chain import (
    RAGChain,
    RAGGenerationError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"],
)


async def get_rag_chain(
    request: Request,
) -> RAGChain:

    chain = getattr(
        request.app.state,
        "rag_chain",
        None,
    )

    if chain is None:

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail="RAG service is not initialized",
        )

    return chain


@router.post(
    "/ask",
    response_model=RAGResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a runbook-based question",
    responses={
        502: {
            "description": (
                "Invalid response from AI provider"
            )
        },
        503: {
            "description": (
                "Database or AI service unavailable"
            )
        },
        504: {
            "description": (
                "AI provider timeout"
            )
        },
    },
)
async def ask_rag(
    request: RAGRequest,
    rag_chain: Annotated[
        RAGChain,
        Depends(get_rag_chain),
    ],
) -> RAGResponse:

    try:

        response = await rag_chain.ask(
            request
        )

        return response

    except RAGGenerationError as exc:

        logger.warning(
            "RAG generation validation failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "AI provider returned an invalid "
                "or unsupported response"
            ),
        ) from exc

    except (
        httpx.TimeoutException,
        TimeoutError,
    ) as exc:

        logger.warning(
            "RAG provider timeout: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=(
                status.HTTP_504_GATEWAY_TIMEOUT
            ),
            detail="AI provider request timed out",
        ) from exc

    except SQLAlchemyError as exc:

        logger.error(
            "RAG database operation failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail=(
                "Knowledge database is unavailable"
            ),
        ) from exc

    except (
        ResponseError,
        httpx.HTTPStatusError,
    ) as exc:

        logger.warning(
            "RAG upstream provider error: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI provider request failed",
        ) from exc

    except (
        httpx.RequestError,
        ConnectionError,
    ) as exc:

        logger.warning(
            "RAG provider connection failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail="AI provider is unavailable",
        ) from exc
