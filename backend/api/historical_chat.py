"""Authenticated historical chat endpoint using structured PostgreSQL facts."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from core.auth import JWTAuthenticator, Principal, UserRole
from app.ollama_client import OllamaError
from repositories.interfaces import RepositoryError
from services.history.chat import HistoricalChatError, HistoricalChatForbidden, HistoricalChatService


class HistoricalChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    camera_id: UUID | None = None


def create_historical_chat_router(
    service: HistoricalChatService,
    authenticator: JWTAuthenticator,
) -> APIRouter:
    router = APIRouter()

    @router.post("/chat/query")
    async def historical_chat(
        request: HistoricalChatRequest,
        principal: Principal = Depends(authenticator.require_role(UserRole.VIEWER)),
    ):
        try:
            return await service.query(
                request.question,
                request.camera_id,
                role=principal.role,
                allow_face_history=principal.role is UserRole.ADMIN,
            )
        except HistoricalChatForbidden as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except HistoricalChatError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except RepositoryError as error:
            raise HTTPException(status_code=503, detail="Historical data is unavailable") from error
        except OllamaError as error:
            raise HTTPException(status_code=503, detail="Historical answer generation is unavailable") from error

    return router
