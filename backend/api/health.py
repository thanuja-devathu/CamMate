import asyncio

from fastapi import APIRouter, Depends, HTTPException, status

from core.database import PostgresDatabase, PostgresError


def create_health_router(database: PostgresDatabase, viewer_dependency) -> APIRouter:
    router = APIRouter()

    @router.get("/health", dependencies=[Depends(viewer_dependency)])
    async def health():
        try:
            await asyncio.to_thread(database.check)
        except PostgresError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database is unavailable",
            ) from None
        return {"status": "ok", "dependencies": {"postgresql": "ok"}}

    return router
