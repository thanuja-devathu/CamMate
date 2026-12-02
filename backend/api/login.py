"""Single local administrator login for existing JWT-protected APIs."""

import asyncio
import hmac
import time
from collections import OrderedDict, deque
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from core.auth import verify_login_password


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


def create_login_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    attempts: OrderedDict[str, deque[float]] = OrderedDict()
    semaphore = asyncio.Semaphore(2)

    @router.post("/login")
    async def login(body: LoginRequest, request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        if not settings.v2_auth_enabled or settings.v2_jwt_secret is None or settings.cammate_login_password_hash is None:
            raise HTTPException(status_code=503, detail="Admin login is not configured; run: bash start.sh setup-user")
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        history = attempts.setdefault(client, deque())
        attempts.move_to_end(client)
        while history and history[0] <= now - 60:
            history.popleft()
        if len(history) >= 5:
            raise HTTPException(status_code=429, detail="Too many login attempts; try again later")
        history.append(now)
        if len(attempts) > 1024:
            attempts.popitem(last=False)
        try:
            async with semaphore:
                password_ok = await asyncio.to_thread(
                    verify_login_password, body.password, settings.cammate_login_password_hash.get_secret_value(),
                )
        except ValueError:
            raise HTTPException(status_code=503, detail="Admin login configuration is invalid") from None
        if not (hmac.compare_digest(body.username.encode(), settings.cammate_login_username.encode()) and password_ok):
            raise HTTPException(status_code=401, detail="Invalid username or password")
        issued = datetime.now(timezone.utc)
        token = jwt.encode({
            "sub": settings.cammate_login_username, "role": "admin", "iss": settings.v2_jwt_issuer,
            "aud": settings.v2_jwt_audience, "iat": issued, "exp": issued + timedelta(hours=1),
        }, settings.v2_jwt_secret.get_secret_value(), algorithm="HS256")
        return {"access_token": token, "token_type": "bearer", "expires_in": 3600}

    return router
