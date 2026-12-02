"""JWT verification and role dependencies for authenticated APIs."""

from dataclasses import dataclass
import base64
import hashlib
import hmac
import os
from enum import Enum
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError

from app.config import Settings


class UserRole(str, Enum):
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"


_ROLE_LEVEL = {
    UserRole.VIEWER: 0,
    UserRole.OPERATOR: 1,
    UserRole.ADMIN: 2,
}

_SCRYPT_N = 32768
_SCRYPT_R = 8
_SCRYPT_P = 1


def hash_login_password(password: str) -> str:
    if not 8 <= len(password) <= 256:
        raise ValueError("Password must contain 8 to 256 characters")
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        dklen=32, maxmem=128 * 1024 * 1024,
    )
    return "scrypt$" + base64.urlsafe_b64encode(salt).decode() + "$" + base64.urlsafe_b64encode(digest).decode()


def verify_login_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, encoded_salt, encoded_digest = stored_hash.split("$")
        salt = base64.b64decode(encoded_salt, altchars=b"-_", validate=True)
        expected = base64.b64decode(encoded_digest, altchars=b"-_", validate=True)
    except (ValueError, TypeError):
        raise ValueError("Configured login password hash is invalid") from None
    if algorithm != "scrypt" or len(salt) != 16 or len(expected) != 32:
        raise ValueError("Configured login password hash is invalid")
    actual = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        dklen=32, maxmem=128 * 1024 * 1024,
    )
    return hmac.compare_digest(actual, expected)


def has_role(role: UserRole, minimum_role: UserRole) -> bool:
    return _ROLE_LEVEL[role] >= _ROLE_LEVEL[minimum_role]


@dataclass(frozen=True)
class Principal:
    subject: str
    role: UserRole


class JWTAuthenticator:
    def __init__(self, settings: Settings):
        if not settings.v2_auth_enabled or settings.v2_jwt_secret is None:
            raise ValueError("JWT authentication is not enabled or configured")
        if not settings.v2_jwt_issuer or not settings.v2_jwt_audience:
            raise ValueError("JWT issuer and audience are required")
        self._secret = settings.v2_jwt_secret.get_secret_value()
        self._issuer = settings.v2_jwt_issuer
        self._audience = settings.v2_jwt_audience
        self._bearer = HTTPBearer(auto_error=False)

    def authenticate(self, token: str) -> Principal:
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],
                issuer=self._issuer,
                audience=self._audience,
                options={"require": ["exp", "sub", "role"]},
            )
        except InvalidTokenError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

        subject = claims.get("sub")
        role = claims.get("role")
        if not isinstance(subject, str) or not subject:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token subject")
        try:
            parsed_role = UserRole(role)
        except (ValueError, TypeError):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token has no recognized role") from None
        return Principal(subject=subject, role=parsed_role)

    def require_role(self, minimum_role: UserRole):
        async def dependency(
            credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(self._bearer)],
        ) -> Principal:
            if credentials is None or credentials.scheme.lower() != "bearer":
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Bearer token required",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            principal = self.authenticate(credentials.credentials)
            if not has_role(principal.role, minimum_role):
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role")
            return principal

        return dependency
