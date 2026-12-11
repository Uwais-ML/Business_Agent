import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from Backend.dependencies import get_user_op
from database.userop import PostgresUserOp

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    id: str
    email: str
    role: str


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET_KEY must contain at least 32 bytes.")
    return secret


def hash_password(password: str) -> str:
    password_bytes = password.encode("utf-8")
    if len(password_bytes) < 12:
        raise ValueError("Password must contain at least 12 bytes.")
    if len(password_bytes) > 72:
        raise ValueError("Password must contain no more than 72 bytes.")
    return bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        password_bytes = password.encode("utf-8")
        if len(password_bytes) > 72:
            return False
        return bcrypt.checkpw(password_bytes, password_hash.encode("ascii"))
    except (ValueError, TypeError):
        return False


def create_access_token(user_id: str) -> str:
    try:
        expires_minutes = int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", "60"))
    except ValueError as exc:
        raise RuntimeError("JWT_ACCESS_TOKEN_MINUTES must be an integer.") from exc
    if expires_minutes < 1:
        raise RuntimeError("JWT_ACCESS_TOKEN_MINUTES must be positive.")

    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": user_id,
            "iat": now,
            "exp": now + timedelta(minutes=expires_minutes),
        },
        _jwt_secret(),
        algorithm="HS256",
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    user_op: PostgresUserOp = Depends(get_user_op),
) -> AuthenticatedUser:
    unauthorized = HTTPException(
        status_code=401,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    try:
        payload = jwt.decode(
            credentials.credentials,
            _jwt_secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
        user_id = payload["sub"]
        if not isinstance(user_id, str) or not user_id:
            raise unauthorized
    except (jwt.PyJWTError, RuntimeError, KeyError) as exc:
        if isinstance(exc, RuntimeError):
            raise HTTPException(
                status_code=500, detail="JWT_SECRET_KEY is not configured securely."
            ) from exc
        raise unauthorized from exc

    user = await run_in_threadpool(user_op.get_user_by_id, user_id)
    if user is None:
        raise unauthorized
    return AuthenticatedUser(**user)


def require_admin(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return current_user