"""Stdlib HS256 OAuth2 Bearer JWT authentication and admin RBAC helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Literal

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from app.core.config import get_settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)


class TokenPayload(BaseModel):
    """Decoded OAuth2 JWT claims."""

    sub: str
    role: Literal["employee", "admin"]
    exp: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _jwt_secret() -> bytes:
    return get_settings().ADMIN_API_KEY.get_secret_value().encode("utf-8")


def create_access_token(
    subject: str,
    role: Literal["employee", "admin"],
    expires_seconds: int = 3600,
) -> str:
    """Create a stdlib HS256-signed JWT access token."""
    header = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload_dict = {
        "sub": subject,
        "role": role,
        "exp": int(time.time()) + expires_seconds,
    }
    payload = _b64url_encode(
        json.dumps(payload_dict, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}"
    signature = _b64url_encode(
        hmac.new(_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    )
    return f"{signing_input}.{signature}"


def verify_access_token(token: str) -> TokenPayload:
    """Verify HS256 JWT signature and expiration; raise 401 on failure."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid access token format.",
        )

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}"
    expected_sig = _b64url_encode(
        hmac.new(_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token signature.",
        )

    try:
        raw_payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        payload = TokenPayload.model_validate(raw_payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token payload.",
        ) from exc

    if payload.exp <= int(time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
        )
    return payload


async def require_admin(
    bearer_token: str | None = Depends(oauth2_scheme),
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> TokenPayload:
    """Require either a valid admin JWT Bearer token or matching X-Admin-Key header."""
    admin_secret = get_settings().ADMIN_API_KEY.get_secret_value()

    if x_admin_key is not None:
        if hmac.compare_digest(x_admin_key, admin_secret):
            return TokenPayload(
                sub="admin-api-key",
                role="admin",
                exp=int(time.time()) + 3600,
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-Admin-Key.",
        )

    if bearer_token:
        payload = verify_access_token(bearer_token)
        if payload.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required.",
            )
        return payload

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
    )


async def get_optional_user(
    bearer_token: str | None = Depends(oauth2_scheme),
) -> TokenPayload | None:
    """Verify Bearer JWT if supplied, or return None for anonymous co-pilot access."""
    if not bearer_token:
        return None
    return verify_access_token(bearer_token)
