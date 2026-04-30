"""Auth middleware + login endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.config.auth import verify_key

logger = logging.getLogger(__name__)

router = APIRouter()

# ── Route access rules ─────────────────────────────────────────────────────
PUBLIC_PATHS = {"/api/health", "/api/login"}
USER_PATHS = {"/api/predict/ready", "/api/symptoms", "/api/predict"}


class AuthMiddleware(BaseHTTPMiddleware):
    """Verify Bearer token on every request except public paths."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Public paths: no auth required
        if path in PUBLIC_PATHS or not (path.startswith("/api/") or path.startswith("/ws/")):
            return await call_next(request)

        # Extract Bearer token
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})

        raw_key = auth_header.removeprefix("Bearer ").strip()
        if not raw_key:
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})

        # Verify key (constant-time)
        role = verify_key(raw_key)
        if role is None:
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})

        # Check route access
        if role == "admin":
            return await call_next(request)

        if role == "user" and path in USER_PATHS:
            return await call_next(request)

        return JSONResponse(status_code=401, content={"error": "Unauthorized"})


# ── Login endpoint ─────────────────────────────────────────────────────────

@router.post("/api/login")
async def login(request: Request):
    """Verify an auth key."""
    body = await request.json()
    raw_key = body.get("auth_key", "")
    role = verify_key(raw_key)
    return {"valid": role is not None}
