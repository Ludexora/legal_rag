import hmac
import os
import threading
import time
from collections import defaultdict, deque
from contextvars import ContextVar

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

PUBLIC_PATHS = {"/health/live", "/health/ready"}
current_user_id: ContextVar[str | None] = ContextVar("current_user_id", default=None)


class ServiceAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)
        expected = os.getenv("RAG_INBOUND_TOKEN", "")
        if not expected:
            return JSONResponse({"detail": "Service authentication is not configured"}, status_code=503)
        authorization = request.headers.get("authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        if scheme.lower() != "bearer" or not supplied or not hmac.compare_digest(expected, supplied):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        user_id = request.headers.get("x-user-id")
        if not request.url.path.startswith("/vectordb/") and not user_id:
            return JSONResponse({"detail": "Authenticated user context is required"}, status_code=403)
        token = current_user_id.set(user_id)
        try:
            return await call_next(request)
        finally:
            current_user_id.reset(token)


class InMemoryRateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.limit = max(1, requests_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        if request.url.path.endswith("/ask"):
            identity = request.client.host if request.client else "unknown"
            now = time.monotonic()
            with self._lock:
                hits = self._hits[identity]
                while hits and hits[0] <= now - 60:
                    hits.popleft()
                if len(hits) >= self.limit:
                    return JSONResponse({"detail": "Too many requests"}, status_code=429)
                hits.append(now)
        return await call_next(request)
