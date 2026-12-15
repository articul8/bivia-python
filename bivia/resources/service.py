"""Service resource -- health and readiness checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..types import Health, Readiness

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport


class ServiceResource:
    """Service liveness and readiness probes."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    def health(self) -> Health:
        """Check service health and capabilities (GET /health)."""
        return self._http.get("/health", Health)

    def ready(self) -> Readiness:
        """Check whether the service is ready to serve requests (GET /ready)."""
        return self._http.get("/ready", Readiness)


class AsyncServiceResource:
    """Async version of ServiceResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def health(self) -> Health:
        """Check service health and capabilities (GET /health)."""
        return await self._http.get("/health", Health)

    async def ready(self) -> Readiness:
        """Check whether the service is ready to serve requests (GET /ready)."""
        return await self._http.get("/ready", Readiness)
