"""Batch resource -- multiple typed questions in one request."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

from ..types import BatchResponse, SignalRef
from .data import _normalize_signals

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport


class BatchResource:
    """Send multiple typed questions against the same context in a single request."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    def create(
        self,
        *,
        questions: Dict[str, Any],
        state: str = "",
        images: Optional[List[Dict[str, Any]]] = None,
        audio: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
        signals: Optional[Sequence[Union[Dict[str, Any], SignalRef]]] = None,
        assets: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> BatchResponse:
        """Send multiple named, independently-typed questions in one request.

        Note: ``POST /v1/systemone`` is JSON-only and does not accept multipart
        file uploads. Pass inline JSON references (URLs/base64) or ``assets``.

        Args:
            questions: Map of question name to typed question definition.
            state: Shared text context for all questions.
            images: Optional shared images (JSON refs only).
            audio: Optional shared audio clips (JSON refs only).
            documents: Optional shared documents (JSON refs only).
            signals: Optional raw numeric signals (JSON refs only).
            assets: Optional named assets map ``{name: {type, format, data_base64}}``.
            model: Accepted for compatibility (response model is always dec-1).
            mode: 'fast' (default) or 'deep'.

        Returns:
            A BatchResponse with named answers keyed by question name.
        """
        return self._http.post(
            "/v1/systemone",
            {
                "questions": questions,
                "state": state,
                "images": images,
                "audio": audio,
                "documents": documents,
                "signals": _normalize_signals(signals),
                "assets": assets,
                "model": model,
                "mode": mode,
            },
            BatchResponse,
            allow_multipart=False,
        )


class AsyncBatchResource:
    """Async version of BatchResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def create(self, **kwargs: Any) -> BatchResponse:
        """Send multiple named, independently-typed questions in one request."""
        body = dict(kwargs)
        if "signals" in body:
            body["signals"] = _normalize_signals(body["signals"])
        return await self._http.post(
            "/v1/systemone",
            body,
            BatchResponse,
            allow_multipart=False,
        )
