"""HTTP transport layer with retries and backoff."""

from __future__ import annotations

import json
import math
import time
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union

import httpx

from ._files import MultipartFileTuple, extract_files, has_files

from ._errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

logger = logging.getLogger("bivia")

T = TypeVar("T")

_StatusErrorCls = Union[
    Type[BadRequestError],
    Type[AuthenticationError],
    Type[PermissionDeniedError],
    Type[NotFoundError],
    Type[PayloadTooLargeError],
    Type[UnprocessableEntityError],
    Type[RateLimitError],
]

_STATUS_ERROR_MAP: Dict[int, _StatusErrorCls] = {
    400: BadRequestError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    413: PayloadTooLargeError,
    422: UnprocessableEntityError,
    429: RateLimitError,
}

_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}
_RETRY_AFTER_STATUS_CODES = {429, 503}
_MAX_RETRY_AFTER_SECONDS = 60.0


def _should_retry(status_code: int) -> bool:
    return status_code in _RETRYABLE_STATUS_CODES or status_code >= 500


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff: 0.5s, 1s, 2s, ... capped at 8s."""
    return min(0.5 * (2 ** attempt), 8.0)


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into a capped delay in seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if not math.isfinite(seconds):
            return None
        return min(max(0.0, seconds), _MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        delta = (target - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delta):
            return None
        return min(max(0.0, delta), _MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError, OverflowError):
        return None


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Compute retry delay, honoring Retry-After on 429 and 503 responses."""
    if response.status_code in _RETRY_AFTER_STATUS_CODES:
        retry_after = _parse_retry_after(response.headers.get("retry-after"))
        if retry_after is not None:
            return retry_after
    return _backoff_delay(attempt)


def _format_detail_list(items: List[Any]) -> str:
    parts: List[str] = []
    for item in items:
        if isinstance(item, dict) and "msg" in item:
            loc = item.get("loc")
            if isinstance(loc, (list, tuple)) and loc:
                prefix = ".".join(str(p) for p in loc)
                parts.append(f"{prefix}: {item['msg']}")
            else:
                parts.append(str(item["msg"]))
        else:
            parts.append(str(item))
    return "; ".join(parts)


def _format_error_message(body: Any, status_code: int) -> str:
    if isinstance(body, dict):
        if "detail" in body:
            detail = body["detail"]
            if isinstance(detail, str) and detail.strip():
                return detail
            if isinstance(detail, list) and detail:
                return _format_detail_list(detail)
            if detail is not None and not isinstance(detail, (str, list)):
                return str(detail)
        if isinstance(body.get("message"), str) and body["message"].strip():
            return body["message"]
        if body.get("error") is not None:
            err = body["error"]
            if isinstance(err, dict) and isinstance(err.get("message"), str) and err["message"].strip():
                msg = err["message"]
            else:
                msg = str(err).strip()
            if msg:
                limit_mb = body.get("limit_mb")
                if limit_mb is not None:
                    return f"{msg} (limit: {limit_mb} MB)"
                return msg
        return str(body) if body else f"HTTP {status_code}"
    if isinstance(body, list) and body:
        return _format_detail_list(body)
    if isinstance(body, str) and body.strip():
        return body
    return f"HTTP {status_code}"


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    try:
        body = response.json()
    except Exception:
        body = response.text
    message = _format_error_message(body, response.status_code)
    error_cls = _STATUS_ERROR_MAP.get(response.status_code)
    if error_cls is not None:
        raise error_cls(message=str(message), body=body, response=response)
    if response.status_code >= 500:
        raise InternalServerError(
            message=str(message),
            status_code=response.status_code,
            body=body,
            response=response,
        )
    raise APIStatusError(
        message=str(message),
        status_code=response.status_code,
        body=body,
        response=response,
    )


class HTTPTransport:
    """Synchronous HTTP transport with retries and exponential backoff."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        from ._version import VERSION
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        reserved = {"authorization", "accept", "content-type"}
        extra = {k: v for k, v in (default_headers or {}).items() if k.lower() not in reserved}
        if not any(k.lower() == "x-a8-client-app" for k in extra):
            extra["X-A8-Client-App"] = f"bivia-python/{VERSION}"
        self._client = httpx.Client(
            headers={
                **extra,
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            timeout=timeout,
        )

    def _request(self, method: str, path: str, *, json: Optional[Dict[str, Any]] = None) -> httpx.Response:
        url = f"{self._base_url}{path}"
        last_exc: Optional[Exception] = None

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.request(method, url, json=json)

                if _should_retry(response.status_code) and attempt < self._max_retries:
                    delay = _retry_delay(response, attempt)
                    logger.debug(
                        "Retrying %s %s (status %d) in %.1fs",
                        method, path, response.status_code, delay,
                    )
                    time.sleep(delay)
                    continue

                return response

            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    delay = _backoff_delay(attempt)
                    logger.debug("Connection error on %s %s, retrying in %.1fs", method, path, delay)
                    time.sleep(delay)
                    continue
                raise APIConnectionError(message=f"Connection error: {exc}", cause=exc) from exc

            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    delay = _backoff_delay(attempt)
                    logger.debug("Timeout on %s %s, retrying in %.1fs", method, path, delay)
                    time.sleep(delay)
                    continue
                raise APITimeoutError() from exc

        raise APIConnectionError(message="Max retries exceeded.", cause=last_exc)  # type: ignore[arg-type]

    def _request_multipart(
        self, path: str, *, json_body: Dict[str, Any], files: List[MultipartFileTuple]
    ) -> httpx.Response:
        url = f"{self._base_url}{path}"
        last_exc: Optional[Exception] = None
        # Server expects: "json" as a plain form field (not a file), files as named parts
        data = {"json": json.dumps(json_body)}

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.request(
                    "POST", url, data=data, files=files,
                )
                if _should_retry(response.status_code) and attempt < self._max_retries:
                    delay = _retry_delay(response, attempt)
                    time.sleep(delay)
                    continue
                return response
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(_backoff_delay(attempt))
                    continue
                raise APIConnectionError(message=f"Connection error: {exc}", cause=exc) from exc
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(_backoff_delay(attempt))
                    continue
                raise APITimeoutError() from exc
        raise APIConnectionError(message="Max retries exceeded.", cause=last_exc)  # type: ignore[arg-type]

    def post_json(
        self,
        path: str,
        body: Dict[str, Any],
        *,
        allow_multipart: bool = True,
    ) -> Any:
        """POST JSON (or multipart if files are detected and allowed) and return raw JSON."""
        cleaned = {k: v for k, v in body.items() if v is not None}
        if has_files(cleaned):
            if not allow_multipart:
                raise ValueError(
                    f"Multipart file uploads are not supported on {path}. "
                    "Pass inline JSON references (e.g. URL or base64) instead."
                )
            json_body, files = extract_files(cleaned)
            response = self._request_multipart(path, json_body=json_body, files=files)
        else:
            response = self._request("POST", path, json=cleaned)
        _raise_for_status(response)
        return response.json()

    def post(
        self,
        path: str,
        body: Dict[str, Any],
        model: Union[Type[T], Callable[[Any], T]],
        *,
        allow_multipart: bool = True,
    ) -> T:
        """POST JSON (or multipart if files are detected) and return a parsed model."""
        data = self.post_json(path, body, allow_multipart=allow_multipart)
        if hasattr(model, "model_validate"):
            return model.model_validate(data)  # type: ignore[union-attr]
        return model(data)  # type: ignore[operator]

    def get(self, path: str, model: Type[T]) -> T:
        """GET and return a parsed Pydantic model."""
        response = self._request("GET", path)
        _raise_for_status(response)
        return model.model_validate(response.json())  # type: ignore[attr-defined]

    def close(self) -> None:
        self._client.close()


class AsyncHTTPTransport:
    """Asynchronous HTTP transport with retries and exponential backoff."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        from ._version import VERSION
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        reserved = {"authorization", "accept", "content-type"}
        extra = {k: v for k, v in (default_headers or {}).items() if k.lower() not in reserved}
        if not any(k.lower() == "x-a8-client-app" for k in extra):
            extra["X-A8-Client-App"] = f"bivia-python/{VERSION}"
        self._client = httpx.AsyncClient(
            headers={
                **extra,
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            timeout=timeout,
        )

    async def _request(self, method: str, path: str, *, json: Optional[Dict[str, Any]] = None) -> httpx.Response:
        import asyncio

        url = f"{self._base_url}{path}"
        last_exc: Optional[Exception] = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(method, url, json=json)

                if _should_retry(response.status_code) and attempt < self._max_retries:
                    delay = _retry_delay(response, attempt)
                    logger.debug(
                        "Retrying %s %s (status %d) in %.1fs",
                        method, path, response.status_code, delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                return response

            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    delay = _backoff_delay(attempt)
                    logger.debug("Connection error on %s %s, retrying in %.1fs", method, path, delay)
                    await asyncio.sleep(delay)
                    continue
                raise APIConnectionError(message=f"Connection error: {exc}", cause=exc) from exc

            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    delay = _backoff_delay(attempt)
                    logger.debug("Timeout on %s %s, retrying in %.1fs", method, path, delay)
                    await asyncio.sleep(delay)
                    continue
                raise APITimeoutError() from exc

        raise APIConnectionError(message="Max retries exceeded.", cause=last_exc)  # type: ignore[arg-type]

    async def _request_multipart(
        self, path: str, *, json_body: Dict[str, Any], files: List[MultipartFileTuple]
    ) -> httpx.Response:
        import asyncio

        url = f"{self._base_url}{path}"
        last_exc: Optional[Exception] = None
        data = {"json": json.dumps(json_body)}

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(
                    "POST", url, data=data, files=files,
                )
                if _should_retry(response.status_code) and attempt < self._max_retries:
                    await asyncio.sleep(_retry_delay(response, attempt))
                    continue
                return response
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(_backoff_delay(attempt))
                    continue
                raise APIConnectionError(message=f"Connection error: {exc}", cause=exc) from exc
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(_backoff_delay(attempt))
                    continue
                raise APITimeoutError() from exc
        raise APIConnectionError(message="Max retries exceeded.", cause=last_exc)  # type: ignore[arg-type]

    async def post_json(
        self,
        path: str,
        body: Dict[str, Any],
        *,
        allow_multipart: bool = True,
    ) -> Any:
        """POST JSON (or multipart if files are detected and allowed) and return raw JSON."""
        cleaned = {k: v for k, v in body.items() if v is not None}
        if has_files(cleaned):
            if not allow_multipart:
                raise ValueError(
                    f"Multipart file uploads are not supported on {path}. "
                    "Pass inline JSON references (e.g. URL or base64) instead."
                )
            json_body, files = extract_files(cleaned)
            response = await self._request_multipart(path, json_body=json_body, files=files)
        else:
            response = await self._request("POST", path, json=cleaned)
        _raise_for_status(response)
        return response.json()

    async def post(
        self,
        path: str,
        body: Dict[str, Any],
        model: Union[Type[T], Callable[[Any], T]],
        *,
        allow_multipart: bool = True,
    ) -> T:
        """POST JSON (or multipart if files are detected) and return a parsed model."""
        data = await self.post_json(path, body, allow_multipart=allow_multipart)
        if hasattr(model, "model_validate"):
            return model.model_validate(data)  # type: ignore[union-attr]
        return model(data)  # type: ignore[operator]

    async def get(self, path: str, model: Type[T]) -> T:
        """GET and return a parsed Pydantic model."""
        response = await self._request("GET", path)
        _raise_for_status(response)
        return model.model_validate(response.json())  # type: ignore[attr-defined]

    async def close(self) -> None:
        await self._client.aclose()
