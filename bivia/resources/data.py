"""Data science resource -- decisions over raw numeric signals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

from .._files import FileInput
from ..types import DataDecisionResult, SignalRef, parse_decision

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport

SignalInput = Union[Dict[str, Any], SignalRef, FileInput]


def _normalize_signals(signals: Optional[Sequence[SignalInput]]) -> Optional[List[Any]]:
    if signals is None:
        return None
    if isinstance(signals, (str, bytes)):
        raise TypeError("signals must be a sequence of signal inputs (e.g. [path]), not a bare str or bytes.")
    normalized: List[Any] = []
    for item in signals:
        if isinstance(item, SignalRef):
            normalized.append(item.model_dump(exclude_none=True))
        else:
            normalized.append(item)
    return normalized


class DataResource:
    """Decisions over raw numeric signals."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    def decide(
        self,
        *,
        question: str,
        signals: Optional[Sequence[SignalInput]] = None,
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        options: Optional[Sequence[Any]] = None,
        kind: Optional[str] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> DataDecisionResult:
        """Make a decision based on raw numeric signals.

        The server profiles the signal data (statistics, distribution, anomalies)
        and folds the analysis into context before deciding.

        Args:
            question: The question to decide.
            signals: Raw numeric signals as dicts, ``SignalRef`` models (1-D, 2-D,
                or base64 buffers), or CSV/JSON file paths / file objects (uploaded
                as multipart ``signal`` parts).
            state: Optional text context.
            images: Optional images.
            audio: Optional audio clips.
            documents: Optional documents.
            options: Candidate answers. Required for useful choice/set results.
            kind: Decision type -- ``'set'`` (default), ``'choice'``, ``'boolean'``,
                ``'insights'`` (ranked statistical findings), or ``'when'``
                (temporal event localization).
            domain: Optional domain hint.
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace.
            allow_abstain: Whether the model may abstain.

        Returns:
            A SetDecision, ChoiceDecision, BooleanDecision, InsightsDecision,
            LocalizationDecision, or CategoricalDecision depending on ``kind``.
        """
        body: Dict[str, Any] = {
            "question": question,
            "signals": _normalize_signals(signals),
            "state": state,
            "images": images,
            "audio": audio,
            "documents": documents,
            "options": list(options) if options is not None else None,
            "kind": kind,
            "domain": domain,
            "mode": mode,
            "think": think,
            "allow_abstain": allow_abstain,
        }
        return self._http.post("/ds", body, parse_decision)


class AsyncDataResource:
    """Async version of DataResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def decide(self, **kwargs: Any) -> DataDecisionResult:
        """Make a decision based on raw numeric signals."""
        body = dict(kwargs)
        if "signals" in body:
            body["signals"] = _normalize_signals(body["signals"])
        if "options" in body and body["options"] is not None:
            body["options"] = list(body["options"])
        return await self._http.post("/ds", body, parse_decision)
