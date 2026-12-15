"""Grounding resource -- image and video grounding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from ..types import GroundDecision, VideoGroundDecision
from .._files import FileInput

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport


class GroundingResource:
    """Visual grounding -- locate objects in images and video."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    def image(
        self,
        *,
        question: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        mode: Optional[str] = None,
        min_region_patches: Optional[int] = None,
        allow_abstain: Optional[bool] = None,
        domain: Optional[str] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        state: Optional[str] = None,
    ) -> GroundDecision:
        """Locate objects in images via open-vocabulary visual grounding.

        Returns bounding boxes with coordinates normalized to [0, 1000].

        Args:
            question: What to find (e.g. 'the invoice total'). Empty detects broadly.
            images: The image(s) to search (dicts with 'url' or 'b64'+'mime', file paths, or file objects).
            mode: Grounding mode ('fast' or 'deep').
            min_region_patches: Minimum patch count for a detected region.
            allow_abstain: Whether the model may abstain when uncertain.
            domain: Optional domain hint.
            documents: Deprecated; ignored by v1.1.0 ``/ground`` unless explicitly passed.
            state: Deprecated; ignored by v1.1.0 ``/ground`` unless explicitly passed.

        Returns:
            A GroundDecision with detected regions.
        """
        body: Dict[str, Any] = {
            "question": question,
            "images": images,
            "mode": mode,
            "min_region_patches": min_region_patches,
            "allow_abstain": allow_abstain,
            "domain": domain,
        }
        if documents is not None:
            body["documents"] = documents
        if state is not None:
            body["state"] = state
        return self._http.post("/ground", body, GroundDecision)

    def video(
        self,
        *,
        video: Union[Dict[str, Any], FileInput],
        question: Optional[str] = None,
        query: Optional[str] = None,
        kind: str = "object",
        coarse_step: Optional[float] = None,
        fine_resolution: Optional[float] = None,
        boxes_on_hits: Optional[bool] = None,
        max_probes: Optional[int] = None,
        allow_abstain: Optional[bool] = None,
        domain: Optional[str] = None,
    ) -> VideoGroundDecision:
        """Locate objects or events in video via unified ``POST /ground``.

        Args:
            video: Video reference (dict with 'url' or 'b64', optional 'mime', 'max_edge',
                file path, or file object).
            question: What to find in the video.
            query: Deprecated alias for ``question``.
            kind: 'object' (temporal intervals with boxes) or 'event' (onset timestamps).
            coarse_step: Seconds between coarse scan samples (default 5.0).
            fine_resolution: Seconds between fine scan samples (default 0.5).
            boxes_on_hits: Whether to return per-frame bounding boxes (default True).
            max_probes: Maximum number of frames to probe (default 200).
            allow_abstain: Whether the model may abstain.
            domain: Optional domain hint.

        Returns:
            A VideoGroundDecision with detected hits.
        """
        resolved_question = question if question is not None else query
        if resolved_question is None:
            raise ValueError("Provide 'question' (or deprecated alias 'query') for video grounding.")
        return self._http.post("/ground", {
            "video": video,
            "question": resolved_question,
            "kind": kind,
            "coarse_step": coarse_step,
            "fine_resolution": fine_resolution,
            "boxes_on_hits": boxes_on_hits,
            "max_probes": max_probes,
            "allow_abstain": allow_abstain,
            "domain": domain,
        }, VideoGroundDecision)


class AsyncGroundingResource:
    """Async version of GroundingResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def image(self, **kwargs: Any) -> GroundDecision:
        """Open-vocabulary visual grounding."""
        return await self._http.post("/ground", kwargs, GroundDecision)

    async def video(self, **kwargs: Any) -> VideoGroundDecision:
        """Locate objects or events in video via unified POST /ground."""
        body = dict(kwargs)
        if "question" not in body or body["question"] is None:
            if "query" in body and body["query"] is not None:
                body["question"] = body.pop("query")
            else:
                raise ValueError("Provide 'question' (or deprecated alias 'query') for video grounding.")
        else:
            body.pop("query", None)
        return await self._http.post("/ground", body, VideoGroundDecision)
