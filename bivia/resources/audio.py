"""Audio resource -- paralinguistic and acoustic attribute classification."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Sequence, Union

from .._files import FileInput
from ..types import AudioAttributeDecision

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport


def _normalize_audio(audio: Sequence[Union[Dict[str, Any], FileInput]]) -> list[Any]:
    if isinstance(audio, (str, bytes)):
        raise TypeError("audio must be a sequence of audio inputs (e.g. [path]), not a bare str or bytes.")
    return list(audio)


class AudioResource:
    """Audio attribute classification (POST /audio/attribute)."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    def attribute(
        self,
        *,
        attr: str,
        audio: Sequence[Union[Dict[str, Any], FileInput]],
    ) -> AudioAttributeDecision:
        """Classify an acoustic or paralinguistic attribute of an audio clip.

        Args:
            attr: Attribute to classify -- ``'emotion'``, ``'condition'``,
                or ``'sound_event'``.
            audio: Sequence containing the audio clip (dict with ``url`` or
                ``b64``/``mime``, file path, or file object).

        Returns:
            An AudioAttributeDecision with top label and class probability scores.
        """
        return self._http.post(
            "/audio/attribute",
            {"attr": attr, "audio": _normalize_audio(audio)},
            AudioAttributeDecision,
        )


class AsyncAudioResource:
    """Async version of AudioResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def attribute(
        self,
        *,
        attr: str,
        audio: Sequence[Union[Dict[str, Any], FileInput]],
    ) -> AudioAttributeDecision:
        """Classify an acoustic or paralinguistic attribute of an audio clip."""
        return await self._http.post(
            "/audio/attribute",
            {"attr": attr, "audio": _normalize_audio(audio)},
            AudioAttributeDecision,
        )
