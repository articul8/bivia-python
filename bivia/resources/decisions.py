"""Decisions resource -- boolean, choice, decide, score, set, span."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union, overload

from ..types import (
    BooleanDecision,
    ChoiceDecision,
    DecisionResult,
    QuestionBatchResponse,
    ScoreDecision,
    SetDecision,
    SpanDecision,
    parse_decision,
)
from .._files import FileInput

if TYPE_CHECKING:
    from .._http import AsyncHTTPTransport, HTTPTransport

QuestionInput = Union[str, Sequence[str]]


def _normalize_question(question: Optional[QuestionInput]) -> Optional[Union[str, List[str]]]:
    if question is None or isinstance(question, str):
        return question
    return list(question)


class DecisionsResource:
    """Access to the six decision endpoints: boolean, choice, create (decide), score, multi_select (set), span."""

    def __init__(self, http: HTTPTransport) -> None:
        self._http = http

    @overload
    def boolean(
        self,
        *,
        question: str,
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> BooleanDecision: ...

    @overload
    def boolean(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def boolean(
        self,
        *,
        question: Sequence[str],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[BooleanDecision, QuestionBatchResponse]: ...

    def boolean(
        self,
        *,
        question: QuestionInput,
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[BooleanDecision, QuestionBatchResponse]:
        """Yes/no decision with calibrated probability.

        Args:
            question: The question to decide, or a sequence of questions for batching.
            state: Text context for the decision.
            images: Images as dicts (url/b64), file paths, or file objects.
            audio: Audio clips as dicts (url/b64), file paths, or file objects.
            documents: Documents as dicts (url/b64), file paths, or file objects.
            domain: Optional domain hint (e.g. 'finance').
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace before deciding.
            allow_abstain: Whether the model may abstain if not confident.

        Returns:
            A BooleanDecision (subclass of CategoricalDecision), or a
            QuestionBatchResponse when ``question`` is a sequence of strings.
        """
        return self._http.post("/boolean", {
            "question": _normalize_question(question), "state": state, "images": images, "audio": audio,
            "documents": documents, "domain": domain, "mode": mode, "think": think,
            "allow_abstain": allow_abstain,
        }, parse_decision)

    @overload
    def choice(
        self,
        *,
        question: str,
        choices: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> ChoiceDecision: ...

    @overload
    def choice(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        choices: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def choice(
        self,
        *,
        question: Sequence[str],
        choices: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[ChoiceDecision, QuestionBatchResponse]: ...

    def choice(
        self,
        *,
        question: QuestionInput,
        choices: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[ChoiceDecision, QuestionBatchResponse]:
        """Pick one from a list of choices.

        Args:
            question: The question to decide, or a sequence of questions for batching.
            choices: The options to choose from (2-26 items).
            state: Text context for the decision.
            images: Optional images.
            audio: Optional audio clips.
            documents: Optional documents.
            domain: Optional domain hint.
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace.
            allow_abstain: Whether the model may abstain.

        Returns:
            A ChoiceDecision (subclass of CategoricalDecision), or a
            QuestionBatchResponse when ``question`` is a sequence of strings.
        """
        return self._http.post("/choice", {
            "question": _normalize_question(question), "choices": list(choices), "state": state,
            "images": images, "audio": audio, "documents": documents,
            "domain": domain, "mode": mode, "think": think,
            "allow_abstain": allow_abstain,
        }, parse_decision)

    @overload
    def create(
        self,
        *,
        question: Optional[str] = None,
        state: str = "",
        outcomes: Optional[Sequence[Any]] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> DecisionResult: ...

    @overload
    def create(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        state: str = "",
        outcomes: Optional[Sequence[Any]] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def create(
        self,
        *,
        question: Sequence[str],
        state: str = "",
        outcomes: Optional[Sequence[Any]] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[DecisionResult, QuestionBatchResponse]: ...

    def create(
        self,
        *,
        question: Optional[QuestionInput] = None,
        state: str = "",
        outcomes: Optional[Sequence[Any]] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[DecisionResult, QuestionBatchResponse]:
        """Auto-detect the best decision type from the question (or spoken audio command).

        Args:
            question: The question to decide, a sequence of questions for batching,
                or omitted when ``audio`` carries a spoken command.
            state: Text context for the decision.
            outcomes: Candidate outcomes (2-26 items). When omitted, the model
                infers options from the question text.
            images: Optional images.
            audio: Optional audio clips (may carry a spoken command when ``question`` is omitted).
            documents: Optional documents.
            domain: Optional domain hint.
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace.
            allow_abstain: Whether the model may abstain.

        Returns:
            The auto-detected decision model (BooleanDecision, ChoiceDecision,
            CategoricalDecision, ScoreDecision, SetDecision, SpanDecision, or
            GroundDecision), or a QuestionBatchResponse when ``question`` is a sequence.
        """
        body: Dict[str, Any] = {
            "question": _normalize_question(question), "state": state, "images": images, "audio": audio,
            "documents": documents, "domain": domain, "mode": mode, "think": think,
            "allow_abstain": allow_abstain,
        }
        if outcomes is not None:
            body["outcomes"] = list(outcomes)
        return self._http.post("/decide", body, parse_decision)

    @overload
    def score(
        self,
        *,
        question: str,
        state: str = "",
        range: Optional[List[float]] = None,
        buckets: Optional[int] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> ScoreDecision: ...

    @overload
    def score(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        state: str = "",
        range: Optional[List[float]] = None,
        buckets: Optional[int] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def score(
        self,
        *,
        question: Sequence[str],
        state: str = "",
        range: Optional[List[float]] = None,
        buckets: Optional[int] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[ScoreDecision, QuestionBatchResponse]: ...

    def score(
        self,
        *,
        question: QuestionInput,
        state: str = "",
        range: Optional[List[float]] = None,
        buckets: Optional[int] = None,
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[ScoreDecision, QuestionBatchResponse]:
        """Numeric score on a scale.

        Args:
            question: The question to decide, or a sequence of questions for batching.
            state: Text context for the decision.
            range: Inclusive [low, high] of the numeric scale (default [0, 1]).
            buckets: Number of evenly spaced levels (default 11, valid range 2..26).
            images: Optional images.
            audio: Optional audio clips.
            documents: Optional documents.
            domain: Optional domain hint.
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace.
            allow_abstain: Whether the model may abstain.

        Returns:
            A ScoreDecision with the expected value and per-level probabilities,
            or a QuestionBatchResponse when ``question`` is a sequence of strings.
        """
        return self._http.post("/score", {
            "question": _normalize_question(question), "state": state, "range": range, "buckets": buckets,
            "images": images, "audio": audio, "documents": documents,
            "domain": domain, "mode": mode, "think": think,
            "allow_abstain": allow_abstain,
        }, parse_decision)

    @overload
    def multi_select(
        self,
        *,
        question: str,
        options: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> SetDecision: ...

    @overload
    def multi_select(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        options: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def multi_select(
        self,
        *,
        question: Sequence[str],
        options: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[SetDecision, QuestionBatchResponse]: ...

    def multi_select(
        self,
        *,
        question: QuestionInput,
        options: Sequence[Any],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
        mode: Optional[str] = None,
        think: Optional[bool] = None,
        allow_abstain: Optional[bool] = None,
    ) -> Union[SetDecision, QuestionBatchResponse]:
        """Multi-select from a list (zero or more may be selected).

        Args:
            question: The question to decide, or a sequence of questions for batching.
            options: The options to select from.
            state: Text context for the decision.
            images: Optional images.
            audio: Optional audio clips.
            documents: Optional documents.
            domain: Optional domain hint.
            mode: 'fast' (default) or 'deep'.
            think: Whether to allow a reasoning trace.
            allow_abstain: Whether the model may abstain.

        Returns:
            A SetDecision with selected options and per-option probabilities,
            or a QuestionBatchResponse when ``question`` is a sequence of strings.
        """
        return self._http.post("/set", {
            "question": _normalize_question(question), "options": list(options), "state": state,
            "images": images, "audio": audio, "documents": documents,
            "domain": domain, "mode": mode, "think": think,
            "allow_abstain": allow_abstain,
        }, parse_decision)

    @overload
    def span(
        self,
        *,
        question: str,
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
    ) -> SpanDecision: ...

    @overload
    def span(
        self,
        *,
        question: Union[List[str], Tuple[str, ...]],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
    ) -> QuestionBatchResponse: ...

    @overload
    def span(
        self,
        *,
        question: Sequence[str],
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
    ) -> Union[SpanDecision, QuestionBatchResponse]: ...

    def span(
        self,
        *,
        question: QuestionInput,
        state: str = "",
        images: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        audio: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        documents: Optional[List[Union[Dict[str, Any], FileInput]]] = None,
        domain: Optional[str] = None,
    ) -> Union[SpanDecision, QuestionBatchResponse]:
        """Locate text spans in the input.

        Note: /span always runs in fast mode. Sending mode='deep' or think=True
        is rejected (422).

        Args:
            question: What to locate in the text, or a sequence of questions for batching.
            state: The text to search for spans in.
            images: Optional images.
            audio: Optional audio clips.
            documents: Optional documents.
            domain: Optional domain hint.

        Returns:
            A SpanDecision with character offset ranges into the state text,
            or a QuestionBatchResponse when ``question`` is a sequence of strings.
        """
        return self._http.post("/span", {
            "question": _normalize_question(question), "state": state, "images": images,
            "audio": audio, "documents": documents, "domain": domain,
        }, parse_decision)


class AsyncDecisionsResource:
    """Async version of DecisionsResource."""

    def __init__(self, http: AsyncHTTPTransport) -> None:
        self._http = http

    async def boolean(self, **kwargs: Any) -> Union[BooleanDecision, QuestionBatchResponse]:
        """Yes/no decision with calibrated probability."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        return await self._http.post("/boolean", kwargs, parse_decision)

    async def choice(self, **kwargs: Any) -> Union[ChoiceDecision, QuestionBatchResponse]:
        """Pick one from a list of choices."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        if "choices" in kwargs and not isinstance(kwargs["choices"], list):
            kwargs["choices"] = list(kwargs["choices"])
        return await self._http.post("/choice", kwargs, parse_decision)

    async def create(self, **kwargs: Any) -> Union[DecisionResult, QuestionBatchResponse]:
        """Auto-detect decision type from the question."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        if "outcomes" in kwargs and kwargs["outcomes"] is not None:
            kwargs["outcomes"] = list(kwargs["outcomes"])
        return await self._http.post("/decide", kwargs, parse_decision)

    async def score(self, **kwargs: Any) -> Union[ScoreDecision, QuestionBatchResponse]:
        """Numeric score on a scale."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        return await self._http.post("/score", kwargs, parse_decision)

    async def multi_select(self, **kwargs: Any) -> Union[SetDecision, QuestionBatchResponse]:
        """Multi-select from a list."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        if "options" in kwargs and not isinstance(kwargs["options"], list):
            kwargs["options"] = list(kwargs["options"])
        return await self._http.post("/set", kwargs, parse_decision)

    async def span(self, **kwargs: Any) -> Union[SpanDecision, QuestionBatchResponse]:
        """Locate text spans in the input."""
        if "question" in kwargs:
            kwargs["question"] = _normalize_question(kwargs["question"])
        return await self._http.post("/span", kwargs, parse_decision)
