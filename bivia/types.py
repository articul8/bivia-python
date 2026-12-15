from __future__ import annotations

from typing import Any, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvidenceSpan(BaseModel):
    start: int
    end: int
    text: str
    document: Optional[str] = None


class Evidence(BaseModel):
    spans: list[EvidenceSpan] = Field(default_factory=list)


class Verification(BaseModel):
    performed: bool
    result: str


class DocumentNote(BaseModel):
    document: str
    status: str
    chars: Optional[int] = None
    tokens: Optional[int] = None
    truncated: Optional[bool] = None
    reason: Optional[str] = None


class _DecisionBase(BaseModel):
    """Shared envelope fields for all decision types."""
    status: str
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    mode: str
    policy: Optional[str] = None
    think_allowed: Optional[bool] = None
    thought: bool = False
    verification: Verification
    evidence: Evidence
    latency_ms: float
    model: str
    read_as: Optional[dict[str, Any]] = None
    command: Optional[str] = None
    input_tokens: Optional[int] = None
    context_tokens: Optional[int] = None
    processed_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    document_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None
    document_notes: Optional[list[DocumentNote]] = None


class CategoricalDecision(_DecisionBase):
    """Generic categorical decision (decide/choice/boolean)."""
    type: str
    value: Any = None
    probability: Optional[float] = None
    distribution: Optional[dict[str, float]] = None


class BooleanDecision(CategoricalDecision):
    """Yes/no decision."""
    type: str = "boolean"
    value: Optional[str] = None


class ChoiceDecision(CategoricalDecision):
    """Pick-one decision."""
    type: str = "choice"
    value: Optional[str] = None


class DecideDecision(CategoricalDecision):
    """Auto-detected decision type."""
    type: str = "decide"


class ScoreDecision(_DecisionBase):
    type: str = "score"
    value: Optional[float] = None
    levels: Optional[dict[str, float]] = None


class SetDecision(_DecisionBase):
    type: str = "set"
    value: list[Any] = Field(default_factory=list)
    probabilities: Optional[dict[str, float]] = None

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_null_value(cls, value: object) -> object:
        return [] if value is None else value


class SpanDecision(_DecisionBase):
    type: str = "span"
    value: list[EvidenceSpan] = Field(default_factory=list)

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_null_value(cls, value: object) -> object:
        return [] if value is None else value


class ExtractValue(BaseModel):
    """A single extracted field value."""
    type: str = "extract"
    field: Optional[str] = None
    value: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    confidence: Optional[float] = None
    found: bool = False
    grounded: bool = True
    truncated: Optional[bool] = None
    anchored: Optional[bool] = None
    document: Optional[str] = None


class ExtractDecision(BaseModel):
    """Response for /extract -- exact field values copied from document text."""
    type: str = "extract"
    field: Optional[str] = None
    value: Optional[str] = None
    start: Optional[int] = None
    end: Optional[int] = None
    confidence: Optional[float] = None
    found: Optional[bool] = None
    truncated: Optional[bool] = None
    grounded: bool = True
    anchored: Optional[bool] = None
    document: Optional[str] = None
    values: Optional[dict[str, ExtractValue]] = None
    input_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    document_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None
    document_notes: Optional[list[DocumentNote]] = None


class GroundRegion(BaseModel):
    label: str
    box: list[float]
    score: Optional[float] = None


def _empty_verification() -> Verification:
    """Picture-finding replies omit the decision envelope. Keep the same fields."""
    return Verification(performed=False, result="")


class GroundDecision(BaseModel):
    type: str = "ground"
    value: list[GroundRegion] = Field(default_factory=list)
    count: Optional[int] = None
    found: Optional[bool] = None
    grounded: Optional[bool] = None
    read_as: Optional[dict[str, Any]] = None
    status: str = ""
    abstain_reason: Optional[str] = None
    mode: str = ""
    thought: bool = False
    verification: Verification = Field(default_factory=_empty_verification)
    evidence: Evidence = Field(default_factory=Evidence)
    latency_ms: float = 0
    model: str = ""
    input_tokens: Optional[int] = None
    context_tokens: Optional[int] = None
    processed_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_null_value(cls, value: object) -> object:
        return [] if value is None else value


class VideoGroundHit(BaseModel):
    start: Optional[float] = None
    end: Optional[float] = None
    peak_t: Optional[float] = None
    onset_t: Optional[float] = None
    confidence: float
    boxes: list[GroundRegion] = Field(default_factory=list)

    @field_validator("boxes", mode="before")
    @classmethod
    def empty_boxes(cls, value: object) -> object:
        # The service sends null when a hit has no boxes. Callers still get a list.
        if value is None:
            return []
        return value


class VideoGroundDecision(BaseModel):
    type: str = "video_ground"
    kind: str
    duration_s: float
    scanned: Optional[int] = None
    truncated: Optional[bool] = None
    hits: list[VideoGroundHit] = Field(default_factory=list)
    audio: Optional[dict[str, Any]] = None
    input_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None


class AudioAttributeDecision(BaseModel):
    """Response for POST /audio/attribute."""
    type: str = "attribute"
    attribute: str
    value: Optional[str] = None
    label: Optional[str] = None
    scores: dict[str, float] = Field(default_factory=dict)
    status: str
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None


class InsightItem(BaseModel):
    """A single ranked statistical finding from POST /ds (kind='insights')."""
    category: str
    finding: str
    confidence: float
    evidence: str
    signal: Optional[str] = None


class InsightsDecision(BaseModel):
    """Deterministic ranked findings returned by POST /ds with kind='insights'."""
    type: str = "insights"
    value: list[str] = Field(default_factory=list)
    insights: list[InsightItem] = Field(default_factory=list)
    summary: str
    status: str
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None


class LocalizationPoint(BaseModel):
    """Sample index and optional timestamp in seconds."""
    index: int
    seconds: Optional[float] = None


class LocalizationSpan(BaseModel):
    """Start and end points for a localized event span."""
    start: Optional[LocalizationPoint] = None
    end: Optional[LocalizationPoint] = None


class LocalizationEvent(BaseModel):
    """A single localized event from POST /ds (kind='when')."""
    signal: str
    kind: str
    at: LocalizationPoint
    span: Optional[LocalizationSpan] = None
    detail: str
    confidence: float


class LocalizationDecision(BaseModel):
    """Deterministic temporal localization returned by POST /ds with kind='when'."""
    type: str = "localization"
    value: list[LocalizationEvent] = Field(default_factory=list)
    summary: str
    status: str
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    billable_tokens: Optional[int] = None


class SignalRef(BaseModel):
    """A raw numeric signal reference for POST /ds.

    ``data`` accepts a 1-D list of samples, a 2-D ``[channels][timesteps]`` list,
    a base64-encoded numeric buffer (paired with ``channels`` and ``dtype``),
    or ``None`` when uploaded via multipart ``signal`` part.
    """
    name: str = "signal"
    data: Optional[Union[list[float], list[list[float]], str]] = None
    channels: Optional[int] = None
    fs: Optional[float] = None
    dtype: Optional[str] = None


class BatchChoiceAnswer(BaseModel):
    """A choice answer within a batch response."""
    type: str
    choice: Any = None
    confidence: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    abstained: bool = False


class BatchBooleanAnswer(BaseModel):
    """A boolean answer within a batch response."""
    type: str
    noul: Optional[float] = None
    probability: Optional[float] = None
    confidence: Optional[float] = None
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    abstained: bool = False


class BatchScoreAnswer(BaseModel):
    """A score answer within a batch response (default scale 0..N-1)."""
    type: str
    score: Optional[float] = None
    confidence: Optional[float] = None
    legend: Optional[dict[str, str]] = None
    probabilities: Optional[dict[str, float]] = None
    distribution: Optional[dict[str, float]] = None
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    abstained: bool = False


class BatchSetAnswer(BaseModel):
    """A set (multi-select) answer within a batch response."""
    type: str
    selected: Optional[list[Any]] = None
    probabilities: Optional[dict[str, float]] = None
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    abstained: bool = False


class BatchBoxAnswer(BaseModel):
    """A bounding-box answer within a batch response."""
    type: str
    box: Optional[dict[str, float]] = None
    label: Optional[str] = None
    confidence: Optional[float] = None
    abstain: Optional[bool] = None
    abstain_reason: Optional[str] = None
    abstained: bool = False


class BatchUsage(BaseModel):
    """Token usage for a batch or question-array request."""
    questions: Optional[int] = None
    input_tokens: int = 0
    context_tokens: Optional[int] = None
    processed_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    billable_tokens: int = 0


class BatchResponse(BaseModel):
    """Response for the batch (systemone) endpoint."""
    model: str
    model_version: Optional[str] = None
    answers: dict[str, Any]
    usage: BatchUsage


DecisionResult = Union[
    BooleanDecision,
    ChoiceDecision,
    DecideDecision,
    CategoricalDecision,
    ScoreDecision,
    SetDecision,
    SpanDecision,
    GroundDecision,
]


class QuestionBatchResponse(BaseModel):
    """Response when ``question`` is passed as an array of strings."""
    model: str
    count: int
    results: list[DecisionResult]
    usage: BatchUsage

    @field_validator("results", mode="before")
    @classmethod
    def parse_results(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [parse_decision(item) if isinstance(item, dict) else item for item in value]
        return value


class ModelInfo(BaseModel):
    name: str
    description: Optional[str] = None
    release_date: Optional[str] = None
    version: Optional[str] = None
    aliases: Optional[list[str]] = None


class ModelList(BaseModel):
    models: list[ModelInfo]


class Capabilities(BaseModel):
    model: Optional[str] = None
    decision_types: list[str] = Field(default_factory=list)
    modalities: Optional[dict[str, Any]] = None
    evidence: Optional[dict[str, Any]] = None
    abstention: Optional[bool] = None
    extraction: Optional[dict[str, Any]] = None
    openapi: Optional[str] = None


class Health(BaseModel):
    """Response of GET /health."""
    model_config = ConfigDict(extra="allow")

    status: str
    ready: bool
    model: str
    capabilities: dict[str, Any] = Field(default_factory=dict)


class Readiness(BaseModel):
    """Response of GET /ready."""
    model_config = ConfigDict(extra="allow")

    ready: bool


DataDecisionResult = Union[
    SetDecision,
    ChoiceDecision,
    BooleanDecision,
    InsightsDecision,
    LocalizationDecision,
    CategoricalDecision,
]

_DECISION_TYPE_MAP: dict[str, type[BaseModel]] = {
    "boolean": BooleanDecision,
    "choice": ChoiceDecision,
    "decide": DecideDecision,
    "score": ScoreDecision,
    "set": SetDecision,
    "span": SpanDecision,
    "ground": GroundDecision,
    "video_ground": VideoGroundDecision,
    "insights": InsightsDecision,
    "localization": LocalizationDecision,
    "attribute": AudioAttributeDecision,
}


def parse_decision(data: Any) -> Any:
    """Deserialize a decision response or QuestionBatchResponse based on its shape/type."""
    if not isinstance(data, dict):
        return data
    if "results" in data and "count" in data:
        return QuestionBatchResponse.model_validate(data)
    decision_type = data.get("type")
    model_cls = (
        _DECISION_TYPE_MAP.get(decision_type, CategoricalDecision)
        if isinstance(decision_type, str)
        else CategoricalDecision
    )
    return model_cls.model_validate(data)
