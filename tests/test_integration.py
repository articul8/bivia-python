"""Integration tests against the live Bivia API.

Run with: pytest tests/test_integration.py -v -s
Requires A8_API_KEY in the environment.
"""

import json
import base64
from pathlib import Path

import pytest
from bivia import Bivia

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures"
client = Bivia()

AUTO_POLICY = (
    "COMPREHENSIVE AUTO INSURANCE POLICY\n\n"
    "Section 4 - Deductibles\n"
    "4.1 Collision: The insured shall be responsible for a deductible of $500 per occurrence.\n"
    "4.2 Comprehensive: A deductible of $250 applies to comprehensive claims including weather damage.\n"
    "4.3 Theft: In the event of vehicle theft, a deductible of $1,000 shall apply. If the vehicle "
    "is recovered within 30 days, the deductible is reduced to $500.\n"
    "4.4 Uninsured Motorist: No deductible applies to uninsured motorist claims.\n\n"
    "Section 5 - Coverage Limits\n"
    "5.1 Liability: Up to $100,000 per person, $300,000 per accident.\n"
    "5.2 Medical: Up to $10,000 per person.\n"
)


def _load_b64(filename: str) -> str:
    with open(FIXTURES / filename, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _log(label: str, result):
    """Print the full response for CI artifact capture."""
    try:
        data = result.model_dump(mode="python") if hasattr(result, "model_dump") else vars(result)
    except Exception:
        data = str(result)
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(json.dumps(data, indent=2, default=str))


# ── Boolean ──────────────────────────────────────────────────

def test_boolean_text():
    r = client.decisions.boolean(
        question="Is this urgent?",
        state="Customer threatened to cancel today.",
    )
    _log("boolean (text)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "boolean"


def test_boolean_no_abstain():
    r = client.decisions.boolean(
        question="Is this urgent?",
        state="Maybe.",
        allow_abstain=False,
    )
    _log("boolean (no-abstain)", r)
    assert r.status == "answered"
    assert r.value in ("yes", "no")


def test_boolean_with_document():
    """French PDF: did the incident happen in Lyon? (multipart file upload)"""
    r = client.decisions.boolean(
        question="Le sinistre a-t-il eu lieu à Lyon ?",
        state="Pièce jointe : un dossier de sinistre automobile de 5 pages (PDF). Répondez uniquement d'après le contenu du dossier.",
        documents=[str(FIXTURES / "dossier-sinistre.pdf")],
    )
    _log("boolean (French PDF)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "boolean"


# ── Choice ───────────────────────────────────────────────────

def test_choice_text():
    r = client.decisions.choice(
        question="Which team handles this?",
        choices=["billing", "refunds", "technical"],
        state="I need a copy of my invoice.",
    )
    _log("choice (text)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "choice"


def test_choice_with_image():
    """What type of equipment is in the pump photo? (multipart file upload)"""
    r = client.decisions.choice(
        question="What type of equipment is shown?",
        choices=["pump", "valve", "motor", "compressor"],
        images=[str(FIXTURES / "pump.jpg")],
    )
    _log("choice (pump image)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "choice"


# ── Score ────────────────────────────────────────────────────

def test_score_risk():
    """How risky is this system action?"""
    r = client.decisions.score(
        question="How risky is executing this system action (0-10)?",
        state='System execution request: Run "rm -rf /var/log/*.log" on the primary production cluster to reclaim storage capacity.',
        range=[0, 10],
        buckets=11,
    )
    _log("score (risk)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "score"
    if r.value is not None:
        assert 0 <= r.value <= 10


# ── Set ──────────────────────────────────────────────────────

def test_set_text():
    r = client.decisions.multi_select(
        question="Which actions apply?",
        options=["cancel", "refund", "status"],
        state="Please cancel my plan and refund last month.",
    )
    _log("set (text)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "set"


# ── Span ─────────────────────────────────────────────────────

def test_span_deductible():
    """Find the theft deductible in the auto policy."""
    r = client.decisions.span(
        question="What is the deductible for theft?",
        state=AUTO_POLICY,
    )
    _log("span (theft deductible)", r)
    assert r.status in ("answered", "abstained")
    assert r.type == "span"


# ── Extract ──────────────────────────────────────────────────

def test_extract_single():
    r = client.extract.extract(
        question="termination notice period",
        state="Either party may terminate this agreement with 60 days written notice.",
    )
    _log("extract (single)", r)
    assert r.type == "extract"


def test_extract_many():
    r = client.extract.extract_many(
        fields=["termination notice period", "governing law"],
        state="Either party may terminate this agreement with 60 days written notice.",
    )
    _log("extract (many)", r)
    assert r.type == "extract"
    assert r.values is not None
    assert "termination notice period" in r.values


def test_extract_from_pdf():
    """Extract fields from the French PDF (multipart file upload)."""
    r = client.extract.extract_many(
        fields=["date of incident", "location"],
        documents=[str(FIXTURES / "dossier-sinistre.pdf")],
    )
    _log("extract (PDF fields)", r)
    assert r.type == "extract"
    assert r.values is not None


# ── Decide ───────────────────────────────────────────────────

def test_decide_with_outcomes():
    r = client.decisions.create(
        question="Most likely diagnosis?",
        outcomes=["common cold", "pneumonia", "healthy"],
        state="Patient has fever, cough, and a right lower lobe infiltrate.",
    )
    _log("decide (outcomes)", r)
    assert r.status in ("answered", "abstained")


# ── Ground ───────────────────────────────────────────────────

def test_ground_image():
    """Box the damage on the car photo (multipart file upload)."""
    r = client.grounding.image(
        question="Where is the damage on this car?",
        state="Photo of a white sedan. Box only the damaged area.",
        images=[str(FIXTURES / "car-damage.jpg")],
    )
    _log("ground (car damage)", r)
    assert r.type == "ground"
    assert isinstance(r.value, list)


def test_ground_video():
    """Video: find when the alarm lamp is lit (multipart file upload)."""
    r = client.grounding.video(
        query="the alarm lamp is lit bright red",
        kind="object",
        video=str(FIXTURES / "tank-alarm.mp4"),
    )
    _log("ground (video - tank alarm)", r)
    assert r.type == "video_ground"


def test_ground_image_multipart():
    """Multipart: same grounding test with file path."""
    r = client.grounding.image(
        question="Where is the damage on this car?",
        state="Photo of a white sedan. Box only the damaged area.",
        images=[str(FIXTURES / "car-damage.jpg")],
    )
    _log("ground (multipart file)", r)
    assert r.type == "ground"
    assert isinstance(r.value, list)


# ── Batch ────────────────────────────────────────────────────

def test_batch():
    r = client.batch.create(
        state="I was double-charged and support never replied.",
        questions={
            "urgent": {"type": "boolean", "instructions": "Is this urgent?"},
            "team": {"type": "choice", "instructions": "Which team?", "criteria": ["billing", "technical"]},
        },
    )
    _log("batch", r)
    assert "urgent" in r.answers
    assert "team" in r.answers


# ── Models ───────────────────────────────────────────────────

def test_list_models():
    r = client.models.list()
    _log("models.list", r)
    assert len(r.models) > 0


def test_capabilities():
    r = client.models.capabilities()
    _log("capabilities", r)
    assert r.model is not None
    assert r.decision_types is not None
