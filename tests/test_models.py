"""Tests for Pydantic v2 data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from citecheck_eval.models import (
    CheckStatus,
    Citation,
    ClaimInput,
    JudgeResult,
    SourceChunk,
)


def test_source_chunk_rejects_blank_id() -> None:
    with pytest.raises(ValidationError):
        SourceChunk(chunk_id="   ", text="hello")


def test_source_chunk_strips_chunk_id() -> None:
    chunk = SourceChunk(chunk_id="  c1  ", text="Sample text")
    assert chunk.chunk_id == "c1"


def test_citation_span_requires_both_bounds() -> None:
    with pytest.raises(ValidationError):
        Citation(chunk_id="c1", start_char=0)
    with pytest.raises(ValidationError):
        Citation(chunk_id="c1", end_char=10)


def test_citation_span_requires_end_greater_than_start() -> None:
    with pytest.raises(ValidationError):
        Citation(chunk_id="c1", start_char=10, end_char=10)
    with pytest.raises(ValidationError):
        Citation(chunk_id="c1", start_char=12, end_char=5)


def test_citation_valid_span() -> None:
    cit = Citation(chunk_id="c1", quote="hello", start_char=0, end_char=5)
    assert cit.start_char == 0
    assert cit.end_char == 5


def test_claim_input_rejects_blank_claim() -> None:
    with pytest.raises(ValidationError):
        ClaimInput(claim="   ")


def test_judge_result_score_bounds() -> None:
    jr = JudgeResult(faithful=True, score=0.95, rationale="Supported")
    assert jr.score == 0.95
    assert CheckStatus.PASSED.value == "passed"

    with pytest.raises(ValidationError):
        JudgeResult(faithful=False, score=1.2)
    with pytest.raises(ValidationError):
        JudgeResult(faithful=False, score=-0.1)
