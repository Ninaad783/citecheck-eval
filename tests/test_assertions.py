"""Integration and pytest-assertion tests for high-level citation verification."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from citecheck_eval import (
    CheckStatus,
    Citation,
    CitationVerificationError,
    ClaimInput,
    GeminiJudge,
    JudgeResult,
    SourceChunk,
    assert_grounded,
    score_grounding,
    verify_citations,
)


@pytest.fixture()
def sample_chunks() -> list[SourceChunk]:
    return [
        SourceChunk(
            chunk_id="doc1-p1",
            source_id="q4-report.pdf",
            text="Acme Corp reported $12.5 million in revenue on March 15, 2025, up 18% YoY.",
        ),
        SourceChunk(
            chunk_id="doc1-p2",
            source_id="q4-report.pdf",
            text="Enterprise customer retention reached 94% across North America.",
        ),
    ]


def test_verify_citations_passes_for_grounded_single_and_multi_claims(
    sample_chunks: list[SourceChunk],
) -> None:
    report = assert_grounded(
        "Acme Corp earned $12.5M on 2025-03-15, an 18% increase.",
        sample_chunks,
        citations=[Citation(chunk_id="doc1-p1", quote="$12.5 million in revenue")],
    )
    assert report.passed is True
    assert report.grounding_score == 1.0
    assert report.passed_claims == 1

    multi_report = assert_grounded(
        [
            ClaimInput(
                claim="Acme Corp earned $12.5M in March 2025.",
                citations=[Citation(chunk_id="doc1-p1")],
            ),
            ClaimInput(
                claim="Retention reached 94% in North America.",
                citations=[Citation(chunk_id="doc1-p2")],
            ),
        ],
        sample_chunks,
    )
    assert multi_report.passed is True
    assert multi_report.total_claims == 2
    assert multi_report.grounding_score == 1.0


def test_assert_grounded_raises_structured_error_on_hallucinated_citation(
    sample_chunks: list[SourceChunk],
) -> None:
    with pytest.raises(CitationVerificationError) as exc_info:
        assert_grounded(
            "Acme Corp earned $12.5M.",
            sample_chunks,
            citations=["nonexistent-chunk"],
        )

    err = exc_info.value
    assert isinstance(err, AssertionError)
    assert err.report.passed is False
    assert len(err.failed_results) == 1
    assert err.issues[0].code == "MISSING_CHUNK"
    assert "nonexistent-chunk" in str(err)


def test_assert_grounded_catches_numeric_and_quote_mismatches(
    sample_chunks: list[SourceChunk],
) -> None:
    with pytest.raises(CitationVerificationError) as exc_info:
        assert_grounded(
            "Acme Corp earned $99M on March 15, 2025.",
            sample_chunks,
            citations=[Citation(chunk_id="doc1-p1", quote="$99 million in revenue")],
        )

    codes = {issue.code for issue in exc_info.value.issues}
    assert "QUOTE_MISMATCH" in codes
    assert "NUMERIC_MISMATCH" in codes


def test_score_grounding_and_min_score_threshold(
    sample_chunks: list[SourceChunk],
) -> None:
    claims = [
        ClaimInput(
            claim="Retention reached 94% in North America.",
            citations=[Citation(chunk_id="doc1-p2")],
        ),
        ClaimInput(
            claim="Retention reached 50% in North America.",
            citations=[Citation(chunk_id="doc1-p2")],
        ),
    ]
    score = score_grounding(claims, sample_chunks)
    assert 0.5 <= score < 1.0

    # Threshold below score passes; strict default fails
    partial_report = assert_grounded(claims, sample_chunks, min_score=0.5)
    assert partial_report.passed is False
    assert partial_report.passed_claims == 1
    assert partial_report.failed_claims == 1

    with pytest.raises(CitationVerificationError):
        assert_grounded(claims, sample_chunks)


def test_verify_citations_with_custom_and_mocked_gemini_judge(
    sample_chunks: list[SourceChunk],
) -> None:
    def strict_judge(claim: str, cited_chunks: Any) -> JudgeResult:
        return JudgeResult(
            faithful=False,
            score=0.25,
            rationale="Claim overstates causality not present in source.",
            unsupported_claims=["because of new pricing"],
            judge_name="strict_custom",
        )

    with pytest.raises(CitationVerificationError) as exc_info:
        assert_grounded(
            "Retention reached 94% in North America because of new pricing.",
            sample_chunks,
            citations=["doc1-p2"],
            judge=strict_judge,
        )

    err = exc_info.value
    assert err.failed_results[0].status == CheckStatus.FAILED
    assert "strict_custom" in str(err)
    assert "because of new pricing" in str(err)

    payload = json.dumps(
        {
            "faithful": True,
            "score": 0.96,
            "rationale": "All figures match doc1-p2.",
            "unsupported_claims": [],
            "contradicted_claims": [],
        }
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text=payload, parsed=None)
        )
    )
    gemini_judge = GeminiJudge(client=fake_client)
    report = verify_citations(
        "Retention reached 94% in North America.",
        sample_chunks,
        citations=["doc1-p2"],
        judge=gemini_judge,
    )
    assert report.passed is True
    assert report.grounding_score == pytest.approx(0.98)
    assert report.results[0].judge_result is not None
    assert report.results[0].judge_result.judge_name == "gemini:gemini-2.5-flash"


def test_verify_citations_input_validation(sample_chunks: list[SourceChunk]) -> None:
    with pytest.raises(ValueError, match="At least one claim"):
        verify_citations([], sample_chunks)

    with pytest.raises(ValueError, match="min_judge_score"):
        verify_citations("Retention reached 94%.", sample_chunks, min_judge_score=1.5)

    with pytest.raises(ValueError, match="Do not pass the `citations`"):
        verify_citations(
            ClaimInput(claim="Retention reached 94%."),
            sample_chunks,
            citations=["doc1-p2"],
        )
