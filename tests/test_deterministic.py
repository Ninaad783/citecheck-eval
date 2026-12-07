"""Unit tests for deterministic citation and consistency checks."""

from __future__ import annotations

import pytest

from citecheck_eval.deterministic import (
    DeterministicCheckConfig,
    build_chunk_index,
    check_date_consistency,
    check_entity_consistency,
    check_numeric_consistency,
    normalize_text,
    run_deterministic_checks,
    verify_citation_target,
    verify_quote,
)
from citecheck_eval.models import Citation, SourceChunk


def test_normalize_text_handles_unicode_quotes_and_whitespace() -> None:
    raw = "  \u201cAcme\u2019s\u201d   revenue\u2014grew\u00a0by 25%.\n"
    assert normalize_text(raw) == '"acme\'s" revenue-grew by 25%.'


def test_build_chunk_index_rejects_duplicate_ids() -> None:
    chunks = [
        SourceChunk(chunk_id="c1", text="First"),
        SourceChunk(chunk_id="c1", text="Second"),
    ]
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        build_chunk_index(chunks)


def test_verify_quote_exact_and_normalized() -> None:
    chunk = SourceChunk(
        chunk_id="c1",
        text="In Q1 2025, “Acme Corp” reported $4.2 million in recurring revenue.",
    )
    assert verify_quote("“Acme Corp” reported $4.2 million", chunk) is None
    assert verify_quote('"acme corp"   reported $4.2 million', chunk) is None


def test_verify_quote_mismatch_and_fuzzy_threshold() -> None:
    chunk = SourceChunk(chunk_id="c1", text="Revenue reached $4.2 million in 2025.")
    issue = verify_quote("Revenue reached $9.9 million in 2025.", chunk)
    assert issue is not None
    assert issue.code == "QUOTE_MISMATCH"

    empty_issue = verify_quote("   ", chunk)
    assert empty_issue is not None
    assert empty_issue.code == "EMPTY_QUOTE"

    minor_typo = verify_quote("Revenue reached $4.2 milion in 2025.", chunk, min_similarity=0.9)
    assert minor_typo is None


def test_missing_chunk_and_span_checks() -> None:
    chunk = SourceChunk(chunk_id="c1", text="Acme Corp achieved 99.9% uptime.")
    chunk_map = build_chunk_index([chunk])

    missing_issues = verify_citation_target(Citation(chunk_id="hallucinated"), chunk_map)
    assert len(missing_issues) == 1
    assert missing_issues[0].code == "MISSING_CHUNK"

    oob_issues = verify_citation_target(
        Citation(chunk_id="c1", start_char=0, end_char=999),
        chunk_map,
    )
    assert len(oob_issues) == 1
    assert oob_issues[0].code == "INVALID_SPAN"

    span_quote_issues = verify_citation_target(
        Citation(chunk_id="c1", start_char=0, end_char=9, quote="Beta Corp"),
        chunk_map,
    )
    assert len(span_quote_issues) == 1
    assert span_quote_issues[0].code == "SPAN_QUOTE_MISMATCH"

    valid_issues = verify_citation_target(
        Citation(chunk_id="c1", start_char=0, end_char=9, quote="Acme Corp"),
        chunk_map,
    )
    assert valid_issues == []


def test_numeric_consistency_supports_scales_and_flags_mismatches() -> None:
    chunks = [
        SourceChunk(
            chunk_id="c1",
            text="Acme Corp generated $1,500,000 in ARR with a 25% gross margin.",
        )
    ]
    assert (
        check_numeric_consistency(
            "Acme Corp reached $1.5M ARR and 25 percent margin.",
            chunks,
        )
        == []
    )

    issues = check_numeric_consistency("Acme Corp reached $2.5M ARR and 40% margin.", chunks)
    assert len(issues) == 2
    assert all(issue.code == "NUMERIC_MISMATCH" for issue in issues)


def test_numeric_consistency_ignores_citation_markers() -> None:
    chunks = [SourceChunk(chunk_id="c1", text="Latency averaged 12 ms.")]
    assert check_numeric_consistency("Latency averaged 12 ms [1].", chunks) == []


def test_date_consistency_cross_format_and_mismatch() -> None:
    chunks = [SourceChunk(chunk_id="c1", text="The policy took effect on 2024-03-15 in Q1 2024.")]
    assert check_date_consistency("The policy started on March 15, 2024.", chunks) == []
    assert check_date_consistency("The policy started in March 2024.", chunks) == []
    assert check_date_consistency("The policy started in 2024.", chunks) == []

    mismatch = check_date_consistency("The policy started on March 16, 2024.", chunks)
    assert len(mismatch) == 1
    assert mismatch[0].code == "DATE_MISMATCH"


def test_entity_consistency_detects_hallucinated_entities_and_allows_stopwords() -> None:
    chunks = [
        SourceChunk(
            chunk_id="c1",
            text="OpenAI released GPT-4 under SOC2 compliance in the United States.",
        )
    ]
    assert (
        check_entity_consistency(
            "According to the report, OpenAI released GPT-4 under SOC2 in the United States.",
            chunks,
        )
        == []
    )

    issues = check_entity_consistency(
        "Anthropic released Claude-3 under GDPR in the European Union.",
        chunks,
    )
    observed = {issue.observed for issue in issues}
    assert "GDPR" in observed
    assert "European Union" in observed
    assert all(issue.code == "ENTITY_MISMATCH" for issue in issues)


def test_run_deterministic_checks_missing_citations_and_config() -> None:
    chunks = [SourceChunk(chunk_id="c1", text="Revenue grew 15% in 2024.")]

    no_cit = run_deterministic_checks("Revenue grew 15% in 2024.", [], chunks)
    assert not no_cit.passed
    assert no_cit.score == 0.0
    assert no_cit.issues[0].code == "NO_CITATIONS"

    relaxed = run_deterministic_checks(
        "Revenue grew 15% in 2024.",
        [],
        chunks,
        config=DeterministicCheckConfig(require_citations=False),
    )
    assert relaxed.passed
    assert relaxed.score == 1.0
