"""Pytest-friendly assertion helpers and high-level citation verification functions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from citecheck_eval.deterministic import (
    DeterministicCheckConfig,
    build_chunk_index,
    run_deterministic_checks,
)
from citecheck_eval.judge import FaithfulnessJudge, JudgeLike, resolve_judge
from citecheck_eval.models import (
    CheckStatus,
    Citation,
    ClaimCheckResult,
    ClaimInput,
    DeterministicIssue,
    EvalReport,
    JudgeResult,
    SourceChunk,
)


class CitationVerificationError(AssertionError):
    """Structured assertion error raised when citation or grounding checks fail."""

    def __init__(self, report: EvalReport, message: str | None = None) -> None:
        self.report = report
        self.issues: list[DeterministicIssue] = list(report.issues)
        self.failed_results: list[ClaimCheckResult] = [
            result for result in report.results if result.status != CheckStatus.PASSED
        ]
        super().__init__(message or self._format_message(report, self.failed_results))

    @staticmethod
    def _format_message(
        report: EvalReport,
        failed_results: Sequence[ClaimCheckResult],
    ) -> str:
        lines: list[str] = [
            (
                f"Citation verification failed: grounding_score={report.grounding_score:.2f}, "
                f"passed={report.passed_claims}/{report.total_claims} claims."
            )
        ]
        for idx, result in enumerate(failed_results, start=1):
            claim_preview = (
                result.claim if len(result.claim) <= 140 else f"{result.claim[:137]}..."
            )
            lines.append(
                f"  [{idx}] Claim ({result.status.value}, score={result.grounding_score:.2f}): "
                f"{claim_preview!r}"
            )
            for issue in result.issues:
                details: list[str] = []
                if issue.chunk_id:
                    details.append(f"chunk={issue.chunk_id}")
                if issue.observed is not None:
                    details.append(f"observed={issue.observed!r}")
                if issue.expected is not None:
                    expected_preview = (
                        issue.expected
                        if len(issue.expected) <= 80
                        else f"{issue.expected[:77]}..."
                    )
                    details.append(f"expected={expected_preview!r}")
                suffix = f" ({', '.join(details)})" if details else ""
                lines.append(f"      - [{issue.code}] {issue.message}{suffix}")
            if result.judge_result is not None and not result.judge_result.faithful:
                jr = result.judge_result
                lines.append(
                    f"      - [JUDGE:{jr.judge_name}] faithful={jr.faithful}, "
                    f"score={jr.score:.2f}, rationale={jr.rationale!r}"
                )
                if jr.unsupported_claims:
                    lines.append(f"        unsupported={jr.unsupported_claims!r}")
                if jr.contradicted_claims:
                    lines.append(f"        contradicted={jr.contradicted_claims!r}")
        return "\n".join(lines)


def _normalize_citations(citations: Sequence[Citation | str] | None) -> list[Citation]:
    if citations is None:
        return []
    normalized: list[Citation] = []
    for item in citations:
        if isinstance(item, Citation):
            normalized.append(item)
        elif isinstance(item, str):
            normalized.append(Citation(chunk_id=item))
        else:
            raise TypeError(f"Expected Citation or str, got {type(item).__name__}.")
    return normalized


def _normalize_claims(
    claims: str | ClaimInput | Sequence[ClaimInput | Mapping[str, Any]],
    citations: Sequence[Citation | str] | None,
) -> list[ClaimInput]:
    if isinstance(claims, str):
        return [ClaimInput(claim=claims, citations=_normalize_citations(citations))]

    if citations is not None:
        raise ValueError(
            "Do not pass the `citations` keyword argument when `claims` is a ClaimInput "
            "or sequence of ClaimInput items; attach citations directly to each ClaimInput."
        )

    if isinstance(claims, ClaimInput):
        return [claims]

    items: list[ClaimInput] = []
    for item in claims:
        if isinstance(item, ClaimInput):
            items.append(item)
        elif isinstance(item, Mapping):
            items.append(ClaimInput.model_validate(item))
        else:
            raise TypeError(
                f"Expected ClaimInput or mapping, got {type(item).__name__}."
            )

    if not items:
        raise ValueError("At least one claim must be provided for verification.")
    return items


def _evaluate_single_claim(
    claim_input: ClaimInput,
    chunks: Sequence[SourceChunk],
    chunk_map: Mapping[str, SourceChunk],
    *,
    config: DeterministicCheckConfig,
    resolved_judge: FaithfulnessJudge | None,
    min_judge_score: float,
) -> ClaimCheckResult:
    outcome = run_deterministic_checks(
        claim_input.claim,
        claim_input.citations,
        chunks,
        config=config,
    )

    judge_result: JudgeResult | None = None
    if resolved_judge is not None:
        if outcome.matched_chunk_ids:
            judge_chunks = [chunk_map[cid] for cid in outcome.matched_chunk_ids]
            judge_result = resolved_judge.evaluate(
                claim_input.claim,
                judge_chunks,
                claim_input.citations,
            )
        elif not claim_input.citations and not config.require_citations:
            judge_result = resolved_judge.evaluate(
                claim_input.claim,
                chunks,
                claim_input.citations,
            )

    if judge_result is not None:
        combined = round(0.5 * outcome.score + 0.5 * judge_result.score, 4)
        grounding_score = combined if outcome.passed else min(outcome.score, combined)
        judge_passed = judge_result.faithful and judge_result.score >= min_judge_score
        claim_passed = outcome.passed and judge_passed
    else:
        grounding_score = outcome.score
        claim_passed = outcome.passed

    status = CheckStatus.PASSED if claim_passed else CheckStatus.FAILED

    return ClaimCheckResult(
        claim=claim_input.claim,
        citations=list(claim_input.citations),
        status=status,
        grounding_score=grounding_score,
        deterministic_passed=outcome.passed,
        issues=outcome.issues,
        matched_chunk_ids=outcome.matched_chunk_ids,
        missing_chunk_ids=outcome.missing_chunk_ids,
        judge_result=judge_result,
    )


def verify_citations(
    claims: str | ClaimInput | Sequence[ClaimInput | Mapping[str, Any]],
    chunks: Sequence[SourceChunk],
    *,
    citations: Sequence[Citation | str] | None = None,
    judge: JudgeLike | None = None,
    config: DeterministicCheckConfig | None = None,
    min_judge_score: float = 0.7,
) -> EvalReport:
    """Verify citation accuracy, deterministic consistency, and optional judge faithfulness.

    Args:
        claims: A single claim string (paired with `citations`), a `ClaimInput`, or a sequence
            of `ClaimInput` / mapping items.
        chunks: Candidate `SourceChunk` passages retrieved for the RAG/LLM response.
        citations: Citations for a single string `claims` input (accepts `Citation` or chunk IDs).
        judge: Optional `FaithfulnessJudge` instance (e.g., `GeminiJudge`) or custom callable.
        config: Optional `DeterministicCheckConfig` controlling enabled deterministic checks.
        min_judge_score: Minimum score in `[0.0, 1.0]` required from the judge to pass.

    Returns:
        An `EvalReport` summarizing per-claim and overall grounding results.
    """
    if not (0.0 <= min_judge_score <= 1.0):
        raise ValueError(f"min_judge_score must be in [0.0, 1.0], got {min_judge_score}.")

    claim_inputs = _normalize_claims(claims, citations)
    chunk_map = build_chunk_index(chunks)
    cfg = config or DeterministicCheckConfig()
    resolved_judge = resolve_judge(judge) if judge is not None else None

    results: list[ClaimCheckResult] = []
    all_issues: list[DeterministicIssue] = []

    for claim_input in claim_inputs:
        result = _evaluate_single_claim(
            claim_input,
            chunks,
            chunk_map,
            config=cfg,
            resolved_judge=resolved_judge,
            min_judge_score=min_judge_score,
        )
        results.append(result)
        all_issues.extend(result.issues)

    total_claims = len(results)
    passed_claims = sum(1 for r in results if r.status == CheckStatus.PASSED)
    failed_claims = total_claims - passed_claims
    mean_score = round(sum(r.grounding_score for r in results) / total_claims, 4)
    passed = failed_claims == 0

    summary = (
        f"Verified {total_claims} claim(s): {passed_claims} passed, {failed_claims} failed "
        f"(grounding_score={mean_score:.2f})."
    )

    return EvalReport(
        passed=passed,
        grounding_score=mean_score,
        total_claims=total_claims,
        passed_claims=passed_claims,
        failed_claims=failed_claims,
        results=results,
        issues=all_issues,
        summary=summary,
    )


def score_grounding(
    claims: str | ClaimInput | Sequence[ClaimInput | Mapping[str, Any]],
    chunks: Sequence[SourceChunk],
    *,
    citations: Sequence[Citation | str] | None = None,
    judge: JudgeLike | None = None,
    config: DeterministicCheckConfig | None = None,
    min_judge_score: float = 0.7,
) -> float:
    """Compute and return the overall grounding score in `[0.0, 1.0]` for the given claims."""
    report = verify_citations(
        claims,
        chunks,
        citations=citations,
        judge=judge,
        config=config,
        min_judge_score=min_judge_score,
    )
    return report.grounding_score


def assert_grounded(
    claims: str | ClaimInput | Sequence[ClaimInput | Mapping[str, Any]],
    chunks: Sequence[SourceChunk],
    *,
    citations: Sequence[Citation | str] | None = None,
    judge: JudgeLike | None = None,
    config: DeterministicCheckConfig | None = None,
    min_score: float = 1.0,
    min_judge_score: float = 0.7,
) -> EvalReport:
    """Assert that claims are grounded, raising `CitationVerificationError` on failure."""
    if not (0.0 <= min_score <= 1.0):
        raise ValueError(f"min_score must be in [0.0, 1.0], got {min_score}.")

    report = verify_citations(
        claims,
        chunks,
        citations=citations,
        judge=judge,
        config=config,
        min_judge_score=min_judge_score,
    )

    if report.grounding_score < min_score or (min_score == 1.0 and not report.passed):
        raise CitationVerificationError(report)

    return report
