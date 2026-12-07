"""citecheck-eval: Verify citation accuracy, source grounding, and claim faithfulness."""

from __future__ import annotations

from citecheck_eval.assertions import (
    CitationVerificationError,
    assert_grounded,
    score_grounding,
    verify_citations,
)
from citecheck_eval.deterministic import (
    DeterministicCheckConfig,
    DeterministicCheckOutcome,
    build_chunk_index,
    check_date_consistency,
    check_entity_consistency,
    check_numeric_consistency,
    extract_entities,
    normalize_text,
    run_deterministic_checks,
    verify_citation_target,
    verify_quote,
)
from citecheck_eval.judge import (
    CallableJudge,
    FaithfulnessJudge,
    GeminiJudge,
    JudgeCallable,
    JudgeLike,
    build_judge_prompt,
    resolve_judge,
)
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

__version__ = "0.1.0"

__all__ = [
    "CallableJudge",
    "CheckStatus",
    "Citation",
    "CitationVerificationError",
    "ClaimCheckResult",
    "ClaimInput",
    "DeterministicCheckConfig",
    "DeterministicCheckOutcome",
    "DeterministicIssue",
    "EvalReport",
    "FaithfulnessJudge",
    "GeminiJudge",
    "JudgeCallable",
    "JudgeLike",
    "JudgeResult",
    "SourceChunk",
    "__version__",
    "assert_grounded",
    "build_chunk_index",
    "build_judge_prompt",
    "check_date_consistency",
    "check_entity_consistency",
    "check_numeric_consistency",
    "extract_entities",
    "normalize_text",
    "resolve_judge",
    "run_deterministic_checks",
    "score_grounding",
    "verify_citation_target",
    "verify_citations",
    "verify_quote",
]
