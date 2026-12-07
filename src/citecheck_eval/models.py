"""Pydantic v2 data models for citecheck-eval."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class CheckStatus(str, Enum):
    """Outcome status for a claim verification check."""

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    SKIPPED = "skipped"


class SourceChunk(BaseModel):
    """A retrieved source passage against which LLM claims and citations are verified."""

    chunk_id: str = Field(..., min_length=1, description="Unique identifier of the source chunk.")
    text: str = Field(..., description="Raw text content of the source chunk.")
    source_id: str | None = Field(
        default=None,
        description="Optional parent document identifier, URL, or file path.",
    )
    title: str | None = Field(
        default=None,
        description="Optional human-readable title of the source document.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional arbitrary metadata attached to this chunk.",
    )

    @field_validator("chunk_id")
    @classmethod
    def _validate_chunk_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("chunk_id must not be empty or whitespace.")
        return stripped


class Citation(BaseModel):
    """A citation pointing to a source chunk, optionally with a quote or character span."""

    chunk_id: str = Field(..., min_length=1, description="Identifier of the cited SourceChunk.")
    quote: str | None = Field(
        default=None,
        description="Optional quoted excerpt expected to appear in the cited chunk.",
    )
    start_char: int | None = Field(
        default=None,
        ge=0,
        description="Optional 0-based inclusive start character offset in the chunk text.",
    )
    end_char: int | None = Field(
        default=None,
        ge=0,
        description="Optional 0-based exclusive end character offset in the chunk text.",
    )
    claim_text: str | None = Field(
        default=None,
        description="Optional sub-claim text associated with this citation.",
    )

    @field_validator("chunk_id")
    @classmethod
    def _validate_chunk_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("chunk_id must not be empty or whitespace.")
        return stripped

    @model_validator(mode="after")
    def _validate_span_bounds(self) -> Citation:
        has_start = self.start_char is not None
        has_end = self.end_char is not None
        if has_start != has_end:
            raise ValueError(
                "start_char and end_char must either both be provided or both be None."
            )
        if (
            self.start_char is not None
            and self.end_char is not None
            and self.end_char <= self.start_char
        ):
            raise ValueError(
                f"end_char ({self.end_char}) must be strictly greater than "
                f"start_char ({self.start_char})."
            )
        return self


class DeterministicIssue(BaseModel):
    """Structured finding emitted by a deterministic verification check."""

    code: str = Field(..., description="Machine-readable issue code (e.g., MISSING_CHUNK).")
    message: str = Field(..., description="Human-readable explanation of the issue.")
    severity: Literal["error", "warning"] = Field(
        default="error",
        description="Severity level of the finding.",
    )
    chunk_id: str | None = Field(
        default=None,
        description="Chunk ID associated with this issue, if applicable.",
    )
    expected: str | None = Field(
        default=None,
        description="Expected value or evidence from the source chunks, if applicable.",
    )
    observed: str | None = Field(
        default=None,
        description="Observed value found in the claim or citation, if applicable.",
    )


class JudgeResult(BaseModel):
    """Output returned by a faithfulness judge (custom callable or LLM-as-a-judge)."""

    faithful: bool = Field(..., description="Whether the claim is faithful to the cited chunks.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized faithfulness score in [0.0, 1.0].",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation justifying the faithfulness verdict.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Statements in the claim not supported by the cited chunks.",
    )
    contradicted_claims: list[str] = Field(
        default_factory=list,
        description="Statements in the claim directly contradicted by the cited chunks.",
    )
    judge_name: str = Field(
        default="custom",
        description="Identifier of the judge that produced this result.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional extra metadata from the judge.",
    )


class ClaimInput(BaseModel):
    """Structured input pairing a claim string with its supporting citations."""

    claim: str = Field(..., min_length=1, description="The generated claim text to verify.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Citations attached to this claim.",
    )

    @field_validator("claim")
    @classmethod
    def _validate_claim(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("claim must not be empty or whitespace.")
        return value


class ClaimCheckResult(BaseModel):
    """Verification result for a single claim and its citations."""

    claim: str = Field(..., description="The evaluated claim text.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Citations evaluated for this claim.",
    )
    status: CheckStatus = Field(..., description="Overall status for this claim check.")
    grounding_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Combined grounding score in [0.0, 1.0].",
    )
    deterministic_passed: bool = Field(
        ...,
        description="True when no error-severity deterministic issues were detected.",
    )
    issues: list[DeterministicIssue] = Field(
        default_factory=list,
        description="Deterministic issues detected for this claim.",
    )
    matched_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Unique cited chunk IDs that resolved to provided SourceChunks.",
    )
    missing_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Unique cited chunk IDs not found in the provided SourceChunks.",
    )
    judge_result: JudgeResult | None = Field(
        default=None,
        description="Optional faithfulness judge evaluation result.",
    )


class EvalReport(BaseModel):
    """Aggregated evaluation report across one or more verified claims."""

    passed: bool = Field(..., description="True when all evaluated claims passed.")
    grounding_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Mean grounding score across all evaluated claims.",
    )
    total_claims: int = Field(..., ge=0, description="Total number of evaluated claims.")
    passed_claims: int = Field(..., ge=0, description="Number of claims that passed.")
    failed_claims: int = Field(..., ge=0, description="Number of claims that failed.")
    results: list[ClaimCheckResult] = Field(
        default_factory=list,
        description="Per-claim verification results.",
    )
    issues: list[DeterministicIssue] = Field(
        default_factory=list,
        description="Flattened list of all deterministic issues across claims.",
    )
    summary: str = Field(
        default="",
        description="Concise human-readable summary of the evaluation report.",
    )
