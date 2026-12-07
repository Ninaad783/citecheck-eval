"""Pluggable faithfulness judge protocol and optional Gemini LLM-as-a-judge evaluator."""

from __future__ import annotations

import importlib
import inspect
import json
import os
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from citecheck_eval.models import Citation, JudgeResult, SourceChunk


@runtime_checkable
class FaithfulnessJudge(Protocol):
    """Protocol for pluggable faithfulness evaluators."""

    def evaluate(
        self,
        claim: str,
        cited_chunks: Sequence[SourceChunk],
        citations: Sequence[Citation] = (),
    ) -> JudgeResult:
        """Evaluate whether `claim` is faithfully grounded in `cited_chunks`."""
        ...


JudgeCallable2 = Callable[[str, Sequence[SourceChunk]], JudgeResult | dict[str, Any]]
JudgeCallable3 = Callable[
    [str, Sequence[SourceChunk], Sequence[Citation]],
    JudgeResult | dict[str, Any],
]
JudgeCallable = JudgeCallable2 | JudgeCallable3
JudgeLike = FaithfulnessJudge | JudgeCallable


class CallableJudge:
    """Adapter wrapping a plain Python function as a `FaithfulnessJudge`."""

    def __init__(self, fn: JudgeCallable, *, name: str | None = None) -> None:
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "custom_callable")
        self._accepts_citations = self._detect_accepts_citations(fn)

    @staticmethod
    def _detect_accepts_citations(fn: JudgeCallable) -> bool:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return True
        positional = [
            p
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        return len(positional) >= 3

    def evaluate(
        self,
        claim: str,
        cited_chunks: Sequence[SourceChunk],
        citations: Sequence[Citation] = (),
    ) -> JudgeResult:
        """Invoke the wrapped callable and normalize its return value into `JudgeResult`."""
        if self._accepts_citations:
            raw = self._fn(claim, cited_chunks, citations)  # type: ignore[call-arg]
        else:
            raw = self._fn(claim, cited_chunks)  # type: ignore[call-arg]

        if isinstance(raw, JudgeResult):
            return raw
        if isinstance(raw, dict):
            data = dict(raw)
            data.setdefault("judge_name", self._name)
            return JudgeResult.model_validate(data)
        raise TypeError(
            f"Custom judge '{self._name}' must return JudgeResult or dict, "
            f"got {type(raw).__name__}."
        )


def resolve_judge(judge: JudgeLike) -> FaithfulnessJudge:
    """Convert a `FaithfulnessJudge` instance or callable into a `FaithfulnessJudge`."""
    if isinstance(judge, FaithfulnessJudge):
        return judge
    if callable(judge):
        return CallableJudge(judge)
    raise TypeError(
        "judge must implement FaithfulnessJudge.evaluate(...) or be a callable "
        "(claim, cited_chunks[, citations]) -> JudgeResult | dict."
    )


class _GeminiJudgePayload(BaseModel):
    """Structured JSON schema requested from Gemini."""

    faithful: bool = Field(
        ...,
        description="True only if every factual assertion is supported by the sources.",
    )
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Faithfulness score from 0.0 (completely unfaithful) to 1.0 (fully grounded).",
    )
    rationale: str = Field(..., description="Concise explanation referencing the source chunks.")
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Sub-claims in the output that lack support in the cited chunks.",
    )
    contradicted_claims: list[str] = Field(
        default_factory=list,
        description="Sub-claims in the output that directly contradict the cited chunks.",
    )


def build_judge_prompt(
    claim: str,
    cited_chunks: Sequence[SourceChunk],
    citations: Sequence[Citation] = (),
) -> str:
    """Build a deterministic, structured prompt for LLM faithfulness evaluation."""
    chunk_blocks: list[str] = []
    for chunk in cited_chunks:
        header_parts = [f"chunk_id={chunk.chunk_id}"]
        if chunk.title:
            header_parts.append(f"title={chunk.title}")
        if chunk.source_id:
            header_parts.append(f"source_id={chunk.source_id}")
        header = " | ".join(header_parts)
        chunk_blocks.append(f"[{header}]\n{chunk.text}")

    citation_lines: list[str] = []
    for cit in citations:
        if cit.quote:
            citation_lines.append(f"- chunk_id={cit.chunk_id}, quote={cit.quote!r}")
        else:
            citation_lines.append(f"- chunk_id={cit.chunk_id}")

    sources_section = "\n\n".join(chunk_blocks) if chunk_blocks else "(no source chunks provided)"
    citations_section = "\n".join(citation_lines) if citation_lines else "(none)"

    return (
        "You are a strict RAG citation and faithfulness evaluator.\n"
        "Determine whether the CLAIM below is completely faithful to and supported by the "
        "PROVIDED SOURCE CHUNKS.\n"
        "Do not use external knowledge. Any fact, number, date, entity, or causal link not "
        "supported by the provided chunks must be flagged.\n\n"
        f"CLAIM:\n{claim}\n\n"
        f"ATTACHED CITATIONS:\n{citations_section}\n\n"
        f"PROVIDED SOURCE CHUNKS:\n{sources_section}\n\n"
        "Return a JSON object with keys: faithful (bool), score (float 0..1), rationale (str), "
        "unsupported_claims (list[str]), contradicted_claims (list[str])."
    )


def _resolve_gemini_api_key(explicit_key: str | None) -> str:
    api_key = explicit_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key not found. Pass api_key=... to GeminiJudge or set "
            "GEMINI_API_KEY / GOOGLE_API_KEY in your environment."
        )
    return api_key


class GeminiJudge:
    """Optional Gemini LLM-as-a-judge faithfulness evaluator using `google-genai`."""

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature

        if client is not None:
            self._client = client
            self._types: Any | None = None
            try:
                self._types = importlib.import_module("google.genai.types")
            except ImportError:
                self._types = None
            return

        try:
            genai = importlib.import_module("google.genai")
            genai_types = importlib.import_module("google.genai.types")
        except ImportError as exc:
            raise ImportError(
                "GeminiJudge requires the optional 'gemini' extra. "
                "Install it with: pip install 'citecheck-eval[gemini]'"
            ) from exc

        resolved_key = _resolve_gemini_api_key(api_key)
        self._client = genai.Client(api_key=resolved_key)
        self._types = genai_types

    def evaluate(
        self,
        claim: str,
        cited_chunks: Sequence[SourceChunk],
        citations: Sequence[Citation] = (),
    ) -> JudgeResult:
        """Evaluate claim faithfulness against `cited_chunks` using Gemini."""
        if not cited_chunks:
            return JudgeResult(
                faithful=False,
                score=0.0,
                rationale="No valid cited source chunks were available for judge evaluation.",
                unsupported_claims=[claim],
                contradicted_claims=[],
                judge_name=f"gemini:{self.model}",
                metadata={"model": self.model},
            )

        prompt = build_judge_prompt(claim, cited_chunks, citations)
        config: Any
        if self._types is not None:
            config = self._types.GenerateContentConfig(
                temperature=self.temperature,
                response_mime_type="application/json",
                response_schema=_GeminiJudgePayload,
            )
        else:
            config = {
                "temperature": self.temperature,
                "response_mime_type": "application/json",
                "response_schema": _GeminiJudgePayload,
            }

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        payload = self._parse_response(response)
        return JudgeResult(
            faithful=payload.faithful,
            score=payload.score,
            rationale=payload.rationale,
            unsupported_claims=payload.unsupported_claims,
            contradicted_claims=payload.contradicted_claims,
            judge_name=f"gemini:{self.model}",
            metadata={"model": self.model},
        )

    @staticmethod
    def _parse_response(response: Any) -> _GeminiJudgePayload:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, _GeminiJudgePayload):
            return parsed
        if isinstance(parsed, dict):
            return _GeminiJudgePayload.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Gemini judge returned an empty response.")

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse Gemini judge JSON response: {raw_text!r}") from exc

        return _GeminiJudgePayload.model_validate(data)
