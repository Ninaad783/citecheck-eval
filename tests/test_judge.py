"""Unit tests for pluggable faithfulness judges and mocked GeminiJudge."""

from __future__ import annotations

import builtins
import json
from types import SimpleNamespace
from typing import Any

import pytest

from citecheck_eval.judge import (
    FaithfulnessJudge,
    GeminiJudge,
    build_judge_prompt,
    resolve_judge,
)
from citecheck_eval.models import Citation, JudgeResult, SourceChunk


class _ProtocolJudge:
    def evaluate(
        self,
        claim: str,
        cited_chunks: list[SourceChunk],
        citations: list[Citation] = (),  # type: ignore[assignment]
    ) -> JudgeResult:
        return JudgeResult(
            faithful=bool(cited_chunks),
            score=1.0 if cited_chunks else 0.0,
            rationale="Checked via protocol class.",
            judge_name="protocol_judge",
        )


def test_resolve_judge_protocol_and_callables() -> None:
    chunks = [SourceChunk(chunk_id="c1", text="Acme raised $10M.")]

    proto = _ProtocolJudge()
    assert isinstance(proto, FaithfulnessJudge)
    res_proto = resolve_judge(proto).evaluate("Acme raised $10M.", chunks)
    assert res_proto.faithful is True
    assert res_proto.judge_name == "protocol_judge"

    def two_arg_fn(claim: str, cited_chunks: Any) -> dict[str, Any]:
        return {
            "faithful": "10M" in cited_chunks[0].text,
            "score": 0.9,
            "rationale": f"Checked {claim}",
        }

    res_two = resolve_judge(two_arg_fn).evaluate("Acme raised $10M.", chunks)
    assert res_two.faithful is True
    assert res_two.score == 0.9
    assert res_two.judge_name == "two_arg_fn"

    def three_arg_fn(claim: str, cited_chunks: Any, citations: Any) -> JudgeResult:
        return JudgeResult(
            faithful=len(citations) == 1,
            score=0.85,
            rationale="Checked citations too.",
            judge_name="three_arg_fn",
        )

    res_three = resolve_judge(three_arg_fn).evaluate(
        "Acme raised $10M.",
        chunks,
        [Citation(chunk_id="c1")],
    )
    assert res_three.faithful is True
    assert res_three.judge_name == "three_arg_fn"


def test_resolve_judge_rejects_invalid_types() -> None:
    with pytest.raises(TypeError):
        resolve_judge("not_a_judge")  # type: ignore[arg-type]

    bad_fn = resolve_judge(lambda claim, chunks: "invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must return JudgeResult or dict"):
        bad_fn.evaluate("claim", [])


def test_gemini_judge_with_mock_client_text_and_parsed() -> None:
    chunks = [SourceChunk(chunk_id="c1", text="Acme Corp posted 20% growth in 2024.")]
    citations = [Citation(chunk_id="c1", quote="20% growth in 2024")]

    class FakeModels:
        def __init__(self, response: Any) -> None:
            self._response = response
            self.calls: list[dict[str, Any]] = []

        def generate_content(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return self._response

    json_payload = json.dumps(
        {
            "faithful": True,
            "score": 0.98,
            "rationale": "Supported by chunk c1.",
            "unsupported_claims": [],
            "contradicted_claims": [],
        }
    )
    fake_client_text = SimpleNamespace(
        models=FakeModels(SimpleNamespace(text=f"```json\n{json_payload}\n```", parsed=None))
    )
    judge_text = GeminiJudge(model="gemini-2.5-flash", client=fake_client_text)
    result = judge_text.evaluate("Acme Corp grew 20% in 2024.", chunks, citations)
    assert result.faithful is True
    assert result.score == 0.98
    assert result.judge_name == "gemini:gemini-2.5-flash"
    assert len(fake_client_text.models.calls) == 1

    fake_client_parsed = SimpleNamespace(
        models=FakeModels(
            SimpleNamespace(
                text="",
                parsed={
                    "faithful": False,
                    "score": 0.2,
                    "rationale": "Claim contradicts figure.",
                    "unsupported_claims": [],
                    "contradicted_claims": ["grew 50%"],
                },
            )
        )
    )
    judge_parsed = GeminiJudge(client=fake_client_parsed)
    bad_result = judge_parsed.evaluate("Acme Corp grew 50% in 2024.", chunks)
    assert bad_result.faithful is False
    assert bad_result.contradicted_claims == ["grew 50%"]


def test_gemini_judge_empty_chunks_skips_api_call() -> None:
    called = False

    class NeverCalledClient:
        @property
        def models(self) -> Any:
            nonlocal called
            called = True
            raise AssertionError("API should not be called when cited_chunks is empty")

    judge = GeminiJudge(client=NeverCalledClient())
    result = judge.evaluate("Some claim", [])
    assert result.faithful is False
    assert result.score == 0.0
    assert called is False


def test_gemini_judge_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # Mock `google.genai` import so test does not depend on optional extra installation
    fake_genai_types = SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    fake_genai = SimpleNamespace(Client=lambda api_key: None, types=fake_genai_types)
    fake_google = SimpleNamespace(genai=fake_genai)
    import sys

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_genai_types)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiJudge()


def test_gemini_judge_missing_optional_dependency_raises_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "google" or name.startswith("google.genai"):
            raise ImportError("No module named 'google.genai'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="citecheck-eval\\[gemini\\]"):
        GeminiJudge()


def test_build_judge_prompt_contains_claim_and_chunks() -> None:
    prompt = build_judge_prompt(
        "Acme grew 10%.",
        [SourceChunk(chunk_id="c1", text="Acme grew 10% YoY.", title="Annual Report")],
        [Citation(chunk_id="c1", quote="Acme grew 10%")],
    )
    assert "Acme grew 10%." in prompt
    assert "chunk_id=c1" in prompt
    assert "title=Annual Report" in prompt
