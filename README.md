# citecheck-eval

[![CI](https://github.com/Ninaad783/citecheck-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninaad783/citecheck-eval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`citecheck-eval` is a lightweight, production-ready Python library for verifying **citation accuracy**, **source grounding**, and **claim faithfulness** in RAG pipelines and LLM outputs.

It combines fast, zero-API-cost deterministic checks with a pluggable faithfulness judge interface (including optional Gemini LLM-as-a-judge support) and pytest-friendly assertions.

## Features

- **Zero-cost deterministic checks**:
  - **Chunk-ID & span verification**: Detects hallucinated chunk IDs, out-of-bounds character spans, and span-to-quote mismatches.
  - **Exact & normalized quote verification**: Resilient to Unicode curly quotes, dashes, and whitespace differences, with optional fuzzy similarity thresholds.
  - **Numeric, date, and entity consistency**: Flags altered metrics (`$1.5M` vs `$2.5M`, `25%` vs `40%`), mismatched dates across formats (`March 15, 2025` vs `2025-03-15`), and ungrounded proper nouns, acronyms, or identifiers.
- **Pluggable faithfulness judge**:
  - Pass any Python function or class implementing `FaithfulnessJudge`.
  - Optionally enable `GeminiJudge` (`google-genai`) via `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
- **Pytest-native assertions**:
  - `verify_citations()`, `score_grounding()`, and `assert_grounded()` raise a structured `CitationVerificationError` with actionable failure details.
- **Minimal core dependencies**: Only `pydantic>=2.6` in the core install.

## Installation

```bash
pip install citecheck-eval
```

With optional Gemini LLM-as-a-judge support:

```bash
pip install "citecheck-eval[gemini]"
```

For local development (`pytest`, `ruff`, `mypy`):

```bash
pip install -e ".[dev]"
```

## Quickstart

### 1. Deterministic Verification in `pytest`

```python
from citecheck_eval import Citation, SourceChunk, assert_grounded

chunks = [
    SourceChunk(
        chunk_id="q4-1",
        source_id="earnings-2025.pdf",
        text="Acme Corp reported $12.5 million in revenue on March 15, 2025, up 18% YoY.",
    )
]

# Passes deterministic chunk, quote, numeric, date, and entity checks
report = assert_grounded(
    "Acme Corp earned $12.5M on 2025-03-15, an 18% increase.",
    chunks,
    citations=[Citation(chunk_id="q4-1", quote="$12.5 million in revenue")],
)
assert report.grounding_score == 1.0
```

If a citation is hallucinated or a number/date/quote mismatches, `assert_grounded()` raises `CitationVerificationError` (a subclass of `AssertionError`) with per-claim issue codes (`MISSING_CHUNK`, `QUOTE_MISMATCH`, `NUMERIC_MISMATCH`, `DATE_MISMATCH`, `ENTITY_MISMATCH`, etc.).

### 2. Multi-Claim Reports & Grounding Scores

```python
from citecheck_eval import Citation, ClaimInput, SourceChunk, score_grounding, verify_citations

chunks = [
    SourceChunk(chunk_id="c1", text="Retention reached 94% across North America."),
    SourceChunk(chunk_id="c2", text="SOC2 Type II certification was completed in Q1 2025."),
]

claims = [
    ClaimInput(claim="Retention reached 94% in North America.", citations=[Citation(chunk_id="c1")]),
    ClaimInput(claim="SOC2 certification finished in Q1 2025.", citations=[Citation(chunk_id="c2")]),
]

report = verify_citations(claims, chunks)
print(report.summary)
print(score_grounding(claims, chunks))  # 1.0
```

### 3. Custom Faithfulness Judge

```python
from citecheck_eval import JudgeResult, SourceChunk, verify_citations

def custom_judge(claim: str, cited_chunks: list[SourceChunk]) -> JudgeResult:
    supported = all(word in cited_chunks[0].text for word in ("94%", "North America"))
    return JudgeResult(
        faithful=supported,
        score=1.0 if supported else 0.0,
        rationale="Verified key metrics against cited passage.",
    )

chunks = [SourceChunk(chunk_id="c1", text="Retention reached 94% across North America.")]
report = verify_citations(
    "Retention reached 94% in North America.",
    chunks,
    citations=["c1"],
    judge=custom_judge,
)
assert report.passed
```

### 4. Optional Gemini LLM-as-a-Judge

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and pass `GeminiJudge()`:

```python
from citecheck_eval import GeminiJudge, SourceChunk, assert_grounded

chunks = [SourceChunk(chunk_id="c1", text="Acme Corp grew revenue by 18% in 2025.")]
judge = GeminiJudge(model="gemini-2.5-flash")

assert_grounded(
    "Acme Corp grew revenue by 18% in 2025.",
    chunks,
    citations=["c1"],
    judge=judge,
)
```

## Live Interactive Web Playground

You can launch a local zero-dependency web UI to test claims, chunks, citations, deterministic checks, and judges live in your browser:

```bash
python examples/live_app.py
```

This starts a local server at `http://127.0.0.1:8765` with one-click presets for grounded claims, numeric/quote mismatches, missing chunk IDs, and entity/date hallucinations, plus optional `GeminiJudge` testing.

## Architecture Overview

```text
src/citecheck_eval/
├── models.py         # Pydantic v2 models: SourceChunk, Citation, ClaimCheckResult, EvalReport
├── deterministic.py  # Fast zero-cost checks: quotes, spans, chunk IDs, numbers, dates, entities
├── judge.py          # FaithfulnessJudge protocol, CallableJudge adapter, optional GeminiJudge
├── assertions.py     # verify_citations, score_grounding, assert_grounded, CitationVerificationError
└── __init__.py       # Public package exports
```

## Development

```bash
ruff check .
mypy src tests
pytest
```

## License

MIT License — see [LICENSE](LICENSE).
