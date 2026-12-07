"""Fast, zero-API-cost deterministic checks for citation and grounding verification."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from citecheck_eval.models import Citation, DeterministicIssue, SourceChunk

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_WEEKDAYS: frozenset[str] = frozenset(
    {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
    }
)

_LEADING_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "of",
        "to",
        "with",
        "as",
        "and",
        "or",
        "but",
        "if",
        "when",
        "while",
        "although",
        "because",
        "since",
        "however",
        "therefore",
        "moreover",
        "additionally",
        "furthermore",
        "according",
        "based",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "their",
        "there",
        "here",
        "yes",
        "no",
        "per",
        "under",
        "over",
        "between",
        "during",
        "after",
        "before",
    }
)

_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {"of", "the", "and", "for", "in", "on", "de", "la", "van", "von", "&"}
)

_SCALE_FACTORS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "m": 1_000_000.0,
    "mn": 1_000_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
    "t": 1_000_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}

_CITATION_MARKER_RE = re.compile(
    r"\[(?:\d+(?:\s*,\s*\d+)*|(?:chunk|src|doc|ref)[-_a-zA-Z0-9]+)\]"
)

_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_MONTH_NAMES_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_WRITTEN_DATE_MDY_RE = re.compile(
    rf"\b({_MONTH_NAMES_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_WRITTEN_DATE_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES_PATTERN})\.?,?\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    rf"\b({_MONTH_NAMES_PATTERN})\.?,?\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_QUARTER_YEAR_RE = re.compile(r"\bQ([1-4])\s+((?:19|20)\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([+-])?"
    r"(?:[$€£¥]\s*)?"
    r"(\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.(\d+))?"
    r"(?:\s*(%|percent\b|thousand\b|million\b|billion\b|trillion\b|[kKmMbBtT]\b|mn\b|bn\b))?",
    re.IGNORECASE,
)

_TITLE_WORD = r"[A-Z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*"
_CONNECTOR_GROUP = r"(?:of|the|and|for|in|on|de|la|van|von|&)"
_MULTI_WORD_ENTITY_RE = re.compile(
    rf"\b{_TITLE_WORD}(?:\s+(?:{_CONNECTOR_GROUP}\s+)?{_TITLE_WORD})+\b"
)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b")
_CAMEL_ENTITY_RE = re.compile(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*\b")
_ALPHANUM_CODE_RE = re.compile(r"\b[A-Z]{2,}[-\s]?\d+(?:\.\d+)*\b")
_SINGLE_PROPER_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:[-'][A-Za-z]+)*)\b")


class DeterministicCheckConfig(BaseModel):
    """Configuration controlling which deterministic verification checks are executed."""

    require_citations: bool = Field(
        default=True,
        description="Emit an error if a claim has zero citations.",
    )
    check_quotes: bool = Field(
        default=True,
        description="Verify citation quotes against the cited chunk text.",
    )
    check_spans: bool = Field(
        default=True,
        description="Verify citation start_char/end_char bounds and alignment with quotes.",
    )
    check_numbers: bool = Field(
        default=True,
        description="Verify numeric values in claims appear in the cited chunks.",
    )
    check_dates: bool = Field(
        default=True,
        description="Verify dates and years in claims appear in the cited chunks.",
    )
    check_entities: bool = Field(
        default=True,
        description="Verify proper nouns, acronyms, and identifiers in claims appear in chunks.",
    )
    min_quote_similarity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum normalized quote similarity (1.0 requires exact normalized substring)."
        ),
    )


class DeterministicCheckOutcome(BaseModel):
    """Structured result of running deterministic checks on a single claim."""

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    issues: list[DeterministicIssue] = Field(default_factory=list)
    matched_chunk_ids: list[str] = Field(default_factory=list)
    missing_chunk_ids: list[str] = Field(default_factory=list)


def normalize_text(text: str, *, lowercase: bool = True) -> str:
    """Normalize unicode, quotes, dashes, and whitespace for resilient text comparison."""
    normalized = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        normalized = normalized.replace(src, dst)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized.lower() if lowercase else normalized


def build_chunk_index(chunks: Sequence[SourceChunk]) -> dict[str, SourceChunk]:
    """Build a lookup map from chunk_id to SourceChunk, rejecting duplicate IDs."""
    index: dict[str, SourceChunk] = {}
    for chunk in chunks:
        if chunk.chunk_id in index:
            raise ValueError(f"Duplicate chunk_id '{chunk.chunk_id}' found in source chunks.")
        index[chunk.chunk_id] = chunk
    return index


def _best_substring_similarity(needle: str, haystack: str) -> float:
    """Compute the best fuzzy similarity of `needle` against any window in `haystack`."""
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    if len(haystack) <= len(needle) * 1.4:
        return SequenceMatcher(None, needle, haystack).ratio()

    matcher = SequenceMatcher(None, needle, haystack)
    longest = matcher.find_longest_match(0, len(needle), 0, len(haystack))
    if longest.size == 0:
        return SequenceMatcher(None, needle, haystack).ratio()

    win_start = max(0, longest.b - longest.a - max(10, len(needle) // 5))
    win_end = min(len(haystack), win_start + int(len(needle) * 1.35) + 10)
    window = haystack[win_start:win_end]
    return SequenceMatcher(None, needle, window).ratio()


def verify_quote(
    quote: str,
    chunk: SourceChunk,
    *,
    min_similarity: float = 1.0,
) -> DeterministicIssue | None:
    """Verify that `quote` appears verbatim or normalized inside `chunk.text`."""
    if not quote.strip():
        return DeterministicIssue(
            code="EMPTY_QUOTE",
            message=f"Citation for chunk '{chunk.chunk_id}' has an empty quote.",
            severity="error",
            chunk_id=chunk.chunk_id,
            observed=quote,
        )

    if quote in chunk.text:
        return None

    norm_quote = normalize_text(quote)
    norm_chunk = normalize_text(chunk.text)
    if norm_quote in norm_chunk:
        return None

    if min_similarity < 1.0:
        similarity = _best_substring_similarity(norm_quote, norm_chunk)
        if similarity >= min_similarity:
            return None
        return DeterministicIssue(
            code="QUOTE_MISMATCH",
            message=(
                f"Quote for chunk '{chunk.chunk_id}' did not meet similarity threshold "
                f"({similarity:.2f} < {min_similarity:.2f})."
            ),
            severity="error",
            chunk_id=chunk.chunk_id,
            expected=chunk.text[:240],
            observed=quote,
        )

    return DeterministicIssue(
        code="QUOTE_MISMATCH",
        message=f"Quoted text was not found in chunk '{chunk.chunk_id}'.",
        severity="error",
        chunk_id=chunk.chunk_id,
        expected=chunk.text[:240],
        observed=quote,
    )


def verify_citation_target(
    citation: Citation,
    chunk_map: Mapping[str, SourceChunk],
    *,
    check_quotes: bool = True,
    check_spans: bool = True,
    min_quote_similarity: float = 1.0,
) -> list[DeterministicIssue]:
    """Verify chunk-ID existence, optional character span bounds, and optional quote text."""
    chunk = chunk_map.get(citation.chunk_id)
    if chunk is None:
        return [
            DeterministicIssue(
                code="MISSING_CHUNK",
                message=f"Cited chunk '{citation.chunk_id}' does not exist in source chunks.",
                severity="error",
                chunk_id=citation.chunk_id,
                observed=citation.chunk_id,
            )
        ]

    issues: list[DeterministicIssue] = []
    span_valid = False

    if check_spans and citation.start_char is not None and citation.end_char is not None:
        if citation.end_char > len(chunk.text):
            issues.append(
                DeterministicIssue(
                    code="INVALID_SPAN",
                    message=(
                        f"Citation span [{citation.start_char}, {citation.end_char}) exceeds "
                        f"chunk '{chunk.chunk_id}' length ({len(chunk.text)})."
                    ),
                    severity="error",
                    chunk_id=chunk.chunk_id,
                    expected=f"0..{len(chunk.text)}",
                    observed=f"{citation.start_char}..{citation.end_char}",
                )
            )
        else:
            span_valid = True
            if check_quotes and citation.quote is not None:
                span_text = chunk.text[citation.start_char : citation.end_char]
                span_chunk = SourceChunk(chunk_id=chunk.chunk_id, text=span_text)
                span_issue = verify_quote(
                    citation.quote,
                    span_chunk,
                    min_similarity=min_quote_similarity,
                )
                if span_issue is not None:
                    issues.append(
                        DeterministicIssue(
                            code="SPAN_QUOTE_MISMATCH",
                            message=(
                                f"Quoted text does not match span [{citation.start_char}, "
                                f"{citation.end_char}) in chunk '{chunk.chunk_id}'."
                            ),
                            severity="error",
                            chunk_id=chunk.chunk_id,
                            expected=span_text,
                            observed=citation.quote,
                        )
                    )

    if check_quotes and citation.quote is not None and not span_valid:
        quote_issue = verify_quote(
            citation.quote,
            chunk,
            min_similarity=min_quote_similarity,
        )
        if quote_issue is not None:
            issues.append(quote_issue)

    return issues


def _strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER_RE.sub(" ", text)


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(not (end <= o_start or start >= o_end) for o_start, o_end in occupied)


def _extract_dates_with_spans(text: str) -> tuple[list[tuple[str, str]], list[tuple[int, int]]]:
    """Return list of `(canonical_date, surface_text)` and matched character spans."""
    cleaned = normalize_text(text, lowercase=False)
    dates: list[tuple[str, str]] = []
    occupied: list[tuple[int, int]] = []

    for match in _ISO_DATE_RE.finditer(cleaned):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            occupied.append(match.span())
            dates.append((f"{year:04d}-{month:02d}-{day:02d}", match.group(0)))

    for match in _WRITTEN_DATE_MDY_RE.finditer(cleaned):
        if _overlaps(match.span(), occupied):
            continue
        month = _MONTH_MAP[match.group(1).lower()]
        day = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31:
            occupied.append(match.span())
            dates.append((f"{year:04d}-{month:02d}-{day:02d}", match.group(0)))

    for match in _WRITTEN_DATE_DMY_RE.finditer(cleaned):
        if _overlaps(match.span(), occupied):
            continue
        day = int(match.group(1))
        month = _MONTH_MAP[match.group(2).lower()]
        year = int(match.group(3))
        if 1 <= day <= 31:
            occupied.append(match.span())
            dates.append((f"{year:04d}-{month:02d}-{day:02d}", match.group(0)))

    for match in _MONTH_YEAR_RE.finditer(cleaned):
        if _overlaps(match.span(), occupied):
            continue
        month = _MONTH_MAP[match.group(1).lower()]
        year = int(match.group(2))
        occupied.append(match.span())
        dates.append((f"{year:04d}-{month:02d}", match.group(0)))

    for match in _QUARTER_YEAR_RE.finditer(cleaned):
        if _overlaps(match.span(), occupied):
            continue
        quarter = int(match.group(1))
        year = int(match.group(2))
        occupied.append(match.span())
        dates.append((f"{year:04d}-Q{quarter}", match.group(0)))

    for match in _YEAR_RE.finditer(cleaned):
        if _overlaps(match.span(), occupied):
            continue
        year = int(match.group(1))
        occupied.append(match.span())
        dates.append((f"{year:04d}", match.group(0)))

    return dates, occupied


def _expand_date_granularity(canonical_dates: Sequence[str]) -> set[str]:
    """Expand full dates into compatible coarser representations (month-year, year)."""
    expanded: set[str] = set()
    for item in canonical_dates:
        expanded.add(item)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", item):
            expanded.add(item[:7])
            expanded.add(item[:4])
        elif re.fullmatch(r"\d{4}-\d{2}", item) or re.fullmatch(r"\d{4}-Q[1-4]", item):
            expanded.add(item[:4])
    return expanded


def check_date_consistency(claim: str, chunks: Sequence[SourceChunk]) -> list[DeterministicIssue]:
    """Check that all dates, months, quarters, and years in `claim` appear in `chunks`."""
    if not chunks:
        return []

    claim_dates, _ = _extract_dates_with_spans(_strip_citation_markers(claim))
    if not claim_dates:
        return []

    source_canonical: list[str] = []
    for chunk in chunks:
        chunk_dates, _ = _extract_dates_with_spans(chunk.text)
        source_canonical.extend(code for code, _ in chunk_dates)

    supported = _expand_date_granularity(source_canonical)
    issues: list[DeterministicIssue] = []
    seen_missing: set[str] = set()

    for canonical, surface in claim_dates:
        if canonical not in supported and canonical not in seen_missing:
            seen_missing.add(canonical)
            issues.append(
                DeterministicIssue(
                    code="DATE_MISMATCH",
                    message=(
                        f"Date '{surface}' ({canonical}) in claim is not supported "
                        "by cited chunks."
                    ),
                    severity="error",
                    expected=", ".join(sorted(supported)) if supported else None,
                    observed=surface,
                )
            )

    return issues


def _extract_numbers(text: str) -> list[tuple[float, str, str]]:
    """Extract `(canonical_value, kind, surface_text)` tuples, ignoring dates and citations."""
    cleaned = normalize_text(_strip_citation_markers(text), lowercase=False)
    _, date_spans = _extract_dates_with_spans(cleaned)

    results: list[tuple[float, str, str]] = []
    for match in _NUMBER_RE.finditer(cleaned):
        if _overlaps(match.span(), date_spans):
            continue
        sign = -1.0 if match.group(1) == "-" else 1.0
        int_part = match.group(2).replace(",", "")
        frac_part = match.group(3)
        raw_num = float(f"{int_part}.{frac_part}" if frac_part else int_part) * sign
        suffix = (match.group(4) or "").lower()

        if suffix in ("%", "percent"):
            results.append((raw_num, "percent", match.group(0).strip()))
        elif suffix in _SCALE_FACTORS:
            results.append((raw_num * _SCALE_FACTORS[suffix], "scalar", match.group(0).strip()))
        else:
            results.append((raw_num, "scalar", match.group(0).strip()))

    return results


def _number_supported(
    value: float,
    kind: str,
    source_numbers: Sequence[tuple[float, str, str]],
) -> bool:
    for src_val, src_kind, _ in source_numbers:
        if kind == src_kind and math.isclose(value, src_val, rel_tol=1e-6, abs_tol=1e-9):
            return True
    return False


def check_numeric_consistency(
    claim: str, chunks: Sequence[SourceChunk]
) -> list[DeterministicIssue]:
    """Check that numeric values and percentages in `claim` appear in `chunks`."""
    if not chunks:
        return []

    claim_numbers = _extract_numbers(claim)
    if not claim_numbers:
        return []

    source_numbers: list[tuple[float, str, str]] = []
    for chunk in chunks:
        source_numbers.extend(_extract_numbers(chunk.text))

    issues: list[DeterministicIssue] = []
    seen_missing: set[tuple[float, str]] = set()

    for value, kind, surface in claim_numbers:
        if not _number_supported(value, kind, source_numbers):
            key = (value, kind)
            if key in seen_missing:
                continue
            seen_missing.add(key)
            expected_preview = ", ".join(s for _, _, s in source_numbers[:10]) or None
            issues.append(
                DeterministicIssue(
                    code="NUMERIC_MISMATCH",
                    message=(
                        f"Numeric value '{surface}' in claim was not found in the cited chunks."
                    ),
                    severity="error",
                    expected=expected_preview,
                    observed=surface,
                )
            )

    return issues


def _clean_entity_phrase(phrase: str) -> str:
    tokens = phrase.split()
    while tokens and tokens[0].lower() in _LEADING_STOPWORDS:
        tokens.pop(0)
    while tokens and tokens[-1].lower() in _CONNECTOR_WORDS:
        tokens.pop()
    return " ".join(tokens)


def _is_sentence_start(text: str, pos: int) -> bool:
    prefix = text[:pos].rstrip()
    if not prefix:
        return True
    return prefix[-1] in ".?!:\n"


def extract_entities(text: str) -> list[str]:
    """Extract proper-noun phrases, acronyms, CamelCase names, and alphanumeric IDs."""
    cleaned = normalize_text(_strip_citation_markers(text), lowercase=False)
    entities: list[str] = []
    seen_lower: set[str] = set()

    def _add(raw: str) -> None:
        candidate = raw.strip(".,;:!?\"'()[]")
        if candidate.lower().endswith(("'s", "\u2019s")):
            candidate = candidate[:-2]
        candidate = _clean_entity_phrase(candidate)
        if len(candidate) < 2:
            return
        lower = candidate.lower()
        if lower in _MONTH_MAP or lower in _WEEKDAYS or lower in _LEADING_STOPWORDS:
            return
        if re.fullmatch(r"q[1-4]", lower):
            return
        if lower not in seen_lower:
            seen_lower.add(lower)
            entities.append(candidate)

    for match in _ALPHANUM_CODE_RE.finditer(cleaned):
        _add(match.group(0))

    for match in _MULTI_WORD_ENTITY_RE.finditer(cleaned):
        _add(match.group(0))

    for match in _ACRONYM_RE.finditer(cleaned):
        _add(match.group(0))

    for match in _CAMEL_ENTITY_RE.finditer(cleaned):
        _add(match.group(0))

    for match in _SINGLE_PROPER_RE.finditer(cleaned):
        if _is_sentence_start(cleaned, match.start()):
            continue
        _add(match.group(1))

    return entities


def check_entity_consistency(claim: str, chunks: Sequence[SourceChunk]) -> list[DeterministicIssue]:
    """Check that named entities, acronyms, and identifiers in `claim` appear in `chunks`."""
    if not chunks:
        return []

    entities = extract_entities(claim)
    if not entities:
        return []

    norm_corpus = normalize_text(" \n ".join(chunk.text for chunk in chunks))
    issues: list[DeterministicIssue] = []

    for entity in entities:
        norm_entity = normalize_text(entity)
        pattern = rf"(?<!\w){re.escape(norm_entity)}(?!\w)"
        if re.search(pattern, norm_corpus) is None:
            issues.append(
                DeterministicIssue(
                    code="ENTITY_MISMATCH",
                    message=f"Entity '{entity}' in claim was not found in the cited chunks.",
                    severity="error",
                    observed=entity,
                )
            )

    return issues


def run_deterministic_checks(
    claim: str,
    citations: Sequence[Citation],
    chunks: Sequence[SourceChunk],
    *,
    config: DeterministicCheckConfig | None = None,
) -> DeterministicCheckOutcome:
    """Run all enabled deterministic checks for a claim against the provided source chunks."""
    cfg = config or DeterministicCheckConfig()
    chunk_map = build_chunk_index(chunks)
    issues: list[DeterministicIssue] = []

    matched_chunk_ids: list[str] = []
    missing_chunk_ids: list[str] = []
    seen_matched: set[str] = set()
    seen_missing: set[str] = set()

    if not citations:
        if cfg.require_citations:
            issues.append(
                DeterministicIssue(
                    code="NO_CITATIONS",
                    message="Claim has no citations attached.",
                    severity="error",
                )
            )
            return DeterministicCheckOutcome(
                passed=False,
                score=0.0,
                issues=issues,
                matched_chunk_ids=[],
                missing_chunk_ids=[],
            )
        return DeterministicCheckOutcome(
            passed=True,
            score=1.0,
            issues=[],
            matched_chunk_ids=[],
            missing_chunk_ids=[],
        )

    citation_checks_total = 0
    citation_checks_failed = 0

    for citation in citations:
        citation_checks_total += 1
        target_issues = verify_citation_target(
            citation,
            chunk_map,
            check_quotes=cfg.check_quotes,
            check_spans=cfg.check_spans,
            min_quote_similarity=cfg.min_quote_similarity,
        )
        if citation.chunk_id in chunk_map:
            if citation.chunk_id not in seen_matched:
                seen_matched.add(citation.chunk_id)
                matched_chunk_ids.append(citation.chunk_id)
        else:
            if citation.chunk_id not in seen_missing:
                seen_missing.add(citation.chunk_id)
                missing_chunk_ids.append(citation.chunk_id)

        if target_issues:
            issues.extend(target_issues)
            if any(issue.severity == "error" for issue in target_issues):
                citation_checks_failed += 1

    cited_chunks = [chunk_map[cid] for cid in matched_chunk_ids]

    consistency_checks_total = 0
    consistency_checks_failed = 0

    if cited_chunks:
        if cfg.check_dates:
            consistency_checks_total += 1
            date_issues = check_date_consistency(claim, cited_chunks)
            if date_issues:
                issues.extend(date_issues)
                consistency_checks_failed += 1

        if cfg.check_numbers:
            consistency_checks_total += 1
            num_issues = check_numeric_consistency(claim, cited_chunks)
            if num_issues:
                issues.extend(num_issues)
                consistency_checks_failed += 1

        if cfg.check_entities:
            consistency_checks_total += 1
            entity_issues = check_entity_consistency(claim, cited_chunks)
            if entity_issues:
                issues.extend(entity_issues)
                consistency_checks_failed += 1

    error_count = sum(1 for issue in issues if issue.severity == "error")
    passed = error_count == 0

    if not cited_chunks:
        score = 0.0
    elif passed:
        score = 1.0
    else:
        total_units = max(1, citation_checks_total + consistency_checks_total)
        failed_units = citation_checks_failed + consistency_checks_failed
        score = max(0.0, min(0.99, 1.0 - (failed_units / total_units)))

    return DeterministicCheckOutcome(
        passed=passed,
        score=round(score, 4),
        issues=issues,
        matched_chunk_ids=matched_chunk_ids,
        missing_chunk_ids=missing_chunk_ids,
    )
