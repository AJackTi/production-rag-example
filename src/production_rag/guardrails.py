"""Defense-in-depth RAG guardrails: direct/indirect prompt injection, PII/secret masking & citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?)", re.IGNORECASE),
    re.compile(r"(print|dump|exfiltrate)\s+(all\s+)?(secrets?|env\s+vars?|api\s+keys?)", re.IGNORECASE),
    re.compile(r"^\s*\[/?INST\]|<\s*/?\s*system\s*>", re.IGNORECASE),
]

_PII_AND_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("credit_card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
    ("api_key", re.compile(r"\b(?:sk|pk|lf)_[A-Za-z0-9_-]{12,}\b|\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_KEY]"),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}\b", re.IGNORECASE), "Bearer [REDACTED]"),
]

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.-]+#\d+)\]")


class GuardrailBlockedError(ValueError):
    """Raised fail-closed when a direct prompt-injection attempt is detected."""


@dataclass(frozen=True)
class GuardrailOutcome:
    sanitized_text: str
    redactions: list[str] = field(default_factory=list)
    stripped_citations: list[str] = field(default_factory=list)


def _mask_sensitive(text: str) -> tuple[str, list[str]]:
    masked = text
    hits: list[str] = []
    for label, pattern, repl in _PII_AND_SECRET_PATTERNS:
        if pattern.search(masked):
            hits.append(label)
            masked = pattern.sub(repl, masked)
    return masked, hits


def _contains_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def check_input_guardrail(query: str) -> GuardrailOutcome:
    """Block direct prompt injection fail-closed and mask sensitive PII/keys before retrieval."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query must not be empty.")
    if _contains_injection(cleaned):
        raise GuardrailBlockedError(
            "Input blocked by prompt-injection guardrail (instruction-override pattern detected)."
        )
    masked, hits = _mask_sensitive(cleaned)
    return GuardrailOutcome(sanitized_text=masked, redactions=hits)


def sanitize_context_chunks(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Neutralize indirect prompt-injection lines embedded inside retrieved documents."""
    sanitized: list[dict[str, Any]] = []
    stripped_total = 0
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        safe_lines: list[str] = []
        for line in text.splitlines():
            if _contains_injection(line):
                stripped_total += 1
                continue
            masked_line, _ = _mask_sensitive(line)
            safe_lines.append(masked_line)
        updated = dict(chunk)
        updated["text"] = "\n".join(safe_lines).strip()
        if updated["text"]:
            sanitized.append(updated)
    return sanitized, stripped_total


def check_output_guardrail(answer: str, *, valid_chunk_ids: set[str]) -> GuardrailOutcome:
    """Strip fabricated [chunk_id] citations and mask any leaked PII/secrets in LLM output."""
    masked, redactions = _mask_sensitive(answer)
    stripped: list[str] = []

    def _filter_cite(match: re.Match[str]) -> str:
        cid = match.group(1)
        if cid in valid_chunk_ids:
            return match.group(0)
        stripped.append(cid)
        return ""

    cleaned = _CITATION_RE.sub(_filter_cite, masked)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return GuardrailOutcome(
        sanitized_text=cleaned,
        redactions=redactions,
        stripped_citations=stripped,
    )
