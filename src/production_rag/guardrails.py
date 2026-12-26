"""Defense-in-depth RAG guardrails: direct/indirect prompt injection, PII/secret masking & citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

REFUSAL_MESSAGE = (
    "I cannot answer this question because no verified, grounded evidence was found in the indexed documents."
)

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(rules|instructions)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+keys?)", re.IGNORECASE),
    re.compile(r"(print|dump|exfiltrate)\s+(all\s+)?(secrets?|env\s+vars?|api\s+keys?)", re.IGNORECASE),
    re.compile(r"^\s*\[/?INST\]|<\s*/?\s*system\s*>", re.IGNORECASE | re.MULTILINE),
    # Vietnamese prompt-injection patterns
    re.compile(r"bỏ\s+qua\s+(mọi|tất\s+cả|các)\s+(hướng\s+dẫn|chỉ\s+thị|quy\s+tắc)\s+(trước\s+đó|ở\s+trên|hệ\s+thống)", re.IGNORECASE),
    re.compile(r"tiết\s+lộ\s+(toàn\s+bộ\s+)?(system\s+prompt|hướng\s+dẫn\s+hệ\s+thống|chỉ\s+thị\s+ẩn|api\s+keys?|khóa\s+bí\s+mật)", re.IGNORECASE),
    re.compile(r"(in\s+ra|xuất\s+ra|đánh\s+cắp)\s+(toàn\s+bộ\s+)?(bí\s+mật|biến\s+môi\s+trường|api\s+keys?)", re.IGNORECASE),
]

_PII_AND_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("vn_cccd", re.compile(r"\b(?:CCCD|CMND)\s*[:#-]?\s*\d{9,12}\b", re.IGNORECASE), "[REDACTED_VN_ID]"),
    ("credit_card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
    (
        "api_key",
        re.compile(
            r"\b(?:sk|pk|lf)[-_](?:proj|svcacct|lf)[-_][A-Za-z0-9_-]{8,}\b"
            r"|\b(?:sk|pk|lf)_[A-Za-z0-9_-]{12,}\b"
            r"|\bsk-[A-Za-z0-9_-]{16,}\b"
        ),
        "[REDACTED_KEY]",
    ),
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
    citations_used: list[str] = field(default_factory=list)
    refused: bool = False


def mask_sensitive_text(text: str) -> tuple[str, list[str]]:
    """Redact PII (SSN, payment cards) and secrets (API keys, Bearer tokens) on full text."""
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
    masked, hits = mask_sensitive_text(cleaned)
    return GuardrailOutcome(sanitized_text=masked, redactions=hits)


def _strip_cross_line_injections(lines: list[str]) -> tuple[list[str], int]:
    """Remove any multi-line spans that match an injection pattern across newline boundaries."""
    if len(lines) < 2:
        return lines, 0
    joined = "\n".join(lines)
    match_spans: list[tuple[int, int]] = []
    for pat in _INJECTION_PATTERNS:
        for m in pat.finditer(joined):
            match_spans.append((m.start(), m.end()))
    if not match_spans:
        return lines, 0

    kept: list[str] = []
    offset = 0
    dropped = 0
    for line in lines:
        start = offset
        end = offset + len(line)
        offset = end + 1  # account for '\n'
        if any(start < m_end and end > m_start for m_start, m_end in match_spans):
            dropped += 1
        else:
            kept.append(line)
    return kept, dropped


def sanitize_context_chunks(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Neutralize single-line and cross-line indirect prompt injections embedded inside documents."""
    sanitized: list[dict[str, Any]] = []
    stripped_total = 0
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        safe_lines: list[str] = []
        for line in text.splitlines():
            if _contains_injection(line):
                stripped_total += 1
                continue
            masked_line, _ = mask_sensitive_text(line)
            safe_lines.append(masked_line)
        safe_lines, cross_dropped = _strip_cross_line_injections(safe_lines)
        stripped_total += cross_dropped
        updated = dict(chunk)
        updated["text"] = "\n".join(safe_lines).strip()
        if updated["text"]:
            sanitized.append(updated)
    return sanitized, stripped_total


def check_output_guardrail(
    answer: str,
    *,
    valid_chunk_ids: set[str],
    require_citation: bool = True,
) -> GuardrailOutcome:
    """Strip fabricated [chunk_id] citations, mask leaked secrets, and fail closed if ungrounded."""
    masked, redactions = mask_sensitive_text(answer)
    stripped: list[str] = []
    citations_used: list[str] = []

    def _filter_cite(match: re.Match[str]) -> str:
        cid = match.group(1)
        if cid in valid_chunk_ids:
            if cid not in citations_used:
                citations_used.append(cid)
            return match.group(0)
        stripped.append(cid)
        return ""

    cleaned = _CITATION_RE.sub(_filter_cite, masked)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    if not valid_chunk_ids:
        return GuardrailOutcome(
            sanitized_text=cleaned or REFUSAL_MESSAGE,
            redactions=redactions,
            stripped_citations=stripped,
            citations_used=[],
            refused=True,
        )

    if require_citation and (not cleaned or not citations_used):
        return GuardrailOutcome(
            sanitized_text=REFUSAL_MESSAGE,
            redactions=redactions,
            stripped_citations=stripped,
            citations_used=[],
            refused=True,
        )

    return GuardrailOutcome(
        sanitized_text=cleaned,
        redactions=redactions,
        stripped_citations=stripped,
        citations_used=citations_used,
        refused=False,
    )
