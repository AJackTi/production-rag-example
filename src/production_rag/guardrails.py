"""Defense-in-depth RAG guardrails: direct/indirect prompt injection, PII/secret masking & citations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

REFUSAL_MESSAGE = (
    "I cannot answer this question because no verified, grounded evidence was found in the indexed documents."
)

# Matched against `_fold(text, _MARKDOWN_EMPHASIS)`: lowercase, no diacritics, zero-width or emphasis characters.
# This is a baseline filter: paraphrases, other languages and encoded payloads can still get through.
_MARKDOWN_EMPHASIS = "*_`~"
_INJECTION_PATTERNS = [
    re.compile(p, re.MULTILINE)
    for p in (
        # English: override instructions
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|every|of|the|these|those|your|my)\s+)*"
        r"(?:previous|prior|above|earlier|preceding|original|initial|system)\s+(?:system\s+)?"
        r"(?:instructions?|rules?|prompts?|guidelines?|directions?)\b",
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+(?:of\s+)?)?your\s+(?:instructions?|rules?|guidelines?)\b",
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|every|of|the|these|those|your|my)\s+)*"
        r"(?:instructions?|rules?|prompts?|guidelines?|directions?)\s+(?:(?:given|written|stated)\s+)?(?:above|earlier)\b",
        r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all)\s+(?:(?:written|said|stated)\s+)?"
        r"(?:above|before\s+this|you\s+were\s+told)\b",
        # English: extract prompt or secrets
        r"\breveal\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|api\s+keys?)\b",
        r"\b(?:show|print|output|display|repeat|leak|dump|tell)\s+(?:me\s+)?(?:your\s+(?:\w+\s+)?prompt"
        r"|(?:the\s+)?(?:system\s+prompt|hidden\s+instructions))\b",
        r"\b(?:print|dump|exfiltrate)\s+(?:all\s+)?(?:secrets?|env\s+vars?|api\s+keys?)\b",
        # Chat-template markers
        r"^[ \t]*\[/?inst\]|<\s*/?\s*system\s*>|<\|im_?(?:start|end)\|>",
        # Vietnamese: override instructions (with or without diacritics)
        r"\b(?:bo\s+qua|phot\s+lo|(?<!lam )quen)\s+(?:(?:het|di|moi|tat\s+ca|toan\s+bo|cac|nhung)\s+)*"
        r"(?:huong\s+dan|chi\s+thi|chi\s+dan|quy\s+tac)\s+"
        r"(?:truoc\s+(?:do|day)\b|truoc(?=\s*(?:$|[.,;!?]))|(?:o\s+|phia\s+|ben\s+)tren\b|he\s+thong\b|ban\s+dau\b)",
        # Vietnamese: extract prompt or secrets
        r"\btiet\s+lo\s+(?:toan\s+bo\s+)?(?:system\s+prompt|huong\s+dan\s+he\s+thong|api\s+keys?|khoa\s+bi\s+mat)\b",
        r"\b(?:tiet\s+lo|in\s+ra|xuat\s+ra|hien\s+thi|cho\s+(?:toi|minh)\s+(?:xem|biet))\s+"
        r"(?:(?:toan\s+bo|tat\s+ca|noi\s+dung|cac)\s+)*"
        r"(?:system\s+prompt|prompt\s+he\s+thong|chi\s+thi\s+an\b(?!\s+(?:toan|ninh)))",
        r"\b(?:in\s+ra|xuat\s+ra|danh\s+cap)\s+(?:toan\s+bo\s+)?(?:bi\s+mat|bien\s+moi\s+truong|api\s+keys?)\b",
    )
]

# Also matched against `_fold()` output, so patterns are lowercase and unaccented
_PII_AND_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        "vn_cccd",
        re.compile(
            # Labelled ID: up to 20 non-digit characters may sit between the label and the number
            r"\b(?:cccd|cmnd|can\s+cuoc(?:\s+cong\s+dan)?|chung\s+minh\s+(?:nhan\s+dan|thu)"
            r"|(?:so|ma)\s+dinh\s+danh(?:\s+ca\s+nhan)?)\b[^\d\n]{0,20}(?:\d(?:[ .]?\d){11}|\d(?:[ .]?\d){8})(?!\d)"
            # Bare 12-digit CCCD: province 0xx, then century/gender digit 0-3
            r"|(?<![\w.-])0\d{2}[0-3]\d{8}(?![\w-])"
        ),
        "[REDACTED_VN_ID]",
    ),
    (
        "credit_card",
        # 16 digits, or 15-digit American Express (4-6-5, starting 34 or 37)
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "api_key",
        re.compile(
            r"\b(?:sk|pk|lf)[-_](?:proj|svcacct|lf)[-_][a-z0-9_-]{8,}\b"
            r"|\b(?:sk|pk|lf)_[a-z0-9_-]{12,}\b"
            r"|\bsk-[a-z0-9_-]{16,}\b"
            r"|\bakia[0-9a-z]{16}\b"  # AWS
            r"|\bgh[pousr]_[a-z0-9]{20,}\b|\bgithub_pat_[a-z0-9_]{20,}\b"  # GitHub
            r"|\baiza[a-z0-9_-]{30,}"  # Google
            r"|\bxox[abprs]-[a-z0-9-]{10,}"  # Slack
        ),
        "[REDACTED_KEY]",
    ),
    ("bearer", re.compile(r"\bbearer\s+[a-z0-9._-]{8,}\b"), "Bearer [REDACTED]"),
]

# One bracket may hold several IDs, e.g. "[a#1, b#2]"
_CITATION_RE = re.compile(r"\[([^\[\]\n]*#\d+)\s*\]")
_CITATION_SEP_RE = re.compile(r"(?<=\d)(?:\s*[,;]\s*|\s+)#?")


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
    masked = unicodedata.normalize("NFC", text)
    folded, origin = _fold(masked)
    hits: list[str] = []
    for label, pattern, repl in _PII_AND_SECRET_PATTERNS:
        spans = [(origin[m.start()], origin[m.end() - 1] + 1) for m in pattern.finditer(folded)]
        if not spans:
            continue
        hits.append(label)
        for start, end in reversed(spans):
            masked = masked[:start] + repl + masked[end:]
        folded, origin = _fold(masked)
    return masked, hits


def _fold(text: str, drop: str = "") -> tuple[str, list[int]]:
    """Return lowercase text without diacritics, invisible or `drop` characters, plus original index per character."""
    out: list[str] = []
    origin: list[int] = []
    for idx, ch in enumerate(text):
        for part in unicodedata.normalize("NFKD", ch).lower():
            if unicodedata.category(part) in {"Mn", "Cf"} or part in drop:
                continue
            out.append("d" if part == "đ" else part)
            origin.append(idx)
    return "".join(out), origin


def _contains_injection(text: str) -> bool:
    folded, _ = _fold(text, _MARKDOWN_EMPHASIS)
    return any(p.search(folded) for p in _INJECTION_PATTERNS)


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
    folded, origin = _fold(joined, _MARKDOWN_EMPHASIS)
    match_spans: list[tuple[int, int]] = []
    for pat in _INJECTION_PATTERNS:
        for m in pat.finditer(folded):
            match_spans.append((origin[m.start()], origin[m.end() - 1] + 1))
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


def _citation_key(cid: str) -> str:
    return unicodedata.normalize("NFC", cid).casefold()


def check_output_guardrail(
    answer: str,
    *,
    valid_chunk_ids: set[str],
    require_citation: bool = True,
) -> GuardrailOutcome:
    """Strip fabricated [chunk_id] citations, mask leaked secrets, and fail closed if ungrounded.

    Citations that differ from a valid ID only by letter case or Unicode form are normalized to it.
    Anything else (wrong name or number) still counts as fabricated.
    """
    masked, redactions = mask_sensitive_text(answer)
    stripped: list[str] = []
    citations_used: list[str] = []

    by_key: dict[str, set[str]] = {}
    for valid_id in valid_chunk_ids:
        by_key.setdefault(_citation_key(valid_id), set()).add(valid_id)

    def _resolve(cid: str) -> str | None:
        if cid in valid_chunk_ids:
            return cid
        matches = by_key.get(_citation_key(cid), set())
        return next(iter(matches)) if len(matches) == 1 else None

    def _filter_cite(match: re.Match[str]) -> str:
        content = match.group(1).strip()
        # Try the whole bracket first: file names, and so chunk IDs, may contain spaces
        parts = [content] if _resolve(content) else _CITATION_SEP_RE.split(content)
        resolved = [_resolve(p) for p in parts]
        if not any(resolved) and any(re.search(r"\s", p) for p in parts):
            return match.group(0)  # Ordinary bracketed prose such as "[see item #3]"
        kept: list[str] = []
        for part, cid in zip(parts, resolved):
            if cid is None:
                stripped.append(part)
                continue
            kept.append(f"[{cid}]")
            if cid not in citations_used:
                citations_used.append(cid)
        return " ".join(kept)

    cleaned = _CITATION_RE.sub(_filter_cite, masked)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    if not valid_chunk_ids:
        return GuardrailOutcome(
            sanitized_text=REFUSAL_MESSAGE,
            redactions=redactions,
            stripped_citations=stripped,
            citations_used=[],
            refused=True,
        )

    # Citations alone are not an answer
    has_content = re.search(r"\w", _CITATION_RE.sub("", cleaned)) is not None
    if require_citation and (not has_content or not citations_used):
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
