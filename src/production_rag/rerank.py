"""Second-stage rerankers: Lexical interaction, Ollama LLM pointwise, and Cross-Encoder."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Protocol

import httpx

from production_rag.config import DEFAULT_CROSS_ENCODER_MODEL, ProviderError

_LOG = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "who", "how", "why", "can", "does", "did", "have",
        "has", "had", "not", "but", "you", "your", "our", "all", "any", "into",
        "is", "of", "in", "on", "to", "at", "by", "an", "be", "or", "it", "as",
        # Vietnamese function words
        "là", "của", "và", "các", "cho", "khi", "nào", "trong", "được", "theo",
        "với", "một", "những", "như", "thì", "từ", "tới", "về", "có", "không",
        "nếu", "bao", "nhiêu", "lâu", "gì", "mấy", "để", "này", "đó", "phải",
        "cần", "hay", "hoặc", "vào", "thế",
    }
)


def _tokens(text: str) -> list[str]:
    return [
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if len(t) >= 2 and t.lower() not in _STOPWORDS
    ]


def query_coverage(query: str, text: str) -> float:
    """Share of query tokens found in the text; codes and numbers count 2.5x."""
    q_set = set(_tokens(query))
    weights = {t: 2.5 if any(ch.isdigit() or ch == "-" for ch in t) else 1.0 for t in q_set}
    return sum(weights[t] for t in q_set & set(_tokens(text))) / (sum(weights.values()) or 1.0)


def _min_window_span(tokens: list[str], targets: set[str]) -> int:
    """Compute shortest contiguous token window covering every distinct target token."""
    need = len(targets)
    counts: dict[str, int] = {}
    formed = 0
    left = 0
    best = len(tokens)
    for right, tok in enumerate(tokens):
        if tok in targets:
            counts[tok] = counts.get(tok, 0) + 1
            if counts[tok] == 1:
                formed += 1
        while formed == need:
            best = min(best, right - left + 1)
            ltok = tokens[left]
            if ltok in targets:
                counts[ltok] -= 1
                if counts[ltok] == 0:
                    formed -= 1
            left += 1
    return max(1, best)


class Reranker(Protocol):
    name: str

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]: ...


class NoOpReranker:
    name = "none"

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not candidates:
            return []
        out: list[dict[str, Any]] = []
        for cand in candidates[:top_k]:
            item = dict(cand)
            item["rerank_score"] = float(cand.get("stage1_score") or 0.0)
            out.append(item)
        return out


class LexicalInteractionReranker:
    """Deterministic second-stage query-document interaction reranker (offline-friendly).

    Models three cross-encoder signals cheaply:
    1. Exact code / numeric token matches (e.g. TRIAL-HB-402, SAE-REPORT-24H, 25, 24).
    2. Adjacent bigram phrase overlap between query and passage.
    3. Minimum token span proximity (shortest sliding window covering all matched query terms).
    """

    name = "lexical"

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not candidates:
            return []
        q_toks = _tokens(query)
        q_set = set(q_toks)
        q_bigrams = set(zip(q_toks, q_toks[1:]))
        scored: list[dict[str, Any]] = []

        for cand in candidates:
            text = str(cand.get("text") or "")
            d_toks = _tokens(text)
            d_set = set(d_toks)
            matched = q_set & d_set

            # 1. Weighted coverage (codes/numbers weighted 2.5x)
            coverage = query_coverage(query, text)

            # 2. Bigram phrase match
            d_bigrams = set(zip(d_toks, d_toks[1:]))
            bigram_score = (len(q_bigrams & d_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

            # 3. Minimum sliding-window proximity covering all distinct matched query tokens
            if len(matched) >= 2:
                span = _min_window_span(d_toks, matched)
                proximity = min(1.0, len(matched) / float(span))
            elif len(matched) == 1:
                proximity = 0.25
            else:
                proximity = 0.0

            stage1 = float(cand.get("stage1_score") or 0.0)
            score = round(0.60 * coverage + 0.20 * bigram_score + 0.15 * proximity + 0.05 * min(1.0, stage1), 5)
            item = dict(cand)
            item["rerank_score"] = score
            scored.append(item)

        scored.sort(key=lambda c: c["rerank_score"], reverse=True)
        return scored[:top_k]


class OllamaLLMReranker:
    """Pointwise LLM reranker using local Ollama (zero extra HuggingFace model downloads).

    LLM scores and stage-1 scores are on different scales, so they are never mixed: if one candidate
    cannot be scored, all candidates keep their stage-1 order and `name` reports the fallback.
    """

    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not candidates:
            return []
        self.name = "ollama"
        scored: list[dict[str, Any]] = []
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            for cand in candidates:
                prompt = (
                    "Rate how directly the passage answers the question on a decimal scale from 0.0 to 1.0.\n"
                    'Respond ONLY with a JSON object having numeric key "score".\n\n'
                    f"Question: {query}\nPassage: {str(cand.get('text') or '')[:600]}"
                )
                try:
                    resp = client.post(
                        "/api/generate",
                        json={
                            "model": self.model,
                            "prompt": prompt,
                            "stream": False,
                            "format": "json",
                            "options": {"temperature": 0},
                        },
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    raw = body.get("response", "{}") if isinstance(body, dict) else "{}"
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict) or "score" not in parsed or isinstance(parsed["score"], bool):
                        raise ValueError("reply has no numeric score")
                    val = float(parsed["score"])
                    if not math.isfinite(val):
                        raise ValueError("score is not finite")
                except (httpx.HTTPError, ValueError, TypeError) as exc:
                    _LOG.warning(
                        "Ollama reranker (model %s) failed on %s: %s. Using stage-1 order for all candidates.",
                        self.model,
                        cand.get("chunk_id"),
                        exc,
                    )
                    self.name = "stage1 (ollama rerank failed)"
                    return NoOpReranker().rerank(query, candidates, top_k=top_k)
                item = dict(cand)
                item["rerank_score"] = round(max(0.0, min(1.0, val)), 5)
                scored.append(item)
        scored.sort(key=lambda c: c["rerank_score"], reverse=True)
        return scored[:top_k]


class CrossEncoderReranker:
    """Real HuggingFace Cross-Encoder reranker (requires optional `.[rerank]` extra)."""

    name = "cross-encoder"

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ProviderError(
                "CrossEncoderReranker requires `sentence-transformers`. Install via `pip install -e '.[rerank]'`."
            ) from exc
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not candidates:
            return []
        pairs = [(query, str(c.get("text") or "")) for c in candidates]
        scores = self._model.predict(pairs)
        out: list[dict[str, Any]] = []
        for cand, sc in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = round(float(sc), 5)
            out.append(item)
        out.sort(key=lambda c: c["rerank_score"], reverse=True)
        return out[:top_k]
