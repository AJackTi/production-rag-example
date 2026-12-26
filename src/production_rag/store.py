"""Zero-pickle JSON Hybrid Vector + BM25 Store with Fake/Ollama/OpenAI embeddings."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from production_rag.config import ProviderError, Settings
from production_rag.guardrails import _fold, mask_sensitive_text

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_BM25_ANALYZER = "unigram+bigram-v1"
_ALLOWED_EXT = frozenset({".md", ".txt"})


class UnsafePathError(ValueError):
    """Raised when a document path violates directory containment or symlink rules."""


def _safe_resolve(path: Path, *, strict: bool = True) -> Path:
    try:
        return path.resolve(strict=strict)
    except RuntimeError as exc:
        raise UnsafePathError(f"Circular symlink detected for {path}: {exc}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"Circular symlink detected for {path}: {exc}") from None
        raise


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2]


def bm25_terms(text: str) -> list[str]:
    """Unigrams plus adjacent bigrams for BM25.

    Vietnamese puts spaces between syllables, not words, so bigrams keep compounds such as
    "bảo hiểm" distinct from their parts. Single digits are kept so "Điều 5" stays searchable.
    """
    normalized = unicodedata.normalize("NFC", text).lower()
    terms: list[str] = []
    for line in normalized.splitlines():
        toks = [t for t in _TOKEN_RE.findall(line) if len(t) >= 2 or t.isdigit()]
        terms.extend(toks)
        terms.extend(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    return terms


def _fake_embed(text: str, dims: int = 128) -> list[float]:
    vec = [0.0] * dims
    for tok in tokenize(text):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _sanitize_err(msg: str) -> str:
    return mask_sensitive_text(msg)[0]


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    if not texts:
        return []
    if settings.provider == "fake":
        return [_fake_embed(t) for t in texts]
    if settings.provider == "ollama":
        try:
            with httpx.Client(base_url=settings.ollama_base_url, timeout=settings.timeout_seconds) as client:
                resp = client.post("/api/embed", json={"model": settings.embed_model, "input": texts})
                resp.raise_for_status()
                body = resp.json()
            raw_vecs = body["embeddings"]
            if not isinstance(raw_vecs, list):
                raise TypeError("embeddings must be a list")
            vectors = [[float(x) for x in v] for v in raw_vecs]
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            raise ProviderError(_sanitize_err(f"Ollama embedding request failed: {exc}")) from None
        if len(vectors) != len(texts):
            raise ProviderError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} inputs.")
        return vectors

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY must be set when RAG_PROVIDER=openai.")
    base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
    try:
        with httpx.Client(base_url=base, timeout=settings.timeout_seconds) as client:
            resp = client.post(
                "/embeddings",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={"model": settings.embed_model, "input": texts},
            )
            resp.raise_for_status()
            body = resp.json()
        data = sorted(body["data"], key=lambda x: x["index"])
        vectors = [[float(x) for x in item["embedding"]] for item in data]
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        raise ProviderError(_sanitize_err(f"OpenAI embedding request failed: {exc}")) from None
    if len(vectors) != len(texts):
        raise ProviderError(f"OpenAI returned {len(vectors)} embeddings for {len(texts)} inputs.")
    return vectors


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _slug(source: str) -> str:
    """Turn a relative path into an ID that can sit in [brackets] and that the PII masker leaves alone."""
    slug = source
    for _ in range(2):  # Second pass cleans up the [REDACTED_*] marker
        folded, _origin = _fold(slug)
        slug = mask_sensitive_text(re.sub(r"[^\w./-]+", "-", folded).strip("-"))[0]
    return slug or "doc"


def _document_ids(sources: list[str]) -> dict[str, str]:
    """Map each relative path to a unique ID, e.g. "eu/Refund Policy.md" -> "eu/refund-policy"."""
    slugs = {s: _slug(str(Path(s).with_suffix("").as_posix())) for s in sources}
    counts = Counter(slugs.values())
    return {
        s: slug if counts[slug] == 1 else f"{slug}-{hashlib.blake2b(s.encode('utf-8'), digest_size=4).hexdigest()}"
        for s, slug in slugs.items()
    }


def _split_markdown(path: Path, source: str, document_id: str) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    chunks: list[dict[str, Any]] = []
    heading = path.stem
    for idx, para in enumerate(paras, start=1):
        if para.startswith("#"):
            heading = para.splitlines()[0].lstrip("# ").strip()
        chunks.append(
            {
                "chunk_id": f"{document_id}#{idx}",
                "source": source,
                "section": heading,
                "text": para,
            }
        )
    return chunks


def collect_docs(docs_dir: Path) -> list[Path]:
    try:
        base = _safe_resolve(docs_dir, strict=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}") from None
    if not base.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    out: list[Path] = []
    seen: set[Path] = set()
    for entry in sorted(docs_dir.rglob("*")):
        if any(part.startswith(".") for part in entry.relative_to(docs_dir).parts):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.suffix.lower() not in _ALLOWED_EXT:
            continue
        try:
            resolved = _safe_resolve(entry, strict=True)
        except FileNotFoundError:
            raise UnsafePathError(f"Broken symlink detected for {entry}.") from None
        if not resolved.is_relative_to(base):
            raise UnsafePathError(f"Path {entry} resolves outside {docs_dir}.")
        rel_resolved = resolved.relative_to(base)
        if any(part.startswith(".") for part in rel_resolved.parts):
            raise UnsafePathError(f"Symlink {entry} targets hidden path {rel_resolved}.")
        if resolved.suffix.lower() not in _ALLOWED_EXT:
            raise UnsafePathError(f"Symlink {entry} targets disallowed file type {resolved.suffix!r}.")
        if not resolved.is_file() or resolved in seen:
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def build_index(settings: Settings) -> dict[str, Any]:
    """Ingest docs into a zero-pickle UTF-8 JSON index (dense vectors + BM25 tokens)."""
    files = collect_docs(settings.docs_dir)
    chunks: list[dict[str, Any]] = []
    base = settings.docs_dir.resolve()
    sources = [f.relative_to(base).as_posix() for f in files]
    document_ids = _document_ids(sources)
    for f, source in zip(files, sources):
        chunks.extend(_split_markdown(f, source, document_ids[source]))

    vectors = embed_texts([c["text"] for c in chunks], settings) if chunks else []
    if len(vectors) != len(chunks):
        raise ProviderError(
            f"Embedding count mismatch: received {len(vectors)} embeddings for {len(chunks)} chunks."
        )
    for chunk, vec in zip(chunks, vectors):
        chunk["embedding"] = vec
        chunk["tokens"] = bm25_terms(chunk["text"] + "\n" + chunk["source"])

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    index_path = settings.index_dir / "hybrid_index.json"
    payload = {
        "provider": settings.provider,
        "embed_model": settings.embed_model if settings.provider != "fake" else "fake-hash-128",
        "docs_dir": str(base),
        "bm25_analyzer": _BM25_ANALYZER,
        "chunks": chunks,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".index-", suffix=".json", dir=settings.index_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_name, index_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    return {"documents": len(files), "chunks": len(chunks), "index_path": str(index_path)}


def retrieve_hybrid(query: str, settings: Settings, *, top_k: int) -> list[dict[str, Any]]:
    """Stage-1 Hybrid retrieval (Dense Cosine + BM25 fused via Reciprocal Rank Fusion)."""
    index_path = settings.index_dir / "hybrid_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Index not found at {index_path}. Run `ingest` first.")
    data = json.loads(index_path.read_text(encoding="utf-8"))

    expected_model = settings.embed_model if settings.provider != "fake" else "fake-hash-128"
    if data.get("provider") != settings.provider or data.get("embed_model") != expected_model:
        raise ValueError(
            f"Index mismatch: on-disk index uses provider={data.get('provider')!r} "
            f"embed_model={data.get('embed_model')!r}, but current settings require "
            f"provider={settings.provider!r} embed_model={expected_model!r}. Re-run `ingest`."
        )

    if data.get("bm25_analyzer") != _BM25_ANALYZER:
        raise ValueError("Index was built with an older BM25 tokenizer. Re-run `ingest`.")

    if data.get("docs_dir") != str(settings.docs_dir.resolve()):
        raise ValueError(
            f"Index was built from {data.get('docs_dir')!r}, but RAG_DOCS_DIR is {str(settings.docs_dir)!r}. "
            "Re-run `ingest`."
        )

    chunks: list[dict[str, Any]] = data.get("chunks") or []
    if not chunks or top_k <= 0:
        return []

    q_vec = embed_texts([query], settings)[0]
    q_toks = bm25_terms(query)

    # Dense ranking
    dense_scores = [_cosine(q_vec, c["embedding"]) for c in chunks]
    dense_scored = sorted(
        ((dense_scores[idx], idx) for idx in range(len(chunks))),
        key=lambda x: x[0],
        reverse=True,
    )
    dense_rank = {idx: rank for rank, (sc, idx) in enumerate(dense_scored, start=1) if sc > 0.0}

    # BM25 ranking
    n_docs = len(chunks)
    avgdl = sum(len(c["tokens"]) for c in chunks) / max(1, n_docs)
    df: Counter[str] = Counter()
    for c in chunks:
        for t in set(c["tokens"]):
            df[t] += 1

    bm25_scores: list[tuple[float, int]] = []
    for idx, c in enumerate(chunks):
        tf = Counter(c["tokens"])
        dl = len(c["tokens"]) or 1
        score = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            num = tf[t] * 2.5
            den = tf[t] + 1.5 * (1.0 - 0.75 + 0.75 * dl / max(1.0, avgdl))
            score += idf * (num / den)
        bm25_scores.append((score, idx))
    bm25_scores.sort(key=lambda x: x[0], reverse=True)
    bm25_rank = {idx: rank for rank, (sc, idx) in enumerate(bm25_scores, start=1) if sc > 0}

    # Reciprocal Rank Fusion (k=60), excluding zero-signal chunks
    fused: list[tuple[float, int]] = []
    for idx in range(n_docs):
        if idx not in dense_rank and idx not in bm25_rank:
            continue
        rrf = 0.0
        if idx in dense_rank:
            rrf += 1.0 / (60.0 + dense_rank[idx])
        if idx in bm25_rank:
            rrf += 1.0 / (60.0 + bm25_rank[idx])
        fused.append((rrf, idx))
    fused.sort(key=lambda x: x[0], reverse=True)

    results: list[dict[str, Any]] = []
    for rrf_score, idx in fused[:top_k]:
        c = chunks[idx]
        results.append(
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "section": c["section"],
                "text": c["text"],
                "stage1_score": round(rrf_score * 30.0, 5),
            }
        )
    return results
