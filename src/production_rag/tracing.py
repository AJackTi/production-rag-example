"""Structured span-tree observability tracer (local UTF-8 JSONL + optional Langfuse hook)."""

from __future__ import annotations

import contextlib
import json
import math
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx

from production_rag.guardrails import mask_sensitive_text


class TraceContext:
    """Active RAG trace collecting per-stage latency spans and metadata."""

    def __init__(self, trace_id: str, operation: str, query: str) -> None:
        self.trace_id = trace_id
        self.operation = operation
        self.query = mask_sensitive_text(query)[0]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._t0 = time.perf_counter()
        self.spans: list[dict[str, Any]] = []
        self.status: str = "ok"
        self.metadata: dict[str, Any] = {}

    @contextlib.contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        span_data: dict[str, Any] = {"name": name, "attributes": dict(attrs)}
        t_start = time.perf_counter()
        try:
            yield span_data
        finally:
            span_data["duration_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
            self.spans.append(span_data)

    def set_result(self, *, status: str = "ok", **meta: Any) -> None:
        self.status = status
        self.metadata.update(meta)

    def to_dict(self) -> dict[str, Any]:
        # Always redact the full string BEFORE truncating so secrets spanning index 120 cannot leak
        safe_query, _ = mask_sensitive_text(self.query)
        return {
            "trace_id": self.trace_id,
            "timestamp": self.started_at,
            "operation": self.operation,
            "query_preview": safe_query[:120],
            "status": self.status,
            "total_ms": round((time.perf_counter() - self._t0) * 1000.0, 3),
            "spans": self.spans,
            "metadata": self.metadata,
        }


class SpanTracer:
    """Persists RAG trace spans to local JSONL and optionally ships to Langfuse."""

    def __init__(
        self,
        trace_file: Path,
        *,
        langfuse_host: str | None = None,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
    ) -> None:
        self.trace_file = trace_file
        self.langfuse_host = langfuse_host
        self.langfuse_public_key = langfuse_public_key
        self.langfuse_secret_key = langfuse_secret_key

    @contextlib.contextmanager
    def start_trace(self, operation: str, *, query: str) -> Iterator[TraceContext]:
        ctx = TraceContext(trace_id=uuid.uuid4().hex[:12], operation=operation, query=query)
        try:
            yield ctx
        except Exception as exc:
            if ctx.status == "ok":
                ctx.set_result(status="error", error_type=type(exc).__name__)
            else:
                ctx.metadata.setdefault("error_type", type(exc).__name__)
            raise
        finally:
            record = ctx.to_dict()
            self._write_jsonl(record)
            self._maybe_export_langfuse(record)

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _maybe_export_langfuse(self, record: dict[str, Any]) -> None:
        if not (self.langfuse_host and self.langfuse_public_key and self.langfuse_secret_key):
            return
        payload = {
            "batch": [
                {
                    "id": record["trace_id"],
                    "type": "trace-create",
                    "timestamp": record["timestamp"],
                    "body": {
                        "id": record["trace_id"],
                        "name": f"production-rag:{record['operation']}",
                        "input": {"query": record["query_preview"]},
                        "metadata": {
                            "status": record["status"],
                            "total_ms": record["total_ms"],
                            "spans": record["spans"],
                            **record["metadata"],
                        },
                    },
                }
            ]
        }
        try:
            httpx.post(
                f"{self.langfuse_host.rstrip('/')}/api/public/ingestion",
                auth=(self.langfuse_public_key, self.langfuse_secret_key),
                json=payload,
                timeout=3.0,
            )
        except (httpx.HTTPError, httpx.InvalidURL):
            pass  # Observability export must never break user answers


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    return num if math.isfinite(num) else None


def summarize_traces(trace_file: Path) -> dict[str, Any]:
    """Compute latency percentiles (p50/p95) and per-span averages from local JSONL traces."""
    if not trace_file.is_file():
        return {"total_traces": 0, "blocked_count": 0, "p50_total_ms": 0.0, "p95_total_ms": 0.0, "avg_span_ms": {}}

    records: list[dict[str, Any]] = []
    for line in trace_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                records.append(rec)
        except ValueError:
            continue

    if not records:
        return {"total_traces": 0, "blocked_count": 0, "p50_total_ms": 0.0, "p95_total_ms": 0.0, "avg_span_ms": {}}

    totals = sorted((_safe_float(r.get("total_ms")) or 0.0) for r in records)
    p50 = statistics.median(totals)
    p95_idx = max(0, min(len(totals) - 1, math.ceil(0.95 * len(totals)) - 1))
    p95 = totals[p95_idx]

    span_buckets: dict[str, list[float]] = {}
    blocked = 0
    for r in records:
        if r.get("status") == "blocked":
            blocked += 1
        for sp in r.get("spans") or []:
            if isinstance(sp, dict) and sp.get("name"):
                dur = _safe_float(sp.get("duration_ms"))
                if dur is not None:
                    span_buckets.setdefault(str(sp["name"]), []).append(dur)

    avg_span = {name: round(sum(vals) / len(vals), 3) for name, vals in sorted(span_buckets.items())}
    return {
        "total_traces": len(records),
        "blocked_count": blocked,
        "p50_total_ms": round(p50, 3),
        "p95_total_ms": round(p95, 3),
        "avg_span_ms": avg_span,
    }
