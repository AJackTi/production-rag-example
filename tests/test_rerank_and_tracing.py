import json
import httpx
import pytest

from production_rag.config import ProviderError
from production_rag.rerank import (
    CrossEncoderReranker,
    LexicalInteractionReranker,
    NoOpReranker,
    OllamaLLMReranker,
)
from production_rag.tracing import SpanTracer, summarize_traces


def test_lexical_interaction_reranker_promotes_exact_phrase_and_code_match():
    reranker = LexicalInteractionReranker()
    candidates = [
        {
            "chunk_id": "noise#1",
            "text": "General study administration timeline and patient schedule overview for trial operations.",
            "stage1_score": 0.90,
        },
        {
            "chunk_id": "trial_protocol#1",
            "text": "Protocol TRIAL-HB-402 administers 25 mg BID oral dosage with primary endpoint at Week 24.",
            "stage1_score": 0.72,
        },
    ]
    ranked = reranker.rerank("What is the TRIAL-HB-402 oral dosage and primary endpoint?", candidates, top_k=2)
    assert ranked[0]["chunk_id"] == "trial_protocol#1"
    assert ranked[0]["rerank_score"] > ranked[1]["rerank_score"]


def test_lexical_reranker_uses_minimum_window_span_not_max_span():
    reranker = LexicalInteractionReranker()
    filler = " ".join(f"pad{i}" for i in range(40))
    # Tight adjacent cluster PLUS a distant repetition of 'dosage' must still beat spread-out terms
    tight_with_repeat = {
        "chunk_id": "tight#1",
        "text": f"oral dosage endpoint {filler} dosage",
        "stage1_score": 0.5,
    }
    spread_out = {
        "chunk_id": "spread#1",
        "text": f"oral {filler[:30]} dosage {filler[:30]} endpoint",
        "stage1_score": 0.5,
    }
    ranked = reranker.rerank("oral dosage endpoint", [spread_out, tight_with_repeat], top_k=2)
    assert ranked[0]["chunk_id"] == "tight#1"
    assert ranked[0]["rerank_score"] > ranked[1]["rerank_score"]
    assert NoOpReranker().rerank("q", [tight_with_repeat], top_k=0) == []


def test_ollama_llm_reranker_handles_valid_nondict_nan_and_http_error(monkeypatch):
    req = httpx.Request("POST", "http://127.0.0.1:11434/api/generate")
    responses = iter(
        [
            httpx.Response(200, json={"response": '{"score": 0.92}'}, request=req),
            httpx.Response(200, json={"response": "null"}, request=req),
            httpx.Response(200, json={"response": '{"score": "NaN"}'}, request=req),
            httpx.Response(500, text="internal error", request=req),
        ]
    )

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            return next(responses)

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    reranker = OllamaLLMReranker("http://127.0.0.1:11434", "qwen2.5:3b")
    cands = [
        {"chunk_id": "good#1", "text": "good", "stage1_score": 0.1},
        {"chunk_id": "nondict#2", "text": "nondict", "stage1_score": 0.3},
        {"chunk_id": "nan#3", "text": "nan", "stage1_score": 0.2},
        {"chunk_id": "err#4", "text": "err", "stage1_score": 0.4},
    ]
    ranked = reranker.rerank("query", cands, top_k=4)
    by_id = {c["chunk_id"]: c["rerank_score"] for c in ranked}
    assert by_id["good#1"] == 0.92
    assert by_id["nondict#2"] == 0.3
    # NaN MUST fall back to stage1_score (0.2), NOT silently become 1.0!
    assert by_id["nan#3"] == 0.2
    assert by_id["err#4"] == 0.4
    assert ranked[0]["chunk_id"] == "good#1"


def test_cross_encoder_missing_dependency_raises_provider_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _block_st(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("No module named 'sentence_transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_st)
    with pytest.raises(ProviderError, match="sentence-transformers"):
        CrossEncoderReranker()


def test_span_tracer_redacts_full_query_before_slicing_and_exports_langfuse(tmp_path, monkeypatch):
    trace_file = tmp_path / "traces" / "rag_traces.jsonl"
    captured: list[dict] = []

    def _fake_post(url, *, auth, json, timeout):
        captured.append({"url": url, "auth": auth, "json": json})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx, "post", _fake_post)

    tracer = SpanTracer(
        trace_file,
        langfuse_host="http://127.0.0.1:3000",
        langfuse_public_key="pk-lf-11111111-aaaa",
        langfuse_secret_key="sk-lf-22222222-bbbb",
    )

    # Put secret right across the 120-char slice boundary so slicing before redaction would leak a prefix
    prefix = "A" * 112
    secret_query = f"{prefix} sk-proj-SECRET1234567890-abcdef and 123-45-6789"
    with tracer.start_trace("ask", query=secret_query) as trace:
        with trace.span("retrieve_stage1", candidates=8):
            pass
        trace.set_result(status="ok", citations=["cold_chain_sop#1"], tokens_est=42)

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert "sk-proj-" not in record["query_preview"]
    assert "SECRET123" not in record["query_preview"]
    assert "123-45-6789" not in record["query_preview"]

    assert len(captured) == 1
    assert captured[0]["url"] == "http://127.0.0.1:3000/api/public/ingestion"
    lf_input = captured[0]["json"]["batch"][0]["body"]["input"]["query"]
    assert "sk-proj-" not in lf_input
    assert "SECRET123" not in lf_input


def test_summarize_traces_uses_nearest_rank_p95_and_tolerates_corrupt_durations(tmp_path):
    trace_file = tmp_path / "traces.jsonl"
    rows = [json.dumps({"total_ms": float(i), "status": "ok", "spans": []}) for i in range(1, 21)]
    rows.append(json.dumps({"total_ms": "bad-float", "status": "ok", "spans": [{"name": "s", "duration_ms": "oops"}]}))
    trace_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    summary = summarize_traces(trace_file)
    assert summary["total_traces"] == 21
    # Nearest-rank p95 on 20 valid + 1 zeroed (0..20): ceil(0.95*21)-1 = 19 -> 19.0
    assert summary["p95_total_ms"] == 19.0
