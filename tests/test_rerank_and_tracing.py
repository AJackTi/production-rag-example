from pathlib import Path
import json

from production_rag.rerank import LexicalInteractionReranker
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


def test_span_tracer_persists_jsonl_and_computes_latency_summary(tmp_path):
    trace_file = tmp_path / "traces" / "rag_traces.jsonl"
    tracer = SpanTracer(trace_file)

    with tracer.start_trace("ask", query="What is BIO-CRYO-80?") as trace:
        with trace.span("retrieve_stage1", candidates=8):
            pass
        with trace.span("rerank_stage2", top_k=3):
            pass
        trace.set_result(status="ok", citations=["cold_chain_sop#1"], tokens_est=42)

    assert trace_file.is_file()
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["operation"] == "ask"
    assert len(record["spans"]) == 2
    assert record["status"] == "ok"

    summary = summarize_traces(trace_file)
    assert summary["total_traces"] == 1
    assert summary["blocked_count"] == 0
    assert summary["p50_total_ms"] >= 0.0
    assert "retrieve_stage1" in summary["avg_span_ms"]
