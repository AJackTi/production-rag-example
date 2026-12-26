# Design Document: `production-rag-example` (Advanced Production RAG Lab)

- **Date:** 2026-12-26
- **Local Directory:** `<RAG-root>/production-rag-example`
- **GitHub Repo:** `https://github.com/AJackTi/production-rag-example` (public, standalone)

## Intent & Four Production Engineering Pillars
Extends the 8-framework RAG Mastery Series with the four production disciplines required in real deployments:
1. **Two-Stage Retrieval + Cross-Encoder/LLM Reranking:** Hybrid Stage-1 recall (Dense Cosine + BM25 + RRF, `top_k=8`) followed by context sanitization and Stage-2 precision reranking (`lexical` offline interaction reranker, `ollama` LLM pointwise reranker, or optional HuggingFace `cross-encoder`).
2. **RAGAS-Style 4-Metric Automated Evaluation:** Quantitative benchmarking of **Context Precision**, **Context Recall**, **Faithfulness**, and **Answer Relevancy** plus **Hit@1 / MRR** — comparing baseline vs reranked pipelines side-by-side (`compare-rerank`).
3. **Structured Span Tracing & Latency Observability:** Per-stage span tree (`guardrail_input`, `retrieve_stage1`, `guardrail_context`, `rerank_stage2`, `generate`, `guardrail_output`) persisted as redacted UTF-8 JSONL (`traces/rag_traces.jsonl`) with nearest-rank p50/p95 summary CLI and optional Langfuse export.
4. **Defense-in-Depth Guardrails:** Blocks direct prompt injection, strips/quarantines single- and cross-line indirect prompt-injection payloads hidden inside retrieved documents before Stage-2 reranking, redacts PII/secrets on input, trace previews, provider errors, and output, and enforces strict grounded citations + fail-closed refusal.
