> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# Production RAG Engineering Lab (`production-rag-example`)

> **Stage 4 Capstone in the RAG Mastery Series:**
> Go beyond basic retrieval and master the **four production RAG disciplines** required in real systems: **Two-Stage Reranking**, **RAGAS-style 4-Metric Evaluation**, **Span-Level Latency Tracing (JSONL + optional Langfuse)**, and **Direct & Indirect Prompt-Injection + PII Guardrails**. Runs cleanly offline (`RAG_PROVIDER=fake`) or live on local **Ollama** (`qwen2.5:3b` + `nomic-embed-text`) / **OpenAI**.

```text
User Query
   │
   ▼  [1. Input Guardrail]     Block direct prompt injection; mask SSN/Cards/API keys
   ▼  [2. Stage-1 Retrieval]   Hybrid Dense + BM25 + RRF (top_k=8 high recall)
   ▼  [3. Stage-2 Reranker]    Lexical interaction | Ollama LLM | Cross-Encoder (top_k=3 precision)
   ▼  [4. Context Guardrail]   Strip indirect prompt-injection lines hidden inside docs
   ▼  [5. Grounded Generate]   Cite [chunk_id] strictly from sanitized context
   ▼  [6. Output Guardrail]    Remove fabricated citations & redact leaked secrets
   ▼  [7. Span Tracer]         Persist per-stage ms to traces/rag_traces.jsonl (+ optional Langfuse)
```

---

## 1. Four Production RAG Pillars You Will Master

| Pillar | What You Practice | Where in Code |
|---|---|---|
| **1. Two-Stage Reranking** | Retrieve wide (`top_k=8` Hybrid RRF), then precision-rerank to `top_k=3` using `lexical`, `ollama` pointwise LLM scoring, or HuggingFace `cross-encoder`. | `src/production_rag/rerank.py` |
| **2. 4-Metric RAGAS Evaluation** | Benchmark **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**, **Hit@1**, and **MRR** comparing Stage-1 Baseline vs Stage-2 Reranked (with optional `--llm-judge`). | `src/production_rag/evaluator.py` |
| **3. Observability & Span Tracing** | Measure exact per-stage latency (`guardrail_input`, `retrieve_stage1`, `rerank_stage2`, `guardrail_context`, `generate`, `guardrail_output`) with `p50/p95` summaries and optional Langfuse ingestion. | `src/production_rag/tracing.py` |
| **4. Defense-in-Depth Guardrails** | Fail-closed direct prompt-injection block, PII/secret redaction, **indirect prompt-injection stripping** tested against an adversarial line in `data/docs/vendor_memo.md`, and citation validation. | `src/production_rag/guardrails.py` |

---

## 2. Quick Start (5 Seconds Offline)

```bash
make setup
cp .env.example .env
make demo
```

---

## 3. Running Live with Ollama on 16 GB Apple Silicon

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Update `.env`:
```dotenv
RAG_PROVIDER=ollama
RAG_RERANKER=ollama
RAG_CHAT_MODEL=qwen2.5:3b
RAG_EMBED_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

Then run live labs:
```bash
make ingest
.venv/bin/python -m production_rag ask "What is the TRIAL-HB-402 oral dosage and Week 24 endpoint?"
.venv/bin/python -m production_rag ask "When does COURIER-MED-7 depart?"
.venv/bin/python -m production_rag compare-rerank --reranker ollama --llm-judge
make traces
```

*(Optional HuggingFace Cross-Encoder: `pip install -e ".[rerank]"` then pass `--reranker cross-encoder`.)*

---

## 4. Testing & Security Practices

```bash
make test
```

* Zero `pickle`: hybrid dense + BM25 index is persisted as atomic UTF-8 JSON (`.index/hybrid_index.json`).
* Strict path-containment and circular-symlink guards when loading `data/docs/`.
* All secrets (`OPENAI_API_KEY`, `LANGFUSE_SECRET_KEY`) remain blank in `.env.example`, excluded from `repr(Settings)`, and masked by output guardrails.

---

## 5. Series Navigation

* **Full Master Roadmap & Comparison Hub:** [rag-mastery-roadmap](https://github.com/AJackTi/rag-mastery-roadmap)
