> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# Production RAG Engineering Lab (`production-rag-example`)

> **Stage 4 Capstone in the RAG Mastery Series:**
> Go beyond basic retrieval and master the **four production RAG disciplines** required in real systems: **Two-Stage Reranking**, **RAGAS-style 4-Metric Evaluation**, **Span-Level Latency Tracing (JSONL + optional Langfuse)**, and **Direct & Indirect Prompt-Injection + PII Guardrails**. Runs cleanly offline (`RAG_PROVIDER=fake`) or live on local **Ollama** (`qwen2.5:3b` + `nomic-embed-text`) / **OpenAI**.

```text
User Query
   │
   ▼  [1. Input Guardrail]     Block direct prompt injection; mask SSN/Cards/API keys
   ▼  [2. Stage-1 Retrieval]   Hybrid Dense + BM25 + RRF (top_k=8 high recall)
   ▼  [3. Context Guardrail]   Strip single- & cross-line indirect prompt-injection from candidates
   ▼  [4. Stage-2 Reranker]    Lexical interaction | Ollama LLM | Cross-Encoder (top_k=3 precision)
   ▼  [5. Grounded Generate]   Cite [chunk_id] strictly from sanitized context
   ▼  [6. Output Guardrail]    Remove fabricated citations, mask leaked secrets & fail-closed if ungrounded
   ▼  [7. Span Tracer]         Persist redacted per-stage ms to traces/rag_traces.jsonl (+ optional Langfuse)
```

---

## 1. Four Production RAG Pillars You Will Master

| Pillar | What You Practice | Where in Code |
|---|---|---|
| **1. Two-Stage Reranking** | Retrieve wide (`top_k=8` Hybrid RRF), sanitize candidates, then precision-rerank to `top_k=3` using `lexical` (minimum sliding-window proximity), `ollama` pointwise LLM scoring, or HuggingFace `cross-encoder`. | `src/production_rag/rerank.py` |
| **2. 4-Metric RAGAS Evaluation** | Benchmark **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**, **Hit@1**, and **MRR** comparing Stage-1 Baseline vs Stage-2 Reranked. Faithfulness and Relevancy are lexical proxies (token overlap) by default; `--llm-judge` scores them with an Ollama model. | `src/production_rag/evaluator.py` |
| **3. Observability & Span Tracing** | Measure exact per-stage latency (`guardrail_input`, `retrieve_stage1`, `guardrail_context`, `rerank_stage2`, `generate`, `guardrail_output`) with nearest-rank `p50/p95` summaries and optional Langfuse ingestion. | `src/production_rag/tracing.py` |
| **4. Defense-in-Depth Guardrails** | Fail-closed direct prompt-injection block, PII/secret redaction (`sk-proj-*`, `pk-lf-*`, `sk-lf-*`, SSN, Vietnamese ID numbers, 16-digit and Amex cards) before tracing, **indirect prompt-injection stripping** tested against `data/docs/vendor_memo.md`, and fail-closed grounded citations. | `src/production_rag/guardrails.py` |

---

## 2. Quick Start (5 Seconds Offline — English & Vietnamese)

```bash
make setup
cp .env.example .env
make demo      # English Helios BioLabs corpus (data/docs)
make demo-vi   # Vietnamese Enterprise/Legal SOP corpus (data/docs_vi)
```

---

## 3. Running Live with Ollama, OpenAI, or Langfuse

### Option A — Local Ollama (16 GB Apple Silicon)
```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
# For Vietnamese / multilingual corpora, pull bge-m3 (1.2 GB):
ollama pull bge-m3
```

Update `.env`:
```dotenv
RAG_PROVIDER=ollama
RAG_RERANKER=lexical
RAG_CHAT_MODEL=qwen2.5:3b
RAG_EMBED_MODEL=nomic-embed-text   # use bge-m3 for Vietnamese (RAG_DOCS_DIR=data/docs_vi)
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

Then run live labs:
```bash
make ingest
.venv/bin/python -m production_rag ask "What is the TRIAL-HB-402 oral dosage and Week 24 endpoint?"
.venv/bin/python -m production_rag ask "When does COURIER-MED-7 depart?"
.venv/bin/python -m production_rag compare-rerank --reranker lexical --llm-judge
make traces

# Vietnamese live RAG benchmark with bge-m3 + qwen2.5:3b:
RAG_PROVIDER=ollama RAG_DOCS_DIR=data/docs_vi RAG_EMBED_MODEL=bge-m3 .venv/bin/python -m production_rag ingest
RAG_PROVIDER=ollama RAG_DOCS_DIR=data/docs_vi RAG_EMBED_MODEL=bge-m3 .venv/bin/python -m production_rag compare-rerank --eval-file data/eval_set_vi.json --reranker lexical --llm-judge
```

*(Optional HuggingFace Cross-Encoder: `.venv/bin/pip install -e ".[rerank]"` then pass `--reranker cross-encoder`. The default `ms-marco-MiniLM-L-6-v2` mainly targets English; for Vietnamese set `RAG_CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3`. For Ollama pointwise LLM reranking, pass `--reranker ollama`; it uses `RAG_RERANK_MODEL`, by default the chat model, or `qwen2.5:3b` when `RAG_PROVIDER=openai`. If any candidate cannot be scored, all candidates keep their stage-1 order, a warning is logged, and the result is labelled `stage1 (ollama rerank failed)`.)*

### Option B — OpenAI (auto-defaults to `gpt-4o-mini` + `text-embedding-3-small`)
```dotenv
RAG_PROVIDER=openai
OPENAI_API_KEY=sk-proj-...
# Optional overrides:
# RAG_CHAT_MODEL=gpt-4o-mini
# RAG_EMBED_MODEL=text-embedding-3-small
```

### Option C — Optional Langfuse Export
```dotenv
LANGFUSE_HOST=http://127.0.0.1:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

---

## 4. Testing & Security Practices

```bash
make test
```

* Zero `pickle`: hybrid dense + BM25 index is persisted as atomic UTF-8 JSON (`.index/hybrid_index.json`), validating provider, model and `RAG_DOCS_DIR` on load. The index holds one corpus at a time, so run `make ingest` again after `make demo-vi` or after changing `RAG_DOCS_DIR`. **Indexes built by earlier versions must also be rebuilt.**
* Chunk IDs come from the relative path (`eu/Refund Policy.md` → `[eu/refund-policy#1]`), cleaned so that they are unique and can always be cited.
* Strict path-containment, hidden-target, disallowed-extension, broken-symlink, and circular-symlink guards when loading `data/docs/`.
* Full-query PII/secret masking runs *before* slicing `query_preview` in JSONL traces and Langfuse payloads; secrets remain blank in `.env.example`, excluded from `repr(Settings)`, and masked in provider errors and outputs.
* BM25 indexes unigrams **and** bigrams, so Vietnamese compounds such as "bảo hiểm" match as a unit.
* `RAG_TEMPERATURE` (default `0.1`) controls answer generation; the LLM judge and Ollama reranker always run at `0`.
* The prompt lists the chunk IDs the model may cite and asks for `NOT_FOUND` when the context has no answer; that reply, and any reply without a valid citation or without content, becomes a refusal. IDs that differ only in letter case are accepted.
* **Metric limits:** without `--llm-judge`, Faithfulness and Relevancy only measure shared tokens. "Must not be reported" scores as faithful to "must be reported". The judge needs `RAG_PROVIDER=ollama`; if it fails, the lexical score is used and a warning is logged.
* Offline mode (`RAG_PROVIDER=fake`) quotes the top chunk, and refuses when the retrieved chunks cover less than 45% of the question's key terms. That threshold is tuned on the two bundled corpora only.
* **Guardrail limits:** injection and PII checks are regex-based. They ignore case, Vietnamese diacritics and zero-width characters, and the injection check also ignores Markdown emphasis, but paraphrases, other languages and encoded payloads can still get through, and a document line that merely quotes an attack phrase is dropped. Phone numbers, emails and other card lengths are not masked. Documents are masked when retrieved, not when indexed, so the index file and the embedding provider receive the original text. Add a dedicated classifier and PII detector before real use.

---

## 5. Series Navigation

* **Full Master Roadmap & Comparison Hub:** [rag-mastery-roadmap](https://github.com/AJackTi/rag-mastery-roadmap)

## License

[MIT](LICENSE)
