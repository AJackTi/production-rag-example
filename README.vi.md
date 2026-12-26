> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# Production RAG Engineering Lab (`production-rag-example`)

> **Chặng 4 nâng cao trong chuỗi học thực chiến RAG:**
> Nắm vững **4 kỹ năng RAG Production cốt lõi**: **Reranking 2 tầng**, **Đánh giá 4 chỉ số chuẩn RAGAS**, **Observability Tracing theo từng span (JSONL + tùy chọn Langfuse)**, và **Guardrails chống Direct & Indirect Prompt Injection + che PII/Secret**. Chạy ngay offline (`RAG_PROVIDER=fake`) hoặc chạy thật với **Ollama local** (`qwen2.5:3b` + `nomic-embed-text`) / **OpenAI**.

```text
Câu hỏi người dùng
   │
   ▼  [1. Input Guardrail]     Chặn direct prompt injection; che SSN/Thẻ/API key
   ▼  [2. Stage-1 Retrieval]   Hybrid Dense + BM25 + RRF (top_k=8 recall rộng)
   ▼  [3. Stage-2 Reranker]    Lexical interaction | Ollama LLM | Cross-Encoder (top_k=3 chính xác cao)
   ▼  [4. Context Guardrail]   Lọc bỏ lệnh indirect prompt-injection ẩn trong tài liệu
   ▼  [5. Grounded Generate]   Trả lời bám ngữ cảnh kèm trích dẫn [chunk_id]
   ▼  [6. Output Guardrail]    Gỡ bỏ citation bịa đặt & che secret bị rò rỉ
   ▼  [7. Span Tracer]         Ghi độ trễ từng bước vào traces/rag_traces.jsonl (+ tùy chọn Langfuse)
```

---

## 1. Bốn trụ cột Production RAG bạn sẽ nắm vững

1. **Reranking 2 tầng (`src/production_rag/rerank.py`):** Tầng 1 lấy rộng (`top_k=8` Hybrid RRF), tầng 2 chấm điểm tương tác truy vấn–đoạn văn (`lexical`, `ollama` LLM pointwise, hoặc HuggingFace `cross-encoder`) để đẩy đoạn chính xác nhất lên Top-1.
2. **Đánh giá 4 chỉ số chuẩn RAGAS (`src/production_rag/evaluator.py`):** Đo định lượng **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**, **Hit@1**, và **MRR**, so sánh trực tiếp Baseline vs Reranked (`compare-rerank`, có cờ `--llm-judge`).
3. **Observability & Span Tracing (`src/production_rag/tracing.py`):** Đo chính xác độ trễ từng bước (`p50/p95`) lưu UTF-8 JSONL local và hỗ trợ đẩy sang Langfuse khi điền key trong `.env`.
4. **Guardrails đa lớp (`src/production_rag/guardrails.py`):** Chặn fail-closed direct prompt injection, che PII/API key, vô hiệu hóa **indirect prompt injection** giấu trong `data/docs/vendor_memo.md`, và lọc citation giả.

---

## 2. Chạy thử ngay trong 5 giây (Offline)

```bash
make setup
cp .env.example .env
make demo
```

---

## 3. Chạy thật với Ollama trên Mac 16 GB RAM

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Cấu hình `.env`:
```dotenv
RAG_PROVIDER=ollama
RAG_RERANKER=ollama
RAG_CHAT_MODEL=qwen2.5:3b
RAG_EMBED_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

Chạy thực hành:
```bash
make ingest
.venv/bin/python -m production_rag ask "What is the TRIAL-HB-402 oral dosage and Week 24 endpoint?"
.venv/bin/python -m production_rag ask "When does COURIER-MED-7 depart?"
.venv/bin/python -m production_rag compare-rerank --reranker ollama --llm-judge
make traces
```

---

## 4. Kiểm thử & Bảo mật

```bash
make test
```

* Không dùng `pickle` (lưu index UTF-8 JSON ghi nguyên tử `.index/hybrid_index.json`).
* Chặn path traversal & vòng lặp symlink; không lưu secret trong mã nguồn.

---

## 5. Điều hướng chuỗi dự án

* **Repo mục lục & bảng so sánh tổng hợp:** [rag-mastery-roadmap](https://github.com/AJackTi/rag-mastery-roadmap)
