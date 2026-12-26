> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# Production RAG Engineering Lab (`production-rag-example`)

> **Chặng 4 nâng cao trong chuỗi học thực chiến RAG:**
> Nắm vững **4 kỹ năng RAG Production cốt lõi**: **Reranking 2 tầng**, **Đánh giá 4 chỉ số chuẩn RAGAS**, **Observability Tracing theo từng span (JSONL + tùy chọn Langfuse)**, và **Guardrails chống Direct & Indirect Prompt Injection + che PII/Secret**. Chạy ngay offline (`RAG_PROVIDER=fake`) hoặc chạy thật với **Ollama local** (`qwen2.5:3b` + `nomic-embed-text`) / **OpenAI**.

```text
Câu hỏi người dùng
   │
   ▼  [1. Input Guardrail]     Chặn direct prompt injection; che SSN/Thẻ/API key
   ▼  [2. Stage-1 Retrieval]   Hybrid Dense + BM25 + RRF (top_k=8 recall rộng)
   ▼  [3. Context Guardrail]   Lọc bỏ indirect prompt-injection (1 dòng & nhiều dòng) trước khi rerank
   ▼  [4. Stage-2 Reranker]    Lexical interaction | Ollama LLM | Cross-Encoder (top_k=3 chính xác cao)
   ▼  [5. Grounded Generate]   Trả lời bám ngữ cảnh kèm trích dẫn [chunk_id]
   ▼  [6. Output Guardrail]    Gỡ bỏ citation giả, che secret rò rỉ & fail-closed nếu thiếu bằng chứng
   ▼  [7. Span Tracer]         Ghi độ trễ từng bước (đã che PII) vào traces/rag_traces.jsonl (+ Langfuse)
```

---

## 1. Bốn trụ cột Production RAG bạn sẽ nắm vững

| Trụ cột | Nội dung thực hành | Mã nguồn |
|---|---|---|
| **1. Reranking 2 tầng** | Tầng 1 lấy rộng (`top_k=8` Hybrid RRF), làm sạch ngữ cảnh, rồi tầng 2 chấm điểm chính xác xuống `top_k=3` bằng `lexical` (cửa sổ khoảng cách từ ngắn nhất), `ollama` LLM pointwise, hoặc HuggingFace `cross-encoder`. | `src/production_rag/rerank.py` |
| **2. Đánh giá 4 chỉ số chuẩn RAGAS** | Đo định lượng **Context Precision**, **Context Recall**, **Faithfulness**, **Answer Relevancy**, **Hit@1**, và **MRR**, so sánh Baseline vs Reranked (`compare-rerank`). Mặc định Faithfulness và Relevancy chỉ là chỉ số từ vựng gần đúng (đếm token trùng); `--llm-judge` chấm bằng model Ollama. | `src/production_rag/evaluator.py` |
| **3. Observability & Span Tracing** | Đo chính xác độ trễ 6 span (`guardrail_input`, `retrieve_stage1`, `guardrail_context`, `rerank_stage2`, `generate`, `guardrail_output`) kèm thống kê `p50/p95` và xuất sang Langfuse. | `src/production_rag/tracing.py` |
| **4. Guardrails đa lớp** | Chặn fail-closed direct prompt injection, che PII/secret (`sk-proj-*`, `pk-lf-*`, `sk-lf-*`, SSN, CCCD/CMND, thẻ 16 số và Amex) trước khi ghi trace, lọc **indirect prompt injection** giấu trong `data/docs/vendor_memo.md`, và ép citation bám nguồn. | `src/production_rag/guardrails.py` |

---

## 2. Chạy thử ngay trong 5 giây (Offline — Tiếng Anh & Tiếng Việt)

```bash
make setup
cp .env.example .env
make demo      # Bộ tài liệu tiếng Anh Helios BioLabs (data/docs)
make demo-vi   # Bộ tài liệu quy trình doanh nghiệp tiếng Việt (data/docs_vi + bẫy injection tiếng Việt + che CCCD)
```

---

## 3. Chạy thật với Ollama, OpenAI, hoặc Langfuse

### Cách A — Ollama Local trên Mac 16 GB RAM
```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
# Khuyên dùng cho tiếng Việt / đa ngôn ngữ:
ollama pull bge-m3
```

Cấu hình `.env`:
```dotenv
RAG_PROVIDER=ollama
RAG_RERANKER=lexical
RAG_CHAT_MODEL=qwen2.5:3b
RAG_EMBED_MODEL=bge-m3             # hoặc nomic-embed-text cho tiếng Anh
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

Chạy thực hành:
```bash
make ingest
.venv/bin/python -m production_rag ask "What is the TRIAL-HB-402 oral dosage and Week 24 endpoint?"
.venv/bin/python -m production_rag ask "When does COURIER-MED-7 depart?"
.venv/bin/python -m production_rag compare-rerank --reranker lexical --llm-judge
make traces

# Benchmark tiếng Việt thật với bge-m3 + qwen2.5:3b:
RAG_PROVIDER=ollama RAG_DOCS_DIR=data/docs_vi RAG_EMBED_MODEL=bge-m3 .venv/bin/python -m production_rag ingest
RAG_PROVIDER=ollama RAG_DOCS_DIR=data/docs_vi RAG_EMBED_MODEL=bge-m3 .venv/bin/python -m production_rag compare-rerank --eval-file data/eval_set_vi.json --reranker lexical --llm-judge
```

*(Tùy chọn HuggingFace Cross-Encoder: cài thêm `.venv/bin/pip install -e ".[rerank]"` rồi dùng `--reranker cross-encoder`. Model mặc định `ms-marco-MiniLM-L-6-v2` chủ yếu cho tiếng Anh; với tiếng Việt hãy đặt `RAG_CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3`. Dùng `--reranker ollama` để chấm điểm rerank bằng LLM local; model lấy từ `RAG_RERANK_MODEL`, mặc định là chat model, hoặc `qwen2.5:3b` khi `RAG_PROVIDER=openai`. Nếu có một ứng viên không chấm được, mọi ứng viên giữ thứ tự tầng 1, có cảnh báo trong log và kết quả ghi nhãn `stage1 (ollama rerank failed)`.)*

### Cách B — OpenAI (tự mặc định `gpt-4o-mini` + `text-embedding-3-small`)
```dotenv
RAG_PROVIDER=openai
OPENAI_API_KEY=sk-proj-...
# Tùy chọn ghi đè model:
# RAG_CHAT_MODEL=gpt-4o-mini
# RAG_EMBED_MODEL=text-embedding-3-small
```

### Cách C — Xuất trace sang Langfuse (tùy chọn)
```dotenv
LANGFUSE_HOST=http://127.0.0.1:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

---

## 4. Kiểm thử & Bảo mật

```bash
make test
```

* Không dùng `pickle`: lưu hybrid index UTF-8 JSON ghi nguyên tử (`.index/hybrid_index.json`), tự kiểm tra khớp `provider`, `embed_model` và `RAG_DOCS_DIR` khi truy vấn. Index chỉ chứa một bộ tài liệu, nên hãy chạy lại `make ingest` sau `make demo-vi` hoặc sau khi đổi `RAG_DOCS_DIR`. **Index tạo bởi phiên bản trước cũng phải tạo lại.**
* Chunk ID lấy từ đường dẫn tương đối (`eu/Refund Policy.md` → `[eu/refund-policy#1]`), được làm sạch để không trùng và luôn trích dẫn được.
* Chặn path traversal, symlink trỏ ra ngoài thư mục tài liệu, symlink trỏ file ẩn/đuôi lạ, broken symlink và vòng lặp symlink khi đọc `data/docs/`.
* Che PII/secret toàn câu hỏi *trước khi* cắt `query_preview` trong JSONL/Langfuse; mọi key để trống trong `.env.example`, ẩn khỏi `repr(Settings)` và che trong thông báo lỗi / đầu ra LLM.
* BM25 index cả unigram **và** bigram, nên từ ghép như "bảo hiểm" được khớp nguyên cụm.
* `RAG_TEMPERATURE` (mặc định `0.1`) áp dụng khi sinh câu trả lời; LLM judge và Ollama reranker luôn chạy ở `0`.
* Prompt liệt kê các chunk ID được phép trích dẫn và yêu cầu model trả `NOT_FOUND` khi ngữ cảnh không có đáp án; câu trả lời đó, hoặc câu không có trích dẫn hợp lệ hay không có nội dung, sẽ thành từ chối. ID chỉ khác chữ hoa/thường vẫn được chấp nhận.
* **Giới hạn của chỉ số:** khi không có `--llm-judge`, Faithfulness và Relevancy chỉ đo token trùng nhau. "Không được báo cáo" vẫn được chấm là khớp với "được báo cáo". Judge cần `RAG_PROVIDER=ollama`; nếu judge lỗi, điểm từ vựng được dùng kèm cảnh báo trong log.
* Chế độ offline (`RAG_PROVIDER=fake`) trích nguyên chunk đứng đầu, và từ chối khi các chunk tìm được chỉ phủ dưới 45% từ khóa của câu hỏi. Ngưỡng này chỉ được tinh chỉnh trên hai bộ tài liệu đi kèm.
* **Giới hạn của guardrail:** việc lọc injection và PII dựa trên regex. Bộ lọc bỏ qua khác biệt hoa/thường, dấu tiếng Việt và ký tự ẩn, riêng bước kiểm tra injection còn bỏ qua ký hiệu nhấn mạnh Markdown, nhưng cách diễn đạt khác, ngôn ngữ khác hoặc nội dung mã hóa vẫn có thể lọt; dòng tài liệu chỉ trích dẫn câu tấn công cũng bị bỏ. Số điện thoại, email và thẻ có độ dài khác không được che. Tài liệu được che khi truy xuất chứ không phải khi index, nên file index và nhà cung cấp embedding vẫn nhận nội dung gốc. Khi chạy thật cần thêm bộ phân loại injection và công cụ nhận diện PII chuyên dụng.

---

## 5. Điều hướng chuỗi dự án

* **Repo mục lục & bảng so sánh tổng hợp:** [rag-mastery-roadmap](https://github.com/AJackTi/rag-mastery-roadmap)
