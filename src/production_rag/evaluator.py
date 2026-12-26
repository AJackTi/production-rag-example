"""RAGAS-style 4-metric RAG evaluation: Context Precision, Context Recall, Faithfulness, Relevancy."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from production_rag.config import Settings

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_CITE_STRIP_RE = re.compile(r"\[[a-zA-Z0-9_.-]+#\d+\]")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "who", "how", "why", "can", "does", "did", "have",
        "has", "had", "not", "but", "you", "your", "our", "all", "any", "into",
        "is", "of", "in", "on", "to", "at", "by", "an", "be", "or", "it", "as",
        "must", "under", "which", "based", "provided", "context", "answer",
    }
)


def _content_tokens(text: str) -> set[str]:
    cleaned = _CITE_STRIP_RE.sub("", text)
    return {
        t.lower()
        for t in _TOKEN_RE.findall(cleaned)
        if len(t) >= 2 and t.lower() not in _STOPWORDS
    }


@dataclass(frozen=True)
class TurnEvalResult:
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    hit_at_1: float
    mrr: float


def evaluate_single_turn(
    *,
    question: str,
    answer: str,
    contexts: list[dict[str, Any]],
    ground_truth: str,
    expected_source: str,
    settings: Settings | None = None,
    use_llm_judge: bool = False,
) -> TurnEvalResult:
    """Compute RAGAS-style 4 metrics + Hit@1/MRR deterministically (with optional LLM judge)."""
    # 1. Context Precision (Average Precision of expected_source across retrieved ranks)
    rel_flags = [1 if str(c.get("source") or "") == expected_source else 0 for c in contexts]
    precisions: list[float] = []
    hits_so_far = 0
    first_rank: int | None = None
    for rank, is_rel in enumerate(rel_flags, start=1):
        if is_rel:
            hits_so_far += 1
            if first_rank is None:
                first_rank = rank
            precisions.append(hits_so_far / rank)
    context_precision = (sum(precisions) / len(precisions)) if precisions else 0.0
    hit_at_1 = 1.0 if (rel_flags and rel_flags[0] == 1) else 0.0
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0

    # 2. Context Recall (coverage of ground_truth facts by retrieved context text)
    gt_toks = _content_tokens(ground_truth)
    ctx_toks = _content_tokens(" ".join(str(c.get("text") or "") for c in contexts))
    context_recall = (len(gt_toks & ctx_toks) / len(gt_toks)) if gt_toks else 0.0

    # 3. Faithfulness (fraction of answer tokens supported by retrieved context)
    ans_toks = _content_tokens(answer)
    faithfulness = (len(ans_toks & ctx_toks) / len(ans_toks)) if ans_toks else 0.0

    # 4. Answer Relevancy (alignment of answer with question + ground truth intent)
    q_toks = _content_tokens(question)
    intent_toks = q_toks | gt_toks
    answer_relevancy = (len(ans_toks & intent_toks) / max(1, len(q_toks))) if ans_toks else 0.0
    answer_relevancy = min(1.0, answer_relevancy)

    # Optional real LLM-as-a-Judge refinement for Faithfulness & Answer Relevancy when Ollama/OpenAI active
    if use_llm_judge and settings is not None and settings.provider == "ollama":
        verdict = _ollama_judge(question, answer, contexts, settings)
        if verdict is not None:
            faithfulness = verdict["faithfulness"]
            answer_relevancy = verdict["answer_relevancy"]

    return TurnEvalResult(
        context_precision=round(context_precision, 4),
        context_recall=round(context_recall, 4),
        faithfulness=round(faithfulness, 4),
        answer_relevancy=round(answer_relevancy, 4),
        hit_at_1=round(hit_at_1, 4),
        mrr=round(mrr, 4),
    )


def _ollama_judge(
    question: str,
    answer: str,
    contexts: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, float] | None:
    ctx_text = "\n".join(str(c.get("text") or "")[:400] for c in contexts[:3])
    prompt = (
        "Score the RAG answer on two metrics between 0.0 and 1.0:\n"
        "- faithfulness: are all factual claims supported strictly by Context?\n"
        "- answer_relevancy: does the answer directly address Question?\n"
        'Return JSON ONLY: {"faithfulness": 0.0, "answer_relevancy": 0.0}\n\n'
        f"Question: {question}\nContext:\n{ctx_text}\n\nAnswer: {answer}"
    )
    try:
        with httpx.Client(base_url=settings.ollama_base_url, timeout=settings.timeout_seconds) as client:
            resp = client.post(
                "/api/generate",
                json={"model": settings.chat_model, "prompt": prompt, "stream": False, "format": "json"},
            )
            resp.raise_for_status()
            parsed = json.loads(resp.json().get("response", "{}"))
            f_val = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
            r_val = max(0.0, min(1.0, float(parsed.get("answer_relevancy", 0.0))))
            return {"faithfulness": f_val, "answer_relevancy": r_val}
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def aggregate_results(items: list[TurnEvalResult]) -> dict[str, float]:
    n = max(1, len(items))
    return {
        "context_precision": round(sum(x.context_precision for x in items) / n, 4),
        "context_recall": round(sum(x.context_recall for x in items) / n, 4),
        "faithfulness": round(sum(x.faithfulness for x in items) / n, 4),
        "answer_relevancy": round(sum(x.answer_relevancy for x in items) / n, 4),
        "hit_at_1": round(sum(x.hit_at_1 for x in items) / n, 4),
        "mrr": round(sum(x.mrr for x in items) / n, 4),
    }
