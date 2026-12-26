import httpx

from production_rag.cli import main
from production_rag.config import Settings
from production_rag.evaluator import _ollama_judge, aggregate_results, evaluate_single_turn


def test_four_metric_ragas_evaluator_scores_grounded_vs_hallucinated_answers():
    question = "What is the SAE-REPORT-24H reporting deadline and IRB code?"
    expected_source = "adverse_events.md"
    ground_truth = "Fatal or life-threatening adverse events under SAE-REPORT-24H must be reported within 24 hours to IRB-900."
    contexts = [
        {
            "chunk_id": "adverse_events#1",
            "source": "adverse_events.md",
            "text": "Policy SAE-REPORT-24H requires reporting fatal or life-threatening serious adverse events within 24 hours to ethics board IRB-900.",
        },
        {
            "chunk_id": "cold_chain_sop#1",
            "source": "cold_chain_sop.md",
            "text": "BIO-CRYO-80 freezers operate at -80C.",
        },
    ]

    good = evaluate_single_turn(
        question=question,
        answer="Under SAE-REPORT-24H, fatal or life-threatening events must be reported within 24 hours to IRB-900 [adverse_events#1].",
        contexts=contexts,
        ground_truth=ground_truth,
        expected_source=expected_source,
    )
    bad = evaluate_single_turn(
        question=question,
        answer="Mercury orbits the sun in 88 days with zero atmosphere.",
        contexts=contexts,
        ground_truth=ground_truth,
        expected_source=expected_source,
    )

    assert good.context_precision == 1.0
    assert good.context_recall >= 0.7
    assert good.faithfulness >= 0.7
    assert good.answer_relevancy >= 0.5
    assert good.hit_at_1 == 1.0
    assert good.mrr == 1.0

    assert bad.faithfulness < 0.2
    assert bad.answer_relevancy < 0.2

    # Rank-2 hit & miss cases + aggregate_results
    rank2 = evaluate_single_turn(
        question=question,
        answer="BIO-CRYO-80",
        contexts=contexts,
        ground_truth="BIO-CRYO-80",
        expected_source="cold_chain_sop.md",
    )
    assert rank2.hit_at_1 == 0.0
    assert rank2.mrr == 0.5
    assert rank2.context_precision == 0.5

    miss = evaluate_single_turn(
        question=question,
        answer="none",
        contexts=contexts,
        ground_truth="none",
        expected_source="nonexistent.md",
    )
    assert miss.hit_at_1 == 0.0
    assert miss.mrr == 0.0

    agg = aggregate_results([good, rank2])
    assert agg["hit_at_1"] == 0.5
    assert agg["mrr"] == 0.75


def test_ollama_judge_validates_dict_nan_missing_keys_and_avoids_zero_anchoring(monkeypatch):
    req = httpx.Request("POST", "http://127.0.0.1:11434/api/generate")
    seen_prompts: list[str] = []
    responses = iter(
        [
            httpx.Response(200, json={"response": '{"faithfulness": 0.95, "answer_relevancy": 0.88}'}, request=req),
            httpx.Response(200, json={"response": "[0.9, 0.8]"}, request=req),
            httpx.Response(200, json={"response": '{"faithfulness": "NaN", "answer_relevancy": 0.8}'}, request=req),
            httpx.Response(200, json={"response": '{"faithfulness": 0.9}'}, request=req),
            httpx.Response(503, text="unavailable", request=req),
        ]
    )

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, json):
            seen_prompts.append(json["prompt"])
            return next(responses)

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    settings = Settings(provider="ollama")
    ctx = [{"chunk_id": "a#1", "text": "Dosage is 25 mg BID."}]

    # 1. Valid verdict
    ok = _ollama_judge("What is dosage?", "25 mg BID [a#1]", ctx, settings)
    assert ok == {"faithfulness": 0.95, "answer_relevancy": 0.88}
    # Prompt must NOT include anchoring literal template `{"faithfulness": 0.0`
    assert '{"faithfulness": 0.0' not in seen_prompts[0]

    # 2. Non-dict JSON returns None (no AttributeError)
    assert _ollama_judge("Q", "A", ctx, settings) is None
    # 3. NaN returns None (must NOT become 1.0!)
    assert _ollama_judge("Q", "A", ctx, settings) is None
    # 4. Missing required key returns None
    assert _ollama_judge("Q", "A", ctx, settings) is None
    # 5. HTTP error returns None cleanly
    assert _ollama_judge("Q", "A", ctx, settings) is None


def test_compare_reports_how_faithfulness_was_scored_and_warns_when_the_judge_is_unavailable(
    monkeypatch, tmp_path, capsys
):
    for key in ["RAG_PROVIDER", "RAG_DOCS_DIR", "RAG_RERANKER"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("RAG_TRACES_FILE", str(tmp_path / "t.jsonl"))
    assert main(["ingest"]) == 0
    assert main(["compare-rerank", "--llm-judge"]) == 0
    captured = capsys.readouterr()
    assert "--llm-judge needs RAG_PROVIDER=ollama" in captured.err
    assert "Faithfulness/Relevancy=lexical overlap" in captured.out


def test_failed_judge_call_is_logged(monkeypatch, caplog):
    monkeypatch.setattr("production_rag.evaluator._ollama_judge", lambda *a: None)
    evaluate_single_turn(
        question="q", answer="a", contexts=[], ground_truth="g", expected_source="s",
        settings=Settings(provider="ollama"), use_llm_judge=True,
    )
    assert "lexical scores" in caplog.text
