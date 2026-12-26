from production_rag.evaluator import evaluate_single_turn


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

    assert bad.faithfulness < 0.2
    assert bad.answer_relevancy < 0.2
