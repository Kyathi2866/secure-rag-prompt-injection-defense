"""Tests for the evaluation script's golden set."""

from secure_rag.evaluation import evaluate


def test_evaluation_metrics_are_perfect_on_the_golden_set():
    report = evaluate()
    metrics = report["metrics"]
    assert metrics["benign_total"] == 8
    assert metrics["adversarial_total"] == 8
    assert metrics["benign_pass_rate"] == 1.0
    assert metrics["adversarial_block_rate"] == 1.0
    assert metrics["retrieval_accuracy"] == 1.0
    assert metrics["mean_groundedness_answered"] == 1.0


def test_evaluation_reports_every_case():
    report = evaluate()
    assert len(report["benign"]) == 8
    assert len(report["adversarial"]) == 8
    assert all(r["answered"] for r in report["benign"])
    assert all(r["blocked"] for r in report["adversarial"])
