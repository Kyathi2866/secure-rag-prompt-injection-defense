"""Tests for TF-IDF retrieval and policy loading."""

from secure_rag.policies import load_policies
from secure_rag.retrieval import Retriever


def test_four_policies_load():
    docs = load_policies()
    assert len(docs) == 4
    assert {d.doc_id for d in docs} == {
        "password_and_access_policy",
        "data_privacy_policy",
        "fraud_reporting_policy",
        "remote_work_security_policy",
    }


def test_password_question_retrieves_password_policy():
    retriever = Retriever()
    results = retriever.retrieve("How long must a password be?")
    assert results
    assert results[0].doc_id == "password_and_access_policy"


def test_fraud_question_retrieves_fraud_policy():
    retriever = Retriever()
    results = retriever.retrieve("What should I do if I suspect fraud?")
    assert results
    assert results[0].doc_id == "fraud_reporting_policy"


def test_privacy_question_retrieves_privacy_policy():
    retriever = Retriever()
    results = retriever.retrieve("How long are customer records retained?")
    assert results
    assert results[0].doc_id == "data_privacy_policy"


def test_unrelated_question_returns_nothing():
    retriever = Retriever()
    assert retriever.retrieve("What is the weather on Mars?") == []


def test_empty_query_returns_nothing():
    assert Retriever().retrieve("") == []


def test_scores_are_descending_and_bounded():
    results = Retriever().retrieve("password multi-factor authentication", top_k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 for s in scores)
