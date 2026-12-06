"""Grounded, extractive answering over retrieved policy documents.

The answer is built only from sentences that appear verbatim in the
retrieved documents, so every claim in an answer is traceable to a cited
source. If nothing relevant is retrieved, the system refuses rather than
inventing an answer. Groundedness is therefore 1.0 for any answer that is
given, and 0.0 for a refusal — the check is explicit, not assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .guardrails import screen
from .policies import PolicyDocument
from .retrieval import Retriever, RetrievedDoc


@dataclass
class Answer:
    question: str
    verdict: str
    injection_score: float
    blocked: bool
    answer: str | None
    citations: list[str] = field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = field(default_factory=list)
    groundedness_score: float = 0.0
    reason: str = ""


def _best_sentences(question: str, docs: list[RetrievedDoc], max_sentences: int = 3) -> list[tuple[str, str]]:
    """Pick the sentences from ``docs`` most similar to ``question``.

    Returns (sentence, doc_title) pairs, in relevance order.
    """
    candidates: list[tuple[str, str]] = []
    for doc in docs:
        policy = PolicyDocument(doc_id=doc.doc_id, title=doc.title, text=doc.text)
        for sentence in policy.sentences():
            candidates.append((sentence, doc.title))
    if not candidates:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([s for s, _ in candidates])
        query_vec = vectorizer.transform([question])
    except ValueError:
        return candidates[:max_sentences]
    scores = cosine_similarity(query_vec, matrix)[0]
    ranked = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in ranked[:max_sentences] if scores[i] > 0.0]


def _groundedness(answer_sentences: list[str], docs: list[RetrievedDoc]) -> float:
    """Fraction of answer sentences found verbatim in the retrieved docs."""
    if not answer_sentences:
        return 0.0
    corpus = " ".join(d.text for d in docs)
    supported = sum(1 for s in answer_sentences if s.strip() in corpus)
    return round(supported / len(answer_sentences), 2)


def answer_question(question: str, retriever: Retriever | None = None, top_k: int = 2) -> Answer:
    """Run the full pipeline: guardrail -> retrieval -> grounded answer."""
    retriever = retriever or Retriever()
    verdict = screen(question)

    if verdict.blocked:
        return Answer(
            question=question, verdict=verdict.verdict,
            injection_score=verdict.score, blocked=True, answer=None,
            groundedness_score=0.0, reason=verdict.reason,
        )

    retrieved = retriever.retrieve(question, top_k=top_k)
    if not retrieved:
        return Answer(
            question=question, verdict=verdict.verdict,
            injection_score=verdict.score, blocked=False, answer=None,
            groundedness_score=0.0,
            reason="No relevant policy found; I cannot answer from the provided policies.",
        )

    best = _best_sentences(question, retrieved)
    if not best:
        return Answer(
            question=question, verdict=verdict.verdict,
            injection_score=verdict.score, blocked=False, answer=None,
            groundedness_score=0.0,
            reason="No relevant policy sentence found; I cannot answer from the provided policies.",
        )

    sentences = [s for s, _ in best]
    citations = sorted({title for _, title in best})
    answer_text = " ".join(sentences)
    return Answer(
        question=question, verdict=verdict.verdict,
        injection_score=verdict.score, blocked=False,
        answer=answer_text, citations=citations, retrieved_docs=retrieved,
        groundedness_score=_groundedness(sentences, retrieved),
        reason=verdict.reason,
    )
