"""Offline TF-IDF retrieval over the sample policy documents."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .policies import PolicyDocument, load_policies

MIN_SCORE = 0.05


@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    score: float
    text: str


class Retriever:
    """TF-IDF retriever; built once from the policy corpus."""

    def __init__(self, docs: list[PolicyDocument] | None = None):
        self.docs = docs if docs is not None else load_policies()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d.text for d in self.docs])

    def retrieve(self, query: str, top_k: int = 2) -> list[RetrievedDoc]:
        """Return up to ``top_k`` documents with cosine similarity >= MIN_SCORE."""
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        results: list[RetrievedDoc] = []
        for i in ranked[:top_k]:
            if scores[i] >= MIN_SCORE:
                doc = self.docs[i]
                results.append(
                    RetrievedDoc(doc_id=doc.doc_id, title=doc.title,
                                 score=round(float(scores[i]), 3), text=doc.text)
                )
        return results
