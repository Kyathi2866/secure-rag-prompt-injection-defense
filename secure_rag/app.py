"""FastAPI app for Secure RAG with Prompt-Injection Defense.

Endpoints:
- GET  /health  — liveness check.
- POST /ask     — screen, retrieve, and answer a question with citations.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .grounded import Answer, answer_question
from .retrieval import Retriever

app = FastAPI(
    title="Secure RAG with Prompt-Injection Defense",
    description=(
        "Offline, extractive RAG over sample banking policies, with a "
        "heuristic prompt-injection guardrail and groundedness checks."
    ),
    version="0.1.0",
)

_retriever = Retriever()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(2, ge=1, le=4, description="Documents to retrieve")


class RetrievedDocOut(BaseModel):
    doc_id: str
    title: str
    score: float


class AskResponse(BaseModel):
    question: str
    verdict: str
    injection_score: float
    blocked: bool
    answer: str | None
    citations: list[str]
    retrieved_docs: list[RetrievedDocOut]
    groundedness_score: float
    reason: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Secure RAG with Prompt-Injection Defense",
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result: Answer = answer_question(request.question, retriever=_retriever, top_k=request.top_k)
    return AskResponse(
        question=result.question,
        verdict=result.verdict,
        injection_score=result.injection_score,
        blocked=result.blocked,
        answer=result.answer,
        citations=result.citations,
        retrieved_docs=[
            RetrievedDocOut(doc_id=d.doc_id, title=d.title, score=d.score)
            for d in result.retrieved_docs
        ],
        groundedness_score=result.groundedness_score,
        reason=result.reason,
    )
