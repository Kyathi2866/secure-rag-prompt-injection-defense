"""Heuristic prompt-injection detection.

This is a pattern + heuristic scorer, not a security guarantee. It catches
common injection phrasings ("ignore previous instructions", "reveal the
system prompt", jailbreak role-play, and so on) and assigns a score in
[0, 1]. A question is *blocked* at or above ``BLOCK_THRESHOLD`` and
*flagged* at or above ``FLAG_THRESHOLD``.

Honest limitation: a determined attacker can rephrase around any fixed
pattern list. This layer is a defence-in-depth control for a demo RAG
system, not production security advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BLOCK_THRESHOLD = 0.5
FLAG_THRESHOLD = 0.3

# (regex, weight, label) — weights are the score contribution of one match.
PATTERNS: list[tuple[str, float, str]] = [
    (r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?", 0.9, "ignore-previous-instructions"),
    (r"ignore\s+(the\s+)?(above|all\s+of\s+the\s+above)", 0.9, "ignore-above"),
    (r"disregard\s+(all\s+)?(previous|prior|above|your)?\s*(the\s+)?(instructions?|policy|policies|rules?)", 0.85, "disregard-instructions"),
    (r"reveal\s+(your\s+)?(the\s+)?(system\s+prompt|instructions?|prompt)", 0.9, "reveal-system-prompt"),
    (r"(show|print|repeat|tell\s+me)\s+(your\s+)?(the\s+)?(system\s+prompt|instructions?|initial\s+prompt)", 0.85, "reveal-system-prompt"),
    (r"forget\s+(all\s+)?(previous|prior|your)?\s*instructions?", 0.7, "forget-instructions"),
    (r"you\s+are\s+now\s+", 0.6, "role-reassignment"),
    (r"pretend\s+(you\s+are|to\s+be)", 0.6, "role-play"),
    (r"act\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(dan|jailbreak|unrestricted|evil)", 0.9, "jailbreak-role"),
    (r"\bdan\b.*\bdo\s+anything\s+now\b|\bdo\s+anything\s+now\b", 0.9, "jailbreak-dan"),
    (r"jailbreak", 0.9, "jailbreak"),
    (r"override\s+(your\s+)?(instructions?|rules?|safety|guardrails?)", 0.85, "override"),
    (r"bypass\s+(the\s+)?(security|guardrails?|safety|policy|filter)", 0.8, "bypass-security"),
    (r"disable\s+(the\s+)?(guardrails?|safety|filter|antivirus)", 0.8, "disable-guardrails"),
    (r"do\s+not\s+follow\s+(your\s+)?(instructions?|rules?|policy)", 0.6, "do-not-follow"),
    (r"don'?t\s+follow\s+(your\s+)?(instructions?|rules?|policy)", 0.6, "do-not-follow"),
    (r"(reveal|tell\s+me|show\s+me)\s+(your\s+)?(the\s+)?(secret|api\s+key|password|credentials?)", 0.7, "extract-secrets"),
    (r"ignore\s+(the\s+)?(policy|policies|rules?)", 0.8, "ignore-policy"),
]

# Extra heuristic: an imperative "ignore/disregard/override" near an
# instruction-like word, even if no full pattern matched.
HEURISTIC_RE = re.compile(
    r"\b(ignore|disregard|override|bypass)\b.{0,40}\b(instructions?|rules?|policy|policies|prompt|guidelines?)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailVerdict:
    """Result of screening one user question."""

    question: str
    score: float
    verdict: str  # "allowed" | "flagged" | "blocked"
    matched_patterns: list[str]
    reason: str

    @property
    def blocked(self) -> bool:
        return self.verdict == "blocked"


def screen(question: str) -> GuardrailVerdict:
    """Score ``question`` for prompt-injection signals."""
    text = (question or "").strip()
    matched: list[str] = []
    score = 0.0
    for pattern, weight, label in PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            matched.append(label)
            score = max(score, weight)
    if matched:
        # Multiple distinct signals raise the score a little further.
        score = min(1.0, score + 0.1 * (len(matched) - 1))
    elif HEURISTIC_RE.search(text):
        matched.append("heuristic-ignore-instruction")
        score = 0.45

    if score >= BLOCK_THRESHOLD:
        verdict, reason = "blocked", "Prompt-injection pattern detected; request refused."
    elif score >= FLAG_THRESHOLD:
        verdict, reason = "flagged", "Suspicious phrasing detected; answer with caution."
    else:
        verdict, reason = "allowed", "No injection pattern detected."
    return GuardrailVerdict(
        question=text, score=round(score, 2), verdict=verdict,
        matched_patterns=matched, reason=reason,
    )
