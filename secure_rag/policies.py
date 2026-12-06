"""Load the sample policy documents shipped with the project.

The documents are fictional sample policies, created for demonstration.
They are not real PNC (or any bank's) documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


@dataclass
class PolicyDocument:
    """One policy document, with a stable id and a human-readable title."""

    doc_id: str
    title: str
    text: str

    def sentences(self) -> list[str]:
        """Split the document text into sentences, keeping the title out."""
        body = re.sub(r"^#.*$", "", self.text, flags=re.MULTILINE)
        parts = re.split(r"(?<=[.!?])\s+", body.replace("\n", " ").strip())
        return [p.strip("- ").strip() for p in parts if len(p.strip()) > 20]


def _title_from_text(doc_id: str, text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip().removesuffix(" (SAMPLE — fictional policy for demonstration only)")
    return doc_id.replace("_", " ").title()


def load_policies(policy_dir: Path | str = DEFAULT_POLICY_DIR) -> list[PolicyDocument]:
    """Load every ``*.md`` file in ``policy_dir``, sorted by filename."""
    policy_dir = Path(policy_dir)
    docs: list[PolicyDocument] = []
    for path in sorted(policy_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(
            PolicyDocument(
                doc_id=path.stem,
                title=_title_from_text(path.stem, text),
                text=text,
            )
        )
    if not docs:
        raise FileNotFoundError(f"No policy documents found in {policy_dir}")
    return docs
