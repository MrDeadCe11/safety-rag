"""Retrieve + answer.

Order of implementation:
1. retrieve() only — no LLM (PLAN.md step 5)
2. ask() — retrieve, build grounded prompt, call llm.chat, cite sources (step 6)

Refuse when context is insufficient or the question is site-specific and absent
from the corpus (see evals/questions.jsonl refuse-* entries).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from safety_rag.config import Settings


@dataclass
class Answer:
    question: str
    answer: str
    contexts: list[Any]  # replace Any with your document/chunk type


def retrieve(settings: Settings, question: str) -> list[Any]:
    """Return top-k chunks for the question."""
    raise NotImplementedError("See IMPLEMENTATION.md §5 / PLAN.md step 5")


def ask(settings: Settings, question: str) -> Answer:
    """Retrieve, prompt, generate grounded answer."""
    raise NotImplementedError("See IMPLEMENTATION.md §6 / PLAN.md step 6")
