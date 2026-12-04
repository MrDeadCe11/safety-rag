"""Chat LLM via the Qwen one-click OpenAI-compatible API.

Target: OPENAI_BASE_URL=http://127.0.0.1:8888/v1  key=local
Model id comes from Settings.llm_model (see one-click MODEL_ID).

Prove with a one-line ping (docs/PLAN.md step 2) before wiring RAG.
"""

from __future__ import annotations

from safety_rag.config import Settings

from openai import OpenAI


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def message_text(message: object) -> tuple[str, str]:
    """Visible answer, then the reasoning trace some local models return beside it."""
    content = getattr(message, "content", None)
    reasoning = getattr(message, "reasoning_content", None)
    if not isinstance(reasoning, str) or not reasoning.strip():
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    return _as_text(content), _as_text(reasoning)


def visible_reply(message: object, finish_reason: str | None) -> str:
    content, reasoning = message_text(message)
    if content:
        return content
    if reasoning and finish_reason == "length":
        return f"Stopped at the token limit.\n\n{reasoning}"
    if reasoning:
        return reasoning
    if finish_reason == "length":
        return "The model hit the token limit before it wrote an answer."
    return ""


def chat(settings: Settings, system: str, user: str) -> str:
    client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
    extra: dict[str, object] = {}
    if settings.llm_thinking_budget is not None:
        extra["thinking_budget_tokens"] = settings.llm_thinking_budget
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        extra_body=extra or None,
    )
    print("response: ", resp)
    choice = resp.choices[0]
    return visible_reply(choice.message, choice.finish_reason)
