"""Chat LLM via the Qwen one-click OpenAI-compatible API.

Target: OPENAI_BASE_URL=http://127.0.0.1:8888/v1  key=local
Model id comes from Settings.llm_model (see one-click MODEL_ID).

Prove with a one-line ping (docs/PLAN.md step 2) before wiring RAG.
"""

from __future__ import annotations

from safety_rag.config import Settings

from openai import OpenAI


def chat(settings: Settings, system: str, user: str) -> str:
    client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    print("response: ", resp)
    return (resp.choices[0].message.content or "").strip()
