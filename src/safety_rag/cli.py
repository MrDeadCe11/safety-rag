"""CLI entrypoints — wire these after the functions exist.

Target commands:
  safety-rag doctor
  safety-rag ingest [--rebuild]
  safety-rag retrieve "…"
  safety-rag ask "…" [--show-context]
"""

from __future__ import annotations

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Safety-docs local RAG (stubs)")


@app.command("doctor")
def doctor() -> None:
    """Check .env + whether Qwen /v1 is reachable."""
    raise NotImplementedError("Wire doctor() — PLAN.md steps 1–2 / 7")


@app.command("ingest")
def ingest_cmd(
    rebuild: bool = typer.Option(False, "--rebuild"),
) -> None:
    """Chunk + index data/raw into the vector store."""
    raise NotImplementedError("Wire ingest — PLAN.md steps 4 / 7")


@app.command("retrieve")
def retrieve_cmd(
    question: str = typer.Argument(...),
    k: int | None = typer.Option(None, "--k"),
) -> None:
    """Retrieval only (no LLM)."""
    raise NotImplementedError("Wire retrieve — PLAN.md steps 5 / 7")


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(...),
    show_context: bool = typer.Option(False, "--show-context"),
) -> None:
    """Retrieve + answer via local Qwen."""
    raise NotImplementedError("Wire ask — PLAN.md steps 6 / 7")


if __name__ == "__main__":
    app()
