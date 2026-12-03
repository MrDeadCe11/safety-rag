"""Chat window.

Start with `uv run python gui.py`, `uv run python -m safety_rag`, or `uv run safety-rag gui`.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import scrolledtext

from safety_rag.config import load_settings
from safety_rag.query import ask


def main() -> None:
    settings = load_settings()
    root = tk.Tk()
    root.title("safety-rag")
    root.geometry("720x560")

    transcript = scrolledtext.ScrolledText(root, wrap="word", state="disabled")
    transcript.pack(fill="both", expand=True, padx=8, pady=(8, 4))

    status = tk.StringVar(value="")
    tk.Label(root, textvariable=status, anchor="w").pack(fill="x", padx=8)

    row = tk.Frame(root)
    row.pack(fill="x", padx=8, pady=(0, 8))
    entry = tk.Entry(row)
    entry.pack(side="left", fill="x", expand=True)
    send = tk.Button(row, text="Send")
    send.pack(side="left", padx=(8, 0))

    busy = False

    def write(speaker: str, text: str) -> None:
        transcript.configure(state="normal")
        transcript.insert("end", f"{speaker}: {text}\n\n")
        transcript.configure(state="disabled")
        transcript.see("end")

    def finish(text: str) -> None:
        nonlocal busy
        busy = False
        status.set("")
        send.configure(state="normal")
        entry.configure(state="normal")
        write("Assistant", text)
        entry.focus_set()

    def report(text: str) -> None:
        root.after(0, status.set, text)

    def worker(question: str) -> None:
        try:
            text = ask(settings, question, on_status=report).answer
        except Exception as exc:
            text = f"Error: {exc}"
        root.after(0, finish, text)

    def submit(_event: object | None = None) -> None:
        nonlocal busy
        question = entry.get().strip()
        if busy or not question:
            return
        busy = True
        entry.delete(0, "end")
        send.configure(state="disabled")
        entry.configure(state="disabled")
        write("You", question)
        status.set("Searching the corpus…")
        threading.Thread(target=worker, args=(question,), daemon=True).start()

    send.configure(command=submit)
    entry.bind("<Return>", submit)
    entry.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
