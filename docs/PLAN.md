# Build plan: an evidence-first local safety assistant

Search more of the corpus than the model can read. Use a typed LangGraph `StateGraph` to decide **what to look up next**, not to accumulate a conversation. Python runs the tools, checks the token budget, and resolves source references. The model can identify a missing fact; that request is not itself evidence.

[IMPLEMENTATION.md](IMPLEMENTATION.md) is the companion workshop: suggested modules, node contracts, Python snippets, and tests for each slice. The graph and tools below are **planned**, not existing commands.

## Starting point

The original foundation steps are in place: (1) settings, (2) local OpenAI-compatible chat, (3) cached local embeddings, (4) PDF ingest with an OCR fallback, (5) Chroma vector and identifier retrieval, and (6) a single-turn `ask()`. Step 7, the CLI, is only partly wired; use `uv run safety-rag gui` for the working chat path. See [CORPUS.md](CORPUS.md) and [EMBEDDINGS.md](EMBEDDINGS.md) for the data and model choices.

Keep the existing index, `ask(settings, question, on_status) -> Answer`, GUI progress updates, and explicit corpus status/ingest commands. A graph change does not require re-ingestion. Today `TOP_K` limits vector candidates, not input tokens: exact identifier matches can add more, and the answer path formats and references every hit.

## Build in four slices

### A. Cited Q&A with a bounded second search

1. Record baseline retrieval on [questions.jsonl](../evals/questions.jsonl). Keep the embedder, index, cosine floor, and candidate count fixed while comparing paths.
2. Wire `route → search → pack → assess`. Keep passages in a per-turn evidence store. Pass IDs, the target question, missing information, and counters between nodes. Pack only whole, applicable excerpts and their qualifiers into a fresh prompt.
3. Give `assess` three exits: **ready** → validate and render; **need evidence** → one focused local follow-up by default; **need user input** → ask a specific question and retain the pending task locally. Repeated query, no new evidence, invalid model output, or exhausted budget → partial answer or abstention. Corpus management remains a direct path, never a model-selected action.
4. Count every complete chat request with the served model's tokenizer/template and deployed context window. Reserve completion space, including reasoning. When the request cannot be measured or cannot fit, use already validated excerpts or ask for a narrower question. Don't guess capacity from the model name.

**Done when:** one query succeeds on the first pass, another needs exactly one follow-up, and a third stops with a named gap. Exact-token matches cannot overflow the prompt. References identify evidence used, not every candidate retrieved.

### B. JSA outlines and procedure questions

1. Distinguish *“What is a JSA?”*, *“Draft a JSA for this task”*, and *“What is the procedure for this machine?”*. For drafting, search for the underlying task before the name of the form.
2. Allow organizing facts into task, hazards, and controls. Render rules, limits, and procedural steps from source spans, retaining order, scope, conditions, and exceptions. Never stitch general guidance into a purported site procedure. Missing fields are valid output.

**Done when:** blood cleanup yields supported hazards and controls without an invented cleanup method; a confined-space checklist keeps its governing condition; the Site B and Bay 4 evals don't acquire invented site rules. A real citation to an inapplicable passage fails the test.

### C. Site JSA templates and review

1. Add separate local actions for **use blank as template** and **review completed JSA**, including the last generated draft. Offer the blank in [OSHA's JHA worksheet](https://www.osha.gov/sites/default/files/Job_Hazard_Analysis_Worksheet.pdf) as an example; a site can use its own form.
2. Preserve the original and a reusable field map. Handle fillable, flat, and scanned PDFs first; next JPEG/PNG, then DOCX tables and XLSX sheets behind one adapter contract. Preserve row/field locations, not just text. Preview uncertain mappings.
3. Fill a copy; leave unknown site details and sign-offs blank. Link rows to citations and put overflow on continuation pages. For review, compare one row at a time with **independent** corpus evidence, keeping its headers and task. Report missing structure, unreadable input, unsupported claims, and applicable contradictions distinctly. No compliance sign-off.

**Done when:** two site layouts with different column orders round-trip correctly; a scan doesn't silently switch hazards between rows; a draft can't validate itself. Review points to both the draft field and supporting source when available. Uploads stay outside the reference index.

### D. Permission-gated weather and mixed questions

1. Use the existing `ALLOW_EXTERNAL_CALLS` setting. When enabled and weather is requested, query a real provider, initially the [US National Weather Service](https://www.weather.gov/documentation/services-web-api). Use supplied/configured coordinates; ask for location if absent. Don't send the question or corpus to the provider.
2. For current conditions, choose the nearest reporting station with fresh, non-null data for the requested field. Return station, distance, observation time, units, and source. If none qualify, say unavailable.
3. For a mixed question, render two independent results: **observation** and **corpus guidance**. A station reading is not an on-site measurement, a forecast, or a stop-work rule.

**Done when:** disabled means zero external requests; a stale nearest station falls back to the next valid station; missing location, provider failure, and out-of-coverage points never produce invented weather. A failed weather branch doesn't erase a supported corpus answer.

## What to build first

Stop after Slice A and compare source recall, maximum prompt tokens, retrieval calls, and refusal behavior against the baseline. If the second search finds the right page but the prompt loses a qualifier, fix evidence packing before adding forms or tools. Neither a larger model nor a longer tool loop fixes a misquoted rule.
