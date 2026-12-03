# Building the safety documentation library

Goal: ~20–50 documents that look like what a real site would hand an FDE — not a textbook dump.

Implementation order lives in [PLAN.md](PLAN.md). This file is only about **what to put in `data/raw/`**.

## Tier 1 — seed (done)

```bash
# needs: uv sync  (httpx)
uv run python scripts/fetch_seed_docs.py
# ingest comes after YOU implement it
```

Public-domain OSHA + NIOSH (~38 pubs), vertical lean:

| Lane | Examples |
|---|---|
| Construction / fall | Construction digest, scaffolds, ladders, fall protection/training, excavation |
| Energy / industrial | LOTO, electrical hazards, machine guarding / amputations |
| Confined space | OSHA 3138 + NIOSH confined spaces |
| Chemical / plant | HazCom, silica, PSM, bloodborne, NIOSH pocket guide + respirator logic |
| Programs | JHA, EAP/emergencies, PPE, training requirements, SH programs |

## Tier 2 — site layer (`data/raw/custom/`)

This is the FDE signal. Add ≥5 site-shaped docs (synthetic OK if realistic):

- Emergency action plan for a named site
- LOTO procedure for 1–2 named machines
- PPE matrix by area
- Contractor orientation checklist
- A few SDS PDFs
- Redacted incident / near-miss writeup

## Tier 3 — evals

`evals/questions.jsonl` — in-corpus questions + must-refuse site-specific ones.

## Done when

- [x] Seed PDFs downloaded
- [ ] ≥5 custom/site docs in `data/raw/custom/`
- [ ] Eval set exercised against Qwen answers
- [ ] At least two questions that must refuse
