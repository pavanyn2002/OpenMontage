# Fact-Check Director - Researched Documentary Pipeline

## When To Use

The script is written. Before a cent goes to narration or footage, verify every claim
against the source itself, fix the script, and record the result. This stage is the
reason the pipeline exists; do not shortcut it.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/fact_check_report.schema.json` | Artifact validation |
| Prior artifact | `script` | sections + metadata.claims |
| Prior artifact | `research_brief` | sources and their credibility |
| Capability | Web search and page fetch | Reading the sources |

## Process

### 1. Complete The Claim List

Re-read every section. Add any claim-bearing sentence the script director missed
(numbers, dates, names, quotes, superlatives, causal statements) to the list.

### 2. Verify Each Claim Against The Source Text

Start with the evidence the code can gather. Run `claim_verifier` once with every
claim (`claims: [{id, text, source_urls}]`). For each claim it fetches the sources,
returns the best-matching passages, and checks in code that each number, date and
quote in the claim appears in them. It also sets `evidence_status` and
`suggested_verdict`:

- `strong` / `supported`: a passage contains every number, date and quote, with no
  conflicting value. Read the passage anyway, then use it as the `excerpt`.
- `partial` / `needs_review`: some evidence, a conflicting value
  (`conflicts_detected`), or an unreadable source. Decide it yourself, using the
  steps below.
- `none` / `not_found`: nothing in the sources. Find a better source, or correct,
  soften or remove the claim.

The suggestion is a floor, not a ceiling. Never mark a claim `supported` when the
tool found a conflict, unless a better source resolves it. Then, for each claim:

1. Open its `source_url` and find the passage that supports it. A source that is
   "about the topic" is not support; the specific number, date, or statement must be
   there.
2. Numbers, dates, names, and direct quotes need **two** sources, at least one
   primary, or one primary source alone. Everything else needs one credible source.
3. If the source disagrees or is ambiguous, search for a better source before
   deciding.
4. Record a short `excerpt` from the source that decides the verdict.

### 3. Decide A Verdict

| Verdict | When | Script change |
|---------|------|---------------|
| `supported` | Sources agree with the wording | none |
| `corrected` | Sources give a different value | replace with the sourced value |
| `softened` | Sources support a weaker version | hedge ("about", "one estimate puts it at") |
| `removed` | No adequate source | delete or rewrite the sentence without the claim |
| `unverifiable` | Contested, and the story needs it | keep only with explicit attribution ("according to X") |

Write the replacement into `revised_text` and apply it to the script. Re-check that
section's word count; the narration length must still fit the target.

### 4. Write The Report

`summary.passed` is `true` only when every remaining claim is `supported`, or is
`softened` / `unverifiable` with the hedging actually in the script text. Save the
revised script as a new script version alongside the report.

## Quality Gate

- Every claim in the script appears in the report with at least one source.
- No claim marked `supported` lacks an excerpt.
- All corrections are present in the revised script.
- `summary.passed` is true. If it cannot be made true, stop and report which claims
  failed rather than continuing to narration.

These are enforced in code (`lib/gates/researched_documentary.py`): a `completed`
fact_check checkpoint is refused with `GateViolationError` listing what failed. Fix
the listed items and write the checkpoint again; do not work around the gate.
