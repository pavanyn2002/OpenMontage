# Script Director - Researched Documentary Pipeline

## When To Use

The proposal is approved. Write the narration for the whole video, chaptered, at the
approved length, with every factual claim tied to a source from the research brief.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/script.schema.json` | Artifact validation |
| Prior artifact | `research_brief` | data_points, sources, audience_insights |
| Prior artifact | `proposal_packet` | angle, duration, words per minute, chapters |

## Process

### 1. Word Budget

`target_words = duration_seconds / 60 x words_per_minute` from the proposal. Each
chapter gets a share proportional to its planned length. Stay within 10% overall.

### 2. Write For The Ear

- Short sentences. One idea per sentence. Numbers written the way they are said
  ("about three hundred thousand", not "~300k").
- No punctuation the voice will read aloud: no ellipses, em-dashes, slashes, or
  bracketed asides. Use commas and full stops.
- Open with a hook in the first 10 seconds, taken from the most surprising sourced
  data point. End each chapter with a line that pulls into the next.
- Every sentence should be *showable*: if no footage could illustrate it, rewrite it
  concretely. This is what makes the scene director's job possible.

### 3. Tag Every Claim

Any sentence containing a number, date, name, quote, superlative ("largest",
"first"), or cause-and-effect statement is a claim. Record each one in
`metadata.claims[]`:

```json
{
  "id": "c07",
  "section_id": "ch2_s3",
  "text": "The ship blocked the canal for six days.",
  "kind": "number",
  "source_url": "https://...",
  "data_point_index": 4
}
```

Only use claims the research brief supports. If the story needs a fact the research
did not find, write around it rather than inventing it — the fact-check stage will
remove unsupported claims anyway.

### 4. Structure The Artifact

- `sections[]`: one per paragraph-sized beat, ids like `ch2_s3`, with estimated
  `start_seconds` / `end_seconds` from the word budget (narration timing replaces
  these later).
- `metadata.chapters[]`: `{ "id", "title", "section_ids": [...] }`.
- `metadata.words_per_minute` and `metadata.target_words`.
- `voice_performance`: pacing profile and delivery notes for the narration stage.

## Quality Gate

- Total words within 10% of the target.
- Every claim-bearing sentence appears in `metadata.claims` with a `source_url`.
- No sentence the narration would mispronounce (symbols, abbreviations without a
  pronunciation guide).
- Chapters cover all sections, in order, with no gaps.
