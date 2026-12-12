# Scene Director - Researched Documentary Pipeline

## When To Use

Narration is recorded and timed. Cut the timeline into shots that follow what the voice
is saying, and describe each shot precisely enough that a stock search can find it.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/scene_plan.schema.json` | Artifact validation |
| Prior artifact | `script` | Sections, chapters, claims |
| Prior artifact | `asset_manifest` | `metadata.narration_timing_path` |
| Prior artifact | `proposal_packet` | Delivery profile, generated-footage cap |

## Process

### 1. Cut On The Words

Let code place the boundaries; your job is what each shot shows.

```python
from lib.narration_timing import Timing, sentence_spans
from lib.shot_planner import plan_shots
timing = Timing.load("projects/<id>/assets/narration/timing.json")
shots = plan_shots(sentence_spans(timing.words, script_text), chapter_bounds=timing.chapters)
scenes = [s.to_scene(description="...", script_section_id="...") for s in shots]
slots = [s.to_slot(slot_id="s001", queries=[...], must_be_authentic=False, fallback="still_image")
         for s in shots if s.kind == "broll"]
```

`to_scene` gives a schema-valid scene: id, type, description, start/end seconds.
`to_slot` gives the slot's `scene_id`, `chapter_id`, `narration` and
`duration_seconds`. Keep `narration` and chapter information on slots and
`metadata.chapters`, never on scenes, because the scene schema rejects unknown keys.

Adjust a boundary only for a clear editorial reason, such as holding an emotional
beat. Keep the result contiguous. The planner follows these hold rules:

- 3-7 seconds per shot is normal; up to 10 for an establishing or emotional hold.
- Never longer than 12 seconds on one stock clip; split long sentences into two shots
  of the same subject at different framings.
- Chapter openings get a 3-4 second title card (`type: "text_card"`, chapter title).

Shot `start_seconds` / `end_seconds` come from the word timings, so the plan matches the
real audio exactly. The final shot ends at the end of the narration plus a 1-2 second
tail.

### 2. Describe What The Viewer Must See

For each shot write `description` as concrete nouns and adjectives ("container ship
wedged diagonally across a narrow canal, aerial"), not concepts ("global trade
disruption"). Then add to `metadata.slots[]`:

```json
{
  "slot_id": "s014",
  "scene_id": "ch2_shot05",
  "narration": "For six days, nothing moved.",
  "queries": ["container ship stuck canal aerial", "cargo ship traffic jam sea", "ships waiting anchored queue"],
  "must_be_authentic": true,
  "fallback": "still_image",
  "duration_seconds": 4.6
}
```

- 2-3 queries per slot, from most specific to most general.
- `must_be_authentic: true` when the narration names a specific real event, person,
  place, or date. Those shots may use real footage, a real photograph, a map, or a
  text card — never an AI-generated clip, which would present invented images as
  evidence.
- `fallback`: what to use if stock search fails — `still_image`, `text_card`, or
  `generated` (only allowed when `must_be_authentic` is false).

### 3. Budget The Generated Shots

Sum the duration of slots whose fallback is `generated`. It must stay under the
proposal's cap (default 10% of runtime). If it does not, change some fallbacks to
`still_image` or `text_card`.

### 4. Record The Plan

`scenes[]` with `type: "broll"` for footage, `"text_card"` for titles,
`script_section_id`, and timings. `metadata.slots[]` as above. `metadata.chapters[]`
with each chapter's scene ids and time range.

## Quality Gate

- Shots cover the narration from 0 to the end with no gaps or overlaps.
- Every footage shot has 2-3 queries and a fallback.
- Every shot tied to a specific real person, place, event, or date is
  `must_be_authentic` and has no `generated` fallback.
- Planned generated seconds are under the cap.
