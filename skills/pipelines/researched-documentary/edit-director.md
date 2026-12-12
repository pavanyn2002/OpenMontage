# Edit Director - Researched Documentary Pipeline

## When To Use

Every slot has an asset. Turn the scene plan and assets into `edit_decisions`: a cut
list timed to the narration, chapter boundaries, the music bed, captions, and the AI
disclosure.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/edit_decisions.schema.json` | Artifact validation |
| Prior artifact | `scene_plan` | Shot timings, chapters, slots |
| Prior artifact | `asset_manifest` | Picked assets, narration, music |
| Prior artifact | `script` | Chapter titles, text for captions |

## Process

### 1. Lock The Runtime

Copy `render_runtime` and `renderer_family` from the proposal unchanged
(`remotion` + `documentary-montage` by default).

### 2. Build The Cuts

One cut per scene, in timeline order. The timeline is sequential, so each cut fills
`(out_seconds - in_seconds) / speed` seconds (speed defaults to 1). The cuts must sum
to the scene plan's timeline, which is the narration length plus the tail, within
0.5 seconds. A slowed cut covers its scene with less source: for a 4.6s scene at
`speed: 0.8`, use 3.68s of source (`out - in = 4.6 * 0.8`). A closing AI-disclosure
text card of up to 5 seconds may run past the timeline; put it in the last chapter.

- **Stock / generated clip**: `source` = asset id, `in_seconds` / `out_seconds` =
  the most useful part of the clip (skip the first half second, which often has a
  camera bump), `transition_in` / `transition_out`: `"cut"` inside a chapter,
  `"crossfade"` at chapter boundaries.
- **Clip shorter than its slot**: slow it with `speed` down to 0.75 at most, or split
  the slot across two clips. Do not freeze frames.
- **Still image**: `source` = asset id, with `animation: "ken_burns"`.
- **Text card**: `type: "text_card"`, `text` = the line, `source: ""`.
- **Stat card**: for a key number the narration states, use `type: "stat_card"`,
  `value` ("73%"), `label` (a few words), and `source_name` (the publisher from the
  fact-check report, shown as "Source: …"). `source` may be a footage asset to show
  dimmed behind the card, or `""`. Only use numbers whose claim is `supported` or
  `corrected` in the fact-check report, with the corrected value. Use about one stat
  card per chapter at most.
- **Mixed footage colour**: if clips in a chapter visibly differ in exposure or tint,
  run `color_grade` with `operation: "match"` against the chapter's first clip
  (`reference_path`). Its default strength is gentle; point the cut's asset at the
  new file.
- Every cut has a `reason` (what narration it covers).

### 3. Chapters

`metadata.chapters[]`: `{ "id", "title", "first_cut": <index>, "last_cut": <index>,
"start_seconds", "end_seconds" }`. The compose stage renders by chapter, so chapter
ranges must not overlap and must cover every cut.

### 4. Audio

```json
"audio": {
  "narration": { "segments": [{ "asset_id": "narr_ch1", "start_seconds": 0.0 }, ...] },
  "music": { "asset_id": "music_bed", "volume": 0.6, "fade_in_seconds": 2, "fade_out_seconds": 4, "ducking": true }
}
```

Narration segments start where each chapter's narration starts. The compose stage
builds the final mix from these values.

### 5. Captions And Disclosure

- `subtitles.enabled: true`; the compose stage generates them from the narration
  word timings.
- If any asset has `subtype: "ai_generated"`, add a final text card or end-card line:
  "Some footage in this video is AI-generated." and set
  `metadata.contains_ai_generated_footage: true`.

## Quality Gate

- Schema-valid; render_runtime and renderer_family match the proposal.
- Cut durations, `(out - in) / speed`, sum to the scene-plan timeline (within 0.5s),
  not counting a closing disclosure card of 5s or less.
- Chapters cover all cuts without overlap.
- audio.music declared by asset id; AI disclosure present when needed.
