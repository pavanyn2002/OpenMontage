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
- **Still image**: `source` = asset id, with `"transform": {"animation": "ken_burns"}`
  (or `zoom_in` / `zoom_out`); it renders as a native image scene with a slow move.
- **Text card**: `type: "text_card"`, `text` = the line, `source: ""`.
- **Stat card**: for a key number the narration states, use `type: "stat_card"`,
  `value` ("73%"), `label` (a few words), and `source_name` (the publisher from the
  fact-check report, shown as "Source: …"). `source` may be a footage asset to show
  dimmed behind the card, or `""`. Only use numbers whose claim is `supported` or
  `corrected` in the fact-check report, with the corrected value. Use about one stat
  card per chapter at most.
- **Diagram**: `type: "diagram"`, `source: ""` (or the still it animates),
  `in_seconds: 0`, `out_seconds` = the scene length, `diagram` = one of:
  - `{"type": "counter", "from": 0, "to": 24, "suffix": " billion km", "label": "..."}`
  - `{"type": "signal_travel", "from_label": "Voyager 1", "to_label": "Earth", "travel_label": "one light-day"}`
  - `{"type": "solar_map", "bodies": [{"name": "Jupiter", "orbit_au": 5.2}, ...], "paths": [{"label": "Voyager 2", "via": ["Jupiter", "Saturn"], "exit_angle_deg": -40}], "year_from": 1977, "year_to": 1989}`
  - `{"type": "word_grid", "words": ["Hello", "Namaste", ...], "highlight": ["Hello"]}`
  - `{"type": "waveform_reveal", "label": "..."}` with `source` = the image being "decoded"
  - `{"type": "annotated_image", "annotations": [{"x": 0.3, "y": 0.7, "r": 0.1, "label": "Pulsar map"}]}` with `source` = the still
  - `{"type": "timeline", "events": [{"year": 1977, "label": "Launch"}, ...], "highlight_index": 4}`

  Optional `label` (caption line) and `source_name` ("Source: …"). **Every number or
  year a diagram shows must appear in the fact-checked script, a supported /
  corrected / softened claim, or a supporting source excerpt** — the gate checks
  (`lib/diagram_facts.py`); names such as "Voyager 2" and drawing scale (orbit radii,
  coordinates) are exempt. Diagrams render deterministically in Remotion: no AI, no cost.
- **Mixed footage colour**: if clips in a chapter visibly differ in exposure or tint,
  run `color_grade` with `operation: "match"` against the chapter's first clip
  (`reference_path`). Its default strength is gentle; point the cut's asset at the
  new file.
- Every cut has a `reason` (what narration it covers).

**Motion mix.** At least 60% of footage time (cuts other than title/text cards) must
be real video or diagrams/stat cards, and at most 2 stills may play back to back;
title cards neither count nor break a run. A still stays a still with a Ken Burns
move or when pre-rendered to an mp4 (the manifest type decides). If the gate fails,
turn explanatory still shots into diagrams or find archival video, don't speed up
stills. A proposal can tune this in `metadata.motion_mix`
(`min_motion_ratio`, `max_consecutive_stills`, `enabled`) with a decision_log reason;
check the result with `lib.motion_mix.motion_mix_report(edit, manifest).to_dict()`.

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
- Motion mix: >= 60% of footage time moves, no more than 2 stills in a row (or the
  proposal's `metadata.motion_mix`).
- Every number or year in a diagram is backed by the fact-checked script or evidence.
