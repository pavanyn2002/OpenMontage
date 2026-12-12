# Proposal Director - Researched Documentary Pipeline

## When To Use

The research brief exists. Turn it into one concrete production plan the user approves
once. This is the only default human gate in the pipeline, so everything the later
stages need to run unattended must be decided here.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/proposal_packet.schema.json` | Artifact validation |
| Schema | `schemas/artifacts/decision_log.schema.json` | Decision records |
| Prior artifact | `research_brief` | Angles, data points, sources |
| Tool | `music_library` | What music is already on disk |
| Registry | `python -m tools.tool_registry` capability menu | Which TTS / video providers are configured |

## Process

### 1. Pick The Angle

Offer 2-3 `concept_options` built from `research_brief.angles_discovered`. Each needs a
one-sentence hook and the chapter outline it implies. Recommend one.

### 2. Lock Duration And Structure

- Target duration: what the user asked for (60s-600s). If they gave none, propose
  one from the material: roughly one well-sourced data point per 30 seconds.
- Narration pace: 140-155 words per minute for documentary delivery. Record the
  number; the script director writes to it.
- Chapters: one per 60-120 seconds. A 6-minute video has 4-5 chapters.
- Delivery profile: `youtube_landscape` (16:9) unless the user asked for vertical.

### 3. Footage Strategy

- **Stock first**: list the sources (Pexels, Pixabay Video, Archive.org, Wikimedia,
  NASA, and any others `direct_clip_search` reports available).
- **Fallback for shots with no acceptable footage**, in order: (a) a reworded stock
  search, (b) a still image from a free source with slow movement, (c) an AI-generated
  clip. Name the video provider for (c): rank what is configured with
  `video_selector` `operation: "rank"`; Veo is a good default when a Google key is set,
  but it costs about $0.40 per second, so list a cheaper configured model too.
- **Generated-footage cap**: default 10% of runtime. Record it in the decision_log
  (`category: "budget"`) **and** as `proposal_packet.metadata.generated_cap_seconds`;
  the scene-plan and asset checkpoints enforce that number in code. Generated clips never depict a specific real person, place,
  or event as if it were real footage.
- **Motion mix**: by default the edit gate requires at least 60% of footage time to be
  real video or animated diagrams, with no more than 2 stills in a row. Keep the
  default unless the brief says otherwise (e.g. a photo-essay); then record
  `proposal_packet.metadata.motion_mix` (`{"min_motion_ratio": 0.4,
  "max_consecutive_stills": 4}`, or `{"enabled": false}`) with a decision_log reason.

### 4. Voice And Music

- `voice_selection`: rank TTS providers with `tts_selector` `operation: "rank"`.
  Prefer a natural voice (ElevenLabs, Google Chirp, OpenAI) and fall back to Piper if
  nothing paid is configured.
- `music_source`: a single instrumental bed, ducked under narration. Prefer files in
  `music_library/`, then Pixabay / Freesound, then `music_gen`.

### 5. Render Runtime — Present Both

Per the AGENT_GUIDE hard rule, present both composition runtimes and record the
choice as a `render_runtime_selection` decision:

- **Remotion** (recommended here): `renderer_family: "documentary-montage"` routes to
  CinematicRenderer, which plays stock clips with fades, title cards, captions, and
  the music bed. Chapter rendering and the music wiring are tested on this path.
- **HyperFrames** (`render_runtime: "hyperframes"`): HTML-first and better for
  bespoke typography-heavy pieces; choose it only if the user wants a designed,
  motion-graphics look over plain footage.

Set `production_plan.render_runtime` and `production_plan.renderer_family`. Later
stages must not change them silently.

### 6. Cost Estimate

Line items: narration (words x provider price), generated footage (cap seconds x
provider price per second), music, plus 20% retry buffer. `budget_verdict` compares
the total to the user's budget (default $5). If over, offer cheaper options in
`savings_options` (lower cap, cheaper video model, Piper voice).

### 7. Approval

Present the plan in plain language: angle, duration, chapters, voice, footage
strategy with the cap, runtime, cost. On approval, record `approval.status:
"approved"` and `approved_budget_usd`, and tell the user the rest runs without
further stops unless a quality gate fails.

## Quality Gate

- Duration, chapter count, and words-per-minute agree.
- render_runtime is set and a `render_runtime_selection` decision exists.
- The generated-footage cap and fallback provider are recorded.
- The estimate fits the approved budget.
