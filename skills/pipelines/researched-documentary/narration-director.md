# Narration Director - Researched Documentary Pipeline

## When To Use

The fact-checked script exists. Record the narration **before** planning any shots, so
the picture can be timed to the real voice instead of estimates.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/asset_manifest.schema.json` | Artifact validation |
| Prior artifact | `script` (fact-checked version) | Text per section, voice_performance |
| Prior artifact | `proposal_packet` | voice_selection |
| Tool | `tts_selector` | Narration audio |
| Tool | `transcriber` | Word-level timings from the recorded audio |
| Tool | `audio_mixer` | Joining section audio when needed |

## Process

### 1. Sample First

Generate one section (the hook) with the selected voice. Listen to the transcriber
output for that clip: check pace against the planned words per minute and look for
punctuation read aloud ("dot", "dash", "slash"). Adjust voice settings once if needed.

### 2. Generate Per Chapter

Generate narration one chapter at a time
(`projects/<id>/assets/narration/<chapter_id>.mp3`). Per-chapter files mean a later
wording fix re-records one chapter, not the film. Pass `voice_performance` from the
script.

### 3. Time It

Run `transcriber` on each chapter file. Save the combined word timings, offset by
each chapter's start time, to `projects/<id>/assets/narration/timing.json`:

```json
{ "chapters": [{ "id": "ch1", "start": 0.0, "end": 71.4, "path": "..." }],
  "words": [{ "word": "In", "start": 0.12, "end": 0.24 }, ...] }
```

Compare the transcript to the script text. Any missing or garbled sentence means
regenerating that chapter.

### 4. Record The Manifest

One `narration` asset per chapter with `duration_seconds`, plus
`metadata.narration_timing_path` and `metadata.narration_total_seconds`.

If the total is more than 10% off the target duration, adjust speaking rate and
regenerate rather than padding or cutting picture later.

## Quality Gate

- A narration file exists for every chapter; total length within 10% of target.
- `timing.json` covers every word of the script.
- No punctuation leaks or skipped sentences in the transcripts.
