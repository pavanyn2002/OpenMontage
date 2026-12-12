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

Names and acronyms the transcript garbles ("Ba" for Bach, "D and A" for DNA) go in
`pronunciations: {"Bach": "Bahk", "Waldheim": "Vald-hime", "DNA": "D N A"}` on every
`piper_tts` call (other providers ignore it for now), with `spell_acronyms: true`
to letter-spell 2-4 letter all-caps tokens (NASA, NATO and Roman numerals excepted). The lexicon changes only
what the engine hears (`lib/pronunciation.py`); the script text stays as written.

### 2. Generate Per Chapter

Generate narration one chapter at a time
(`projects/<id>/assets/narration/<chapter_id>.mp3`). Per-chapter files mean a later
wording fix re-records one chapter, not the film. Pass `voice_performance` from the
script.

### 3. Time It

Get word timings per chapter. If the TTS provider returned timestamps (`tts_selector`
with `timestamps: true`), parse them with `lib.narration_timing.words_from_tts_timestamps`.
Otherwise run `transcriber` and use `words_from_transcriber`. Then merge in code, not
by hand:

```python
from lib.narration_timing import ChapterAudio, merge_chapters
timing = merge_chapters([ChapterAudio(id="ch1", duration=71.4, words=tuple(words_ch1), path="..."), ...])
timing.write("projects/<id>/assets/narration/timing.json")
```

`merge_chapters` offsets each chapter by the total length of the chapters before it.
The file it writes has this shape:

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
