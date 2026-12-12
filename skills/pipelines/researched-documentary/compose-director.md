# Compose Director - Researched Documentary Pipeline

## When To Use

`edit_decisions` is ready. Produce the final video: picture, one continuous
narration-plus-music mix, and captions, then verify it.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Prior artifact | `edit_decisions` | Cuts, chapters, audio, render_runtime |
| Prior artifact | `asset_manifest` | Asset paths |
| Prior artifact | `script` | Text for the transcript check |
| Prior artifact | `scene_plan` | Passed to render for the pre-compose check |
| Tool | `audio_mixer` | Narration + music mix with ducking |
| Tool | `subtitle_gen` | Captions from the word timings |
| Tool | `video_compose` | Chapter renders and final assembly |
| Tool | `frame_sampler` | Spot-check frames |

## Runtime

Honour `edit_decisions.render_runtime` exactly as locked at the proposal. On
`remotion`, chapters render through CinematicRenderer. If the proposal locked
`hyperframes`, render chapters with `render_runtime: "hyperframes"` instead; the
audio and assembly steps below are the same. Never switch runtime silently; if the
locked runtime cannot render, stop and report.

## Process

### 1. Build The Audio Once

One `audio_mixer` `full_mix` for the whole film, so music never restarts at chapter
boundaries:

```python
audio_mixer.execute({
    "operation": "full_mix",
    "tracks": [
        {"path": "<narr_ch1>", "role": "speech", "start_seconds": 0.0},
        {"path": "<narr_ch2>", "role": "speech", "start_seconds": 71.4},
        # ... one per chapter, from edit_decisions.audio.narration.segments
        {"path": "<music_bed>", "role": "music", "volume": 0.6},
    ],
    "ducking": {"enabled": True, "music_volume_during_speech": 0.15},
    "normalize": True,
    "target_duration": <timeline length>,
    "output_path": "projects/<id>/renders/final_mix.wav",
})
```

### 2. Captions

Build caption segments from `timing.json` and call `subtitle_gen` with
`format: "srt"`, `max_words_per_cue: 7`, output `projects/<id>/renders/captions.srt`.

### 3. Render

**Up to 3 minutes:** one `video_compose` `operation: "render"` with the full
`edit_decisions`, `asset_manifest`, `scene_plan`, `audio_path` = the final mix,
`subtitle_path` = the captions, `script_text` = the narration text,
`output_profile: "youtube_landscape"`.

**Longer:** render chapter by chapter, then assemble.

1. For each chapter, call `render` with `edit_decisions` whose `cuts` are only that
   chapter's cuts (`metadata.chapters[].first_cut..last_cut`), no `audio_path`, no
   subtitles, output `projects/<id>/renders/chapters/<chapter_id>.mp4`. Pass
   `remotion_timeout_ms` of at least 600000 for chapters over 90 seconds.
2. Check each chapter's duration against its planned range (±0.5s). Re-render a
   failed chapter once; if it fails again, stop and report which chapter and why.
3. Assemble with one more `render` call using `render_runtime: "ffmpeg"`,
   `renderer_family` unchanged, and cuts that are the chapter files in order (each
   `in_seconds: 0`, `out_seconds: <chapter length>`), plus `audio_path` = the final
   mix, `subtitle_path` = the captions, `script_text`, and the `scene_plan`. This step
   only joins already-rendered chapters; it is not a runtime change.

Only re-render chapters whose cuts changed when revising.

### 4. Verify

The render call runs the final self-review. In addition:

- Sample one frame per chapter with `frame_sampler` and look at them: picture
  present, captions readable, nothing black or frozen.
- Confirm narration is audible over the music in the review's audio check.
- Duration within 1 second of the timeline length.

Write `render_report` (output path, duration, chapters, footage_stats, total cost from
`projects/<id>/cost_log.json`) and the `final_review`.

## Quality Gate

- Final review passes.
- Duration within 1s of plan; captions present; narration clear over music.
- Every chapter rendered; none skipped.
