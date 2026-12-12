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
    "loudness_preset": "youtube",   # two-pass loudnorm to -14 LUFS, -1 dBTP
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

**Longer:** one `video_compose` call with `operation: "render_chapters"` and the same
inputs (`edit_decisions` with `metadata.chapters[]` = `{id, first_cut, last_cut}`,
`asset_manifest`, `scene_plan`, `audio_path`, `subtitle_path`, `script_text`,
`output_path`). Pass `remotion_timeout_ms` of at least 600000 when chapters run over 90
seconds. The operation does the rest in code:

- renders each chapter without audio to `renders/chapters/<id>.mp4`;
- checks each chapter's length with ffprobe (±0.5s) and retries a failed chapter once;
- if a chapter fails twice, stops and names it, without assembling a partial film;
- joins the chapters through the FFmpeg path with the final mix and captions, then
  runs the final review.

`data.chapters[]` reports each chapter as `rendered` / `skipped` / `failed`. Running it
again after a revision re-renders only the chapters whose cuts or sources changed
(fingerprints live in `renders/chapters/manifest.json`).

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

After the run, score it: `python scripts/eval_documentary.py projects/<id> --json
projects/<id>/renders/scorecard.json`. Report the overall score and any failed
thresholds to the user along with the video. If the Overall line says `PARTIAL`,
report it that way ("9.8/10 over 85% of weight; clip_match_mean not measured")
and give the lower bound; never quote a partial overall as the full score.
