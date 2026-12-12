# Asset Director - Researched Documentary Pipeline

## When To Use

The shot list exists. Fill every slot with footage that shows what the narration says,
real footage first, and pick the music bed. The search mechanics are the same as the
documentary-montage pipeline — read
`skills/pipelines/documentary-montage/asset-director.md` sections F1-F4 for
`direct_clip_search`, thumbnails, and the corpus fallback. This skill adds the
accuracy checks and the fallback ladder.

## Prerequisites

| Layer | Resource | Purpose |
|-------|----------|---------|
| Schema | `schemas/artifacts/asset_manifest.schema.json` | Artifact validation |
| Prior artifact | `scene_plan` | `metadata.slots[]` with queries, fallback, must_be_authentic |
| Prior artifact | `asset_manifest` | Narration assets (keep them; append to this manifest) |
| Prior artifact | `proposal_packet` | Fallback provider, generated-footage cap, music source |
| Tool | `direct_clip_search` | Stock search + download + thumbnails |
| Tool | `stock_image_search` | Keyless archival stills (NASA, Wikimedia Commons, LOC, Openverse, ...): ranked, downloaded, one contact sheet per slot |
| Tool | `corpus_builder` + `clip_search` | Deeper search for stubborn slots |
| Tool | `image_selector` | Generated or keyed-provider stills when `stock_image_search` has nothing |
| Tool | `video_selector` | AI-generated fallback clips |
| Tool | `music_library`, `pixabay_music`, `freesound_music`, `music_gen` | Music bed |

## Process

### 1. Search Every Slot

Run `direct_clip_search` per chapter with all of the chapter's slot queries,
`clips_per_query: 3`, `extract_thumbnails: true`, and filters matching the delivery
profile (landscape, `min_width: 1280`, `min_duration` at least the slot length).
While it runs, find the music bed (step 5).

The tool searches every source, ranks the pooled results by text relevance to the
query, and drops those under `min_relevance` (default 0.35), so an unrelated
archive.org item no longer fills a slot just because that source answered first.
Give each query a `description` (the shot's intent) and, for a named subject,
`must_include` (e.g. `["voyager"]`). Downloads over `max_file_mb` (default 150) are
skipped and listed in `skipped_oversize`. For a long shot list, run first with
`search_only: true`, review the ranked `candidates` and their thumbnail URLs, then
download only the queries worth it. A query that ran out of its share of
`timeout_seconds` shows `budget_exhausted: true` in `query_reports`; re-run it.

### 1b. Search Stills

Archival stills with slow movement are the default look of a documentary: photographs,
documents, maps and mission imagery often show the subject better than stock footage.
Run `stock_image_search` (no API keys needed) for every slot that names a real thing,
place, document or event, and for every `still_image` fallback, with all of the
chapter's queries in one call:

```json
{ "output_dir": "projects/<id>/assets/stills",
  "queries": [{ "query": "Voyager golden record cover", "slot_id": "s07",
                "description": "gold-plated record cover with etched diagrams",
                "must_include": ["record"] }],
  "sources": ["nasa", "wikimedia", "loc", "openverse"],
  "per_query": 6, "download_per_query": 2, "min_width": 1000, "max_width_px": 1920 }
```

Then **look at each `sheets/<slot_id>.jpg`** with the Read tool and pick by index; download
more with `download_per_query` if the pick was not in the top two. Each candidate carries
`provider`, `original_url`, `source_url`, `license` and `creator` for the asset manifest.
Candidates whose metadata shares too few words with the query are dropped
(`min_relevance`, default 0.35); lower it for a slot that comes back empty.

### 2. Look Before You Pick

Download the top candidates per slot, then score them all in one `footage_match`
call with `rank: true`. Each candidate needs `clip_path`, `slot_id`, `narration`,
`description`, `must_be_authentic` and `duration_seconds`, plus the search result's
`title` / `source_tags` when you have them. The tool checks in code for
black, frozen, letterboxed, low-resolution and too-short clips. When CLIP is installed,
it also scores each sampled frame against the description and the narration line.
It returns a verdict (`accept` / `review` / `reject`), the frame image paths, and
`best_by_slot`. Never use a `reject`. A `needs_slowdown` flag means the clip
fills the slot only when slowed. Use it if it is the best match, and give the edit
stage the speed from the flag. If `status` is `degraded` (no CLIP), every verdict is
at best `review`, so the visual check below carries the decision. A
`low_text_relevance` flag (with or without CLIP) means the source title/tags share no
word with the line; CLIP is fooled by look-alikes (a studio logo over a starfield
scored 0.26 for "Voyager in deep space"), so look at those frames first.

Stills go through the same call: a `.jpg`/`.png`/`.webp` `clip_path` is scored from
the image itself (no frames sampled, no length check) on the same scale.

**`quality_score`** (asset_manifest, every `video` / `image` / `animation` asset):
the pick's footage_match `clip_score`, the raw CLIP cosine (reject < 0.18, accept
>= 0.22, strong ~0.30). Score stills and generated clips too, not just stock clips.
Leave it out (never 0 or a guess) when the run was `degraded`: the scorecard's
`clip_match_mean` averages it and reports the metric as not measured when no asset
has one.

Then look at the returned frames for the top pick in every slot. Reject a clip that
**contradicts the narration**, even if it looks good or scored well:

- wrong place (a different city skyline, a different country's flag or signage),
- wrong era (modern cars under a 1950s claim),
- readable text in another language, brand logos, or watermarks,
- the wrong thing entirely (a cargo plane under a sentence about a ship).

Record a one-line reason for each pick in `generation_summary`. No clip may fill two
slots.

### 3. Fallback Ladder For Empty Slots

First check the search result for `source_errors` / `all_sources_failed`. A slot
listed in `search_failed_queries` means the stock search **failed**, not that the
footage does not exist. Re-run the search for it before going down the ladder, and
never pay for a generated clip because of a network error.

Work down this ladder only for slots with no acceptable candidate:

1. **Reword and re-search** once: more concrete nouns, synonyms, a wider shot.
2. **Deeper search**: `corpus_builder` + `clip_search` for just those slots.
3. **Slot `fallback` value** from the scene plan:
   - `still_image`: a real photograph or map from a free source via `stock_image_search`
     (step 1b), with license recorded; the edit adds slow movement. Run the candidates through
     `footage_match` like clips and record the pick's `clip_score` as `quality_score`.
   - `text_card`: no asset needed; the edit renders the key line as a title card.
   - `generated`: allowed only when `must_be_authentic` is false and the cap has room.
     Call `video_selector` with `operation: "text_to_video"`, the proposal's
     `preferred_provider`, `aspect_ratio: "16:9"`, `duration` = slot length rounded up
     to the provider's clip length, and a prompt built from the slot description plus a
     style line matching the surrounding stock footage ("documentary B-roll, natural
     light, handheld, realistic color"). Never prompt for a specific real person,
     brand, or named event.

If a generated call is refused by the budget guard, take the `still_image` or
`text_card` path for that slot instead. Do not retry the same paid call.

### 4. Record Provenance

Every asset needs `provider`, `original_url`, `license`, `source_tool`, `scene_id`.
Generated clips: `subtype: "ai_generated"`, the `prompt`, `model`, and `cost_usd`.

`metadata.footage_stats`:

```json
{ "stock_seconds": 318.4, "still_seconds": 22.0, "text_card_seconds": 14.0,
  "generated_seconds": 26.0, "generated_cap_seconds": 36.0 }
```

### 5. Music Bed

One instrumental track at least as long as the narration (or loopable), matching the
tone in the proposal. Prefer `music_library/`, then `pixabay_music` / `freesound_music`
(record the license), then `music_gen`. Add it as a `music` asset.

## Quality Gate

- Every slot has exactly one asset (clip, still, or a recorded text-card decision).
- Every footage pick has a reason, and none contradicts its narration line.
- No generated clip fills a `must_be_authentic` slot.
- Generated seconds are at or under the cap.
- Provenance is complete on every asset; a music asset exists.
