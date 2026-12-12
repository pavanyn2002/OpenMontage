# Executive Producer - Researched Documentary Pipeline

## When To Use

The user gives a **topic** (and usually a length) and wants a finished, narrated,
factually reliable video built mostly from real footage — the "YouTube documentary /
explainer with stock B-roll" format. Typical asks:

- "Make a 6-minute video about how the Suez Canal blockage happened"
- "8 minutes on the history of the transistor, stock footage, voice-over"
- "A 3-minute explainer on why bees matter, real footage only where possible"

Any duration from 60 seconds to 10 minutes. Above 10 minutes, tell the user the
pipeline is not tuned for it and offer to split into parts.

Pick a different pipeline when: the user wants no narration (use
`documentary-montage`), wants animated diagrams as the main visual (`animated-explainer`),
or supplies their own footage to edit (`hybrid`).

## What "Good" Means Here

1. **Accurate.** Every factual sentence traces to a source the fact-check stage read.
   A beautiful video with one wrong number is a failed video.
2. **Picture follows the words.** Each shot shows what the narration is saying at
   that moment. Generic "people walking in a city" under a specific claim is a miss.
3. **Real before generated.** Stock and archive footage first. AI-generated clips only
   fill shots that have no acceptable footage, never stand in for evidence of a real
   event, and are labelled.
4. **Hands-off after the proposal.** One approval (angle, length, budget). After that
   the pipeline runs to a finished file unless a gate fails twice.

## Stages

| Stage | Director skill | Produces |
|-------|----------------|----------|
| `research` | `pipelines/explainer/research-director` | research_brief |
| `proposal` | `proposal-director.md` | proposal_packet, decision_log |
| `script` | `script-director.md` | script (claims + chapters in metadata) |
| `fact_check` | `fact-check-director.md` | fact_check_report, revised script |
| `narration` | `narration-director.md` | asset_manifest (narration + word timings) |
| `scene_plan` | `scene-director.md` | scene_plan (shots timed to narration) |
| `assets` | `asset-director.md` | asset_manifest (footage, fallback clips, music) |
| `edit` | `edit-director.md` | edit_decisions |
| `compose` | `compose-director.md` | render_report, final_review |

Read each director skill before starting its stage. The research stage reuses the
explainer research director unchanged; aim for about one sourced data point per 30
seconds of runtime.

### Gates Enforced In Code

The script, fact_check, scene_plan, assets and edit stages each have checks in
`lib/gates/researched_documentary.py`. `write_checkpoint` runs them on every
`completed` checkpoint. A failure raises `GateViolationError`, lists every
violation, and nothing is written. Fix those items and write the checkpoint again.
If the same gate fails twice, stop and report it to the user. Never mark the stage
complete another way (wrong `pipeline_type`, a different status) to get past it.

## Budget

- The approved budget from the proposal is the ceiling for the whole run. Set it for
  the run with `OPENMONTAGE_BUDGET_USD=<amount>` and `OPENMONTAGE_BUDGET_MODE=cap`
  (or `budget.mode: cap` in `config.yaml`). `lib/budget_guard.py` then refuses any paid
  call that would exceed it — a refused call is a signal to fall back to a free path
  (stock footage, still image, local TTS), not to retry.
- Narration and music are cheap; AI video generation is where money goes. The
  generated-footage cap in the proposal exists to keep that bounded.

## Unattended Runs

After the proposal is approved, every later stage has `human_approval_default: false`.
Checkpoints are still written and every stage still self-reviews. If a stage fails
its review twice, stop and report what failed instead of shipping.

For a fully unattended run (topic in, file out, no stop at the proposal), the user
must say so explicitly when starting — e.g. "run it end to end, $5 budget, approve
the proposal yourself". Record that as a `decision_log` entry with
`category: "approval_policy"` before the proposal stage, per the checkpoint protocol.
A general "go ahead" earlier in the conversation does not count.

## Revisions After Delivery

When the user asks for changes in plain language ("shorter intro", "swap the shot at
2:10", "less music", "fix the date in chapter 3"), map the request to the earliest
stage it touches and re-run from there:

| Request | Re-run from |
|---------|-------------|
| Wording, facts, length | `script` (then fact_check onward) |
| Voice, pace | `narration` |
| A specific shot | `assets` for that slot only, then `edit` + affected chapter in `compose` |
| Shot order, pacing, music level | `edit` |
| Captions, final mix | `compose` |

Only re-render the chapters whose cuts changed.
