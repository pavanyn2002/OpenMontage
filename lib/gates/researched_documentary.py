"""Blocking quality gates for the researched-documentary pipeline.

One pure function per stage: ``check_<stage>(artifacts, context=None)`` returns
human-readable violations (empty list = pass). ``artifacts`` is the dict the
stage hands to ``write_checkpoint``. ``context`` holds prior-stage inputs, built
by :func:`build_context`; every check that needs a missing context input is
skipped, never failed.

Context keys (all optional):
    script                  -- script before this stage (fact_check claim coverage; diagram facts)
    fact_check_report       -- surviving claims and evidence excerpts (diagram facts)
    proposal_packet         -- approved proposal (locked render_runtime / renderer_family)
    asset_manifest          -- latest manifest (which assets are AI-generated)
    slots                   -- scene_plan.metadata.slots (authenticity, slot lengths)
    narration_total_seconds -- recorded narration length
    timeline_end_seconds    -- end of the last scene in the scene plan
    generated_cap_seconds   -- generated-footage cap; default 10% of the runtime

Provenance policy for assets (``provider`` / ``original_url`` / ``license``):
    * ``narration`` assets are exempt: they are TTS output whose provenance is the
      proposal's voice selection, not a downloadable source.
    * AI-generated assets (``subtype: "ai_generated"``, or ``source_tool:
      "music_gen"``) need ``provider`` only; they have no source URL or license.
    * Local ``music_library`` tracks need ``license`` only (no provider/URL).
    * Everything else (stock clips, stills, downloaded music) needs all three.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable, Mapping, Optional

from lib.diagram_facts import reference_texts, unsupported_diagram_numbers
from lib.motion_mix import motion_mix_violations

Context = Optional[Mapping[str, Any]]

WORD_TOLERANCE = 0.10
TIMELINE_TOLERANCE_SECONDS = 0.05
CUT_TOLERANCE_SECONDS = 0.5
MAX_TAIL_SECONDS = 2.0
# A closing text card (the AI-disclosure end card) may run past the scene plan.
MAX_END_CARD_SECONDS = 5.0
DEFAULT_GENERATED_SHARE = 0.10
MIN_QUERIES, MAX_QUERIES = 2, 3
FALLBACKS = ("still_image", "text_card", "generated")
CHANGED_VERDICTS = ("corrected", "softened", "removed")
REWORDED_VERDICTS = ("corrected", "softened")


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _dicts(value: Any) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _meta(artifact: Any) -> dict:
    meta = artifact.get("metadata") if isinstance(artifact, dict) else None
    return meta if isinstance(meta, dict) else {}


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _item_id(item: dict, key: str, index: int) -> str:
    return _text(item.get(key)) or f"#{index}"


def _normalize(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def _is_ai(asset: dict) -> bool:
    return asset.get("subtype") == "ai_generated"


def _missing(name: str) -> list[str]:
    return [f"{name}: artifact is missing"]


def _generated_cap(label: str, seconds: float, context: Mapping[str, Any], total: Optional[float]) -> list[str]:
    cap = _num(context.get("generated_cap_seconds"))
    if cap is None:
        if not total:
            return []
        cap = total * DEFAULT_GENERATED_SHARE
    if seconds <= cap + TIMELINE_TOLERANCE_SECONDS:
        return []
    return [f"{label}: {seconds:g}s of generated footage exceeds the generated-footage cap of {cap:g}s"]


# ---------------------------------------------------------------------------
# script
# ---------------------------------------------------------------------------


def _word_target(script: dict) -> Optional[float]:
    meta = _meta(script)
    target = _num(meta.get("target_words"))
    if target:
        return target
    wpm, duration = _num(meta.get("words_per_minute")), _num(script.get("total_duration_seconds"))
    return round(duration / 60 * wpm) if wpm and duration else None


def _script_word_budget(script: dict) -> list[str]:
    target = _word_target(script)
    if target is None:
        return ["script: metadata.target_words or metadata.words_per_minute is required to check the word budget"]
    actual = sum(len(_text(s.get("text")).split()) for s in _dicts(script.get("sections")))
    if abs(actual - target) <= WORD_TOLERANCE * target:
        return []
    low, high = target * (1 - WORD_TOLERANCE), target * (1 + WORD_TOLERANCE)
    return [f"script: narration has {actual} words but the target is {target:g} (allowed {low:g}-{high:g})"]


def _script_claims(script: dict) -> list[str]:
    claims = _meta(script).get("claims")
    if not isinstance(claims, list) or not claims:
        return ["script: metadata.claims[] is missing or empty; every factual claim must be tagged with its source"]
    section_ids = {s.get("id") for s in _dicts(script.get("sections"))}
    violations: list[str] = []
    ids = [_item_id(c, "id", i) for i, c in enumerate(_dicts(claims))]
    for cid, claim in zip(ids, _dicts(claims)):
        if not _text(claim.get("source_url")):
            violations.append(f"script: claim {cid} has no source_url")
        if claim.get("section_id") not in section_ids:
            violations.append(f"script: claim {cid} refers to unknown section_id {claim.get('section_id')!r}")
    violations += [f"script: claim id {cid} is used more than once" for cid, n in Counter(ids).items() if n > 1]
    return violations


def _section_coverage(expected: list[str], listed: list[str]) -> list[str]:
    known = set(expected)
    violations = [f"script: chapters list unknown section {sid!r}" for sid in listed if sid not in known]
    violations += [f"script: chapters list section {sid} more than once" for sid, n in Counter(listed).items() if n > 1]
    missing = [sid for sid in expected if sid not in listed]
    if missing:
        violations.append(f"script: section(s) {missing} are not in any chapter")
    if not violations and listed != expected:
        violations.append(f"script: chapters do not list sections in script order (expected {expected})")
    return violations


def _script_chapters(script: dict) -> list[str]:
    chapters = _dicts(_meta(script).get("chapters"))
    if not chapters:
        return ["script: metadata.chapters[] is missing or empty"]
    expected = [s.get("id") for s in _dicts(script.get("sections"))]
    listed = [sid for ch in chapters for sid in (ch.get("section_ids") or []) if isinstance(sid, str)]
    return _section_coverage(expected, listed)


def check_script(artifacts: Mapping[str, Any], context: Context = None) -> list[str]:
    """Word budget within 10%, every claim sourced, chapters cover sections in order."""
    script = artifacts.get("script")
    if not isinstance(script, dict):
        return _missing("script")
    return [*_script_word_budget(script), *_script_claims(script), *_script_chapters(script)]


# ---------------------------------------------------------------------------
# fact_check
# ---------------------------------------------------------------------------


def _report_covers_scripts(claims: list[dict], scripts: Iterable[Any]) -> list[str]:
    reported = {c.get("id") for c in claims}
    missing: list[str] = []
    for script in scripts:
        for claim in _dicts(_meta(script).get("claims")):
            cid = claim.get("id")
            if cid not in reported and cid not in missing:
                missing.append(cid)
    return [f"fact_check: script claim(s) {missing} are missing from the report"] if missing else []


def _report_sources(claims: list[dict]) -> list[str]:
    violations: list[str] = []
    for i, claim in enumerate(claims):
        cid, verdict, sources = _item_id(claim, "id", i), claim.get("verdict"), _dicts(claim.get("sources"))
        if verdict != "removed" and not sources:
            violations.append(f"fact_check: claim {cid} has no sources")
        if verdict == "supported" and not any(_text(s.get("excerpt")) for s in sources):
            violations.append(f"fact_check: supported claim {cid} has no source with an excerpt")
    return violations


def _report_summary(report: dict, claims: list[dict]) -> list[str]:
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    verdicts = Counter(c.get("verdict") for c in claims)
    expected = {
        "total_claims": len(claims),
        "supported": verdicts["supported"],
        "changed": sum(verdicts[v] for v in CHANGED_VERDICTS),
        "unverifiable": verdicts["unverifiable"],
    }
    violations = [
        f"fact_check: summary.{key} is {summary.get(key)!r} but the claims list gives {want}"
        for key, want in expected.items()
        if summary.get(key) != want
    ]
    if summary.get("passed") is not True:
        violations.append("fact_check: summary.passed is not true; stop and report the failing claims instead of continuing")
    return violations


def _change_applied(claim: dict, cid: str, script_text: str) -> list[str]:
    verdict, revised = claim.get("verdict"), _text(claim.get("revised_text"))
    if verdict in REWORDED_VERDICTS and not revised:
        return [f"fact_check: claim {cid} is {verdict} but has no revised_text"]
    if revised and _normalize(revised) not in script_text:
        return [f"fact_check: claim {cid} revised_text {revised!r} is not in the revised script"]
    original = _text(claim.get("text"))
    if verdict == "removed" and original and _normalize(original) in script_text:
        return [f"fact_check: claim {cid} was removed but its text is still in the revised script"]
    return []


def _report_changes_applied(claims: list[dict], revised: Any) -> list[str]:
    changed = [c for c in claims if c.get("verdict") in CHANGED_VERDICTS or _text(c.get("revised_text"))]
    if not changed:
        return []
    if not isinstance(revised, dict):
        ids = [c.get("id") for c in changed]
        return [f"fact_check: claims {ids} change the script but no revised script was saved with the report"]
    script_text = _normalize(" ".join(_text(s.get("text")) for s in _dicts(revised.get("sections"))))
    violations: list[str] = []
    for i, claim in enumerate(changed):
        violations += _change_applied(claim, _item_id(claim, "id", i), script_text)
    return violations


def check_fact_check(artifacts: Mapping[str, Any], context: Context = None) -> list[str]:
    """Report passed, covers every script claim, supported claims quoted, counts and edits consistent."""
    report = artifacts.get("fact_check_report")
    if not isinstance(report, dict):
        return _missing("fact_check_report")
    claims = _dicts(report.get("claims"))
    revised = artifacts.get("script")
    prior = (context or {}).get("script")
    return [
        *_report_summary(report, claims),
        *_report_covers_scripts(claims, (prior, revised)),
        *_report_sources(claims),
        *_report_changes_applied(claims, revised),
    ]


# ---------------------------------------------------------------------------
# scene_plan
# ---------------------------------------------------------------------------


def _timeline_coverage(scenes: list[dict], narration_total: Optional[float]) -> list[str]:
    if not scenes:
        return ["scene_plan: scenes[] is empty"]
    ordered = sorted(scenes, key=lambda s: _num(s.get("start_seconds")) or 0.0)
    first_start = _num(ordered[0].get("start_seconds")) or 0.0
    violations = [] if first_start <= TIMELINE_TOLERANCE_SECONDS else [
        f"scene_plan: first scene starts at {first_start:g}s instead of 0s"
    ]
    reach, reach_id = _num(ordered[0].get("end_seconds")) or 0.0, ordered[0].get("id")
    for scene in ordered[1:]:
        start, end = _num(scene.get("start_seconds")) or 0.0, _num(scene.get("end_seconds")) or 0.0
        if start - reach > TIMELINE_TOLERANCE_SECONDS:
            violations.append(f"scene_plan: gap of {start - reach:.2f}s between {reach_id} and {scene.get('id')}")
        elif reach - start > TIMELINE_TOLERANCE_SECONDS:
            violations.append(f"scene_plan: {scene.get('id')} overlaps {reach_id} by {reach - start:.2f}s")
        if end >= reach:
            reach, reach_id = end, scene.get("id")
    if narration_total is not None and reach < narration_total - TIMELINE_TOLERANCE_SECONDS:
        violations.append(f"scene_plan: scenes end at {reach:g}s but the narration runs {narration_total:g}s")
    return violations


def _slot_violations(slot: dict, sid: str, scene_type: Any) -> list[str]:
    violations: list[str] = []
    queries = slot.get("queries") if isinstance(slot.get("queries"), list) else []
    if scene_type in (None, "broll") and not MIN_QUERIES <= len(queries) <= MAX_QUERIES:
        violations.append(f"scene_plan: slot {sid} has {len(queries)} queries; footage slots need {MIN_QUERIES}-{MAX_QUERIES}")
    fallback = slot.get("fallback")
    if fallback not in FALLBACKS:
        violations.append(f"scene_plan: slot {sid} fallback {fallback!r} must be one of {list(FALLBACKS)}")
    if slot.get("must_be_authentic") is True and fallback == "generated":
        violations.append(f"scene_plan: slot {sid} is must_be_authentic but falls back to generated footage")
    return violations


def _slot_rules(scenes: list[dict], slots: list[dict]) -> list[str]:
    scene_types = {s.get("id"): s.get("type") for s in scenes}
    violations: list[str] = []
    for i, slot in enumerate(slots):
        violations += _slot_violations(slot, _item_id(slot, "slot_id", i), scene_types.get(slot.get("scene_id")))
    slotted = {slot.get("scene_id") for slot in slots}
    violations += [
        f"scene_plan: broll scene {s.get('id')} has no metadata.slots[] entry"
        for s in scenes
        if s.get("type") == "broll" and s.get("id") not in slotted
    ]
    return violations


def check_scene_plan(artifacts: Mapping[str, Any], context: Context = None) -> list[str]:
    """Contiguous 0..end coverage, 2-3 queries per footage slot, authentic never generated, cap."""
    plan = artifacts.get("scene_plan")
    if not isinstance(plan, dict):
        return _missing("scene_plan")
    ctx = context or {}
    scenes, slots = _dicts(plan.get("scenes")), _dicts(_meta(plan).get("slots"))
    narration_total = _num(ctx.get("narration_total_seconds"))
    timeline_end = max((_num(s.get("end_seconds")) or 0.0 for s in scenes), default=0.0)
    planned = sum(_num(s.get("duration_seconds")) or 0.0 for s in slots if s.get("fallback") == "generated")
    return [
        *_timeline_coverage(scenes, narration_total),
        *_slot_rules(scenes, slots),
        *_generated_cap("scene_plan: planned", planned, ctx, narration_total or timeline_end),
    ]


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------


def _required_provenance(asset: dict) -> tuple[str, ...]:
    if asset.get("type") == "narration":
        return ()
    if _is_ai(asset) or asset.get("source_tool") == "music_gen":
        return ("provider",)
    if asset.get("source_tool") == "music_library":
        return ("license",)
    return ("provider", "original_url", "license")


def _provenance(assets: list[dict]) -> list[str]:
    violations: list[str] = []
    for i, asset in enumerate(assets):
        missing = [key for key in _required_provenance(asset) if not _text(asset.get(key))]
        if missing:
            violations.append(f"assets: asset {_item_id(asset, 'id', i)} is missing provenance field(s) {missing}")
    return violations


def _authentic_not_generated(assets: list[dict], slots_by_scene: Mapping[Any, dict]) -> list[str]:
    return [
        f"assets: AI-generated asset {a.get('id')} fills must_be_authentic slot "
        f"{slots_by_scene[a.get('scene_id')].get('slot_id')} (scene {a.get('scene_id')})"
        for a in assets
        if _is_ai(a) and slots_by_scene.get(a.get("scene_id"), {}).get("must_be_authentic") is True
    ]


def _generated_seconds(asset: dict, slots_by_scene: Mapping[Any, dict]) -> float:
    slot = slots_by_scene.get(asset.get("scene_id"))
    seconds = _num(slot.get("duration_seconds")) if slot else None
    return seconds if seconds is not None else (_num(asset.get("duration_seconds")) or 0.0)


def _assets_cap(manifest: dict, assets: list[dict], slots_by_scene: Mapping[Any, dict], ctx: Mapping[str, Any]) -> list[str]:
    stats = _meta(manifest).get("footage_stats")
    if not isinstance(stats, dict):
        return ["assets: metadata.footage_stats is missing (stock vs generated seconds)"]
    # Count what the manifest actually holds, so under-reported stats cannot slip past the cap.
    computed = sum(_generated_seconds(a, slots_by_scene) for a in assets if _is_ai(a))
    seconds = max(_num(stats.get("generated_seconds")) or 0.0, computed)
    total = _num(ctx.get("narration_total_seconds"))
    if total is None and slots_by_scene:
        total = sum(_num(s.get("duration_seconds")) or 0.0 for s in slots_by_scene.values())
    return _generated_cap("assets", seconds, ctx, total)


def check_assets(artifacts: Mapping[str, Any], context: Context = None) -> list[str]:
    """No AI clip on an authentic slot, generated seconds under cap, provenance complete."""
    manifest = artifacts.get("asset_manifest")
    if not isinstance(manifest, dict):
        return _missing("asset_manifest")
    ctx = context or {}
    assets = _dicts(manifest.get("assets"))
    slots_by_scene = {s.get("scene_id"): s for s in _dicts(ctx.get("slots"))}
    return [
        *_authentic_not_generated(assets, slots_by_scene),
        *_assets_cap(manifest, assets, slots_by_scene, ctx),
        *_provenance(assets),
    ]


# ---------------------------------------------------------------------------
# edit
# ---------------------------------------------------------------------------


def _runtime_locked(edit: dict, proposal: Any) -> list[str]:
    plan = proposal.get("production_plan") if isinstance(proposal, dict) else None
    plan = plan if isinstance(plan, dict) else {}
    violations: list[str] = []
    for key in ("render_runtime", "renderer_family"):
        value, locked = edit.get(key), plan.get(key)
        if not value:
            violations.append(f"edit: {key} is missing; copy it from the approved proposal")
        elif locked and value != locked:
            violations.append(f"edit: {key} is {value!r} but the approved proposal locked {locked!r}")
    return violations


def _cut_seconds(cuts: list[dict]) -> tuple[float, list[str]]:
    total, violations = 0.0, []
    for i, cut in enumerate(cuts):
        if cut.get("layer", "primary") != "primary":
            continue
        speed = _num(cut.get("speed"))
        speed = 1.0 if speed is None else speed
        length = (_num(cut.get("out_seconds")) or 0.0) - (_num(cut.get("in_seconds")) or 0.0)
        if speed <= 0 or length <= 0:
            violations.append(f"edit: cut {_item_id(cut, 'id', i)} has no playable length (out-in={length:g}, speed={speed:g})")
            continue
        total += length / speed
    return total, violations


def _end_card_seconds(cuts: list[dict]) -> float:
    """Length of a closing text card short enough to be an end card, else 0."""
    primary = [c for c in cuts if c.get("layer", "primary") == "primary"]
    if not primary or primary[-1].get("type") != "text_card":
        return 0.0
    length, _ = _cut_seconds(primary[-1:])
    return length if length <= MAX_END_CARD_SECONDS else 0.0


def _cut_timeline(cuts: list[dict], ctx: Mapping[str, Any]) -> list[str]:
    total, violations = _cut_seconds(cuts)
    total -= _end_card_seconds(cuts)
    timeline_end, narration = _num(ctx.get("timeline_end_seconds")), _num(ctx.get("narration_total_seconds"))
    if timeline_end is not None:
        if abs(total - timeline_end) > CUT_TOLERANCE_SECONDS:
            violations.append(
                f"edit: cuts add up to {total:.2f}s but the scene plan timeline is {timeline_end:g}s "
                f"(allowed +/-{CUT_TOLERANCE_SECONDS:g}s)"
            )
    elif narration is not None:
        low, high = narration - CUT_TOLERANCE_SECONDS, narration + MAX_TAIL_SECONDS + CUT_TOLERANCE_SECONDS
        if not low <= total <= high:
            violations.append(
                f"edit: cuts add up to {total:.2f}s but the narration is {narration:g}s "
                f"(expected {low:g}-{high:g}s: narration plus a tail of up to {MAX_TAIL_SECONDS:g}s)"
            )
    return violations


def _chapter_range(chapter: dict, count: int) -> Optional[range]:
    first, last = chapter.get("first_cut"), chapter.get("last_cut")
    valid = all(isinstance(v, int) and not isinstance(v, bool) for v in (first, last))
    if not valid or not 0 <= first <= last < count:
        return None
    return range(first, last + 1)


def _chapter_ranges(cuts: list[dict], chapters: list[dict]) -> list[str]:
    if not chapters:
        return ["edit: metadata.chapters[] is missing or empty; the compose stage renders by chapter"]
    owner: dict[int, str] = {}
    violations: list[str] = []
    for i, chapter in enumerate(chapters):
        cid, span = _item_id(chapter, "id", i), _chapter_range(chapter, len(cuts))
        if span is None:
            violations.append(
                f"edit: chapter {cid} has an invalid cut range "
                f"{chapter.get('first_cut')!r}-{chapter.get('last_cut')!r} (cuts 0-{len(cuts) - 1})"
            )
            continue
        clash = next((idx for idx in span if idx in owner), None)
        if clash is not None:
            violations.append(f"edit: chapters {owner[clash]} and {cid} overlap at cut {clash}")
        owner.update({idx: cid for idx in span if idx not in owner})
    uncovered = [idx for idx in range(len(cuts)) if idx not in owner]
    if uncovered:
        violations.append(f"edit: cut index(es) {uncovered} are not in any chapter")
    return violations


def _ai_disclosure(edit: dict, manifest: Any) -> list[str]:
    if not isinstance(manifest, dict):
        return []
    ai_ids = {a.get("id") for a in _dicts(manifest.get("assets")) if _is_ai(a)}
    sources = [c.get("source") for c in _dicts(edit.get("cuts"))]
    sources += [o.get("asset_id") for o in _dicts(edit.get("overlays"))]
    used = sorted({s for s in sources if s in ai_ids})
    if not used or _meta(edit).get("contains_ai_generated_footage") is True:
        return []
    return [
        f"edit: AI-generated asset(s) {used} are used but metadata.contains_ai_generated_footage "
        f"is not true; add the AI disclosure"
    ]


def check_edit(artifacts: Mapping[str, Any], context: Context = None) -> list[str]:
    """Runtime locked, cuts fill the narration, chapters partition cuts, AI footage
    disclosed, enough of the screen time moves, diagram numbers are fact-checked."""
    edit = artifacts.get("edit_decisions")
    if not isinstance(edit, dict):
        return _missing("edit_decisions")
    ctx = context or {}
    cuts = _dicts(edit.get("cuts"))
    references = reference_texts(ctx.get("script"), ctx.get("fact_check_report"))
    return [
        *_runtime_locked(edit, ctx.get("proposal_packet")),
        *_cut_timeline(cuts, ctx),
        *_chapter_ranges(cuts, _dicts(_meta(edit).get("chapters"))),
        *_ai_disclosure(edit, ctx.get("asset_manifest")),
        *motion_mix_violations(edit, ctx.get("asset_manifest"), ctx.get("proposal_packet")),
        *unsupported_diagram_numbers(cuts, references),
    ]


# ---------------------------------------------------------------------------
# Context from prior stages + registration
# ---------------------------------------------------------------------------


def _narration_total(manifest: dict) -> Optional[float]:
    total = _num(_meta(manifest).get("narration_total_seconds"))
    if total is not None:
        return total
    durations = [
        _num(a.get("duration_seconds")) or 0.0
        for a in _dicts(manifest.get("assets"))
        if a.get("type") == "narration"
    ]
    return sum(durations) if durations else None


def build_context(prior_artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Derive gate context from the latest prior-stage artifacts (name -> data).

    The generated-footage cap is read from ``proposal_packet.metadata.
    generated_cap_seconds`` when the proposal records it there; otherwise gates
    fall back to 10% of the runtime.
    """
    context: dict[str, Any] = {}
    for name in ("script", "proposal_packet", "asset_manifest", "fact_check_report"):
        if isinstance(prior_artifacts.get(name), dict):
            context[name] = prior_artifacts[name]
    cap = _num(_meta(context.get("proposal_packet")).get("generated_cap_seconds"))
    if cap is not None:
        context["generated_cap_seconds"] = cap
    narration = _narration_total(context["asset_manifest"]) if "asset_manifest" in context else None
    if narration is not None:
        context["narration_total_seconds"] = narration
    plan = prior_artifacts.get("scene_plan")
    if isinstance(plan, dict):
        context["slots"] = _dicts(_meta(plan).get("slots"))
        ends = [_num(s.get("end_seconds")) for s in _dicts(plan.get("scenes"))]
        if any(e is not None for e in ends):
            context["timeline_end_seconds"] = max(e for e in ends if e is not None)
    return context


GATES = {
    "script": check_script,
    "fact_check": check_fact_check,
    "scene_plan": check_scene_plan,
    "assets": check_assets,
    "edit": check_edit,
}
