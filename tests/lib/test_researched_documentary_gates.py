"""Blocking quality gates for the researched-documentary pipeline.

Each stage gate is a pure function: artifacts (+ optional prior-stage context)
in, a list of human-readable violations out. ``write_checkpoint`` runs the gate
for ``status="completed"`` and refuses to persist the checkpoint on violations.
"""

from __future__ import annotations

import copy

import pytest
from tests.contracts.test_phase0_contracts import sample_artifact

from lib.checkpoint import CheckpointValidationError, init_project, write_checkpoint
from lib.gates import (
    STAGE_GATES,
    GateViolationError,
    enforce_stage_gate,
    run_stage_gate,
)
from lib.gates.researched_documentary import (
    build_context,
    check_assets,
    check_edit,
    check_fact_check,
    check_scene_plan,
    check_script,
)

PIPELINE = "researched-documentary"


# ---------------------------------------------------------------------------
# Fixtures (plain builders so each test can mutate its own copy)
# ---------------------------------------------------------------------------


def _words(n: int) -> str:
    return " ".join(["word"] * n)


def make_script() -> dict:
    """60s at 150 wpm -> 150 target words, split 50/50/50 over three sections."""
    return {
        "version": "1.0",
        "title": "The Canal",
        "total_duration_seconds": 60,
        "sections": [
            {"id": "ch1_s1", "text": _words(50), "start_seconds": 0, "end_seconds": 20},
            {"id": "ch1_s2", "text": _words(50), "start_seconds": 20, "end_seconds": 40},
            {"id": "ch2_s1", "text": _words(50), "start_seconds": 40, "end_seconds": 60},
        ],
        "metadata": {
            "words_per_minute": 150,
            "target_words": 150,
            "claims": [
                {"id": "c01", "section_id": "ch1_s1", "text": "word word", "source_url": "https://a.example/1"},
                {"id": "c02", "section_id": "ch2_s1", "text": "word", "source_url": "https://a.example/2"},
            ],
            "chapters": [
                {"id": "ch1", "title": "One", "section_ids": ["ch1_s1", "ch1_s2"]},
                {"id": "ch2", "title": "Two", "section_ids": ["ch2_s1"]},
            ],
        },
    }


def _claim(cid: str, verdict: str = "supported", **extra) -> dict:
    claim = {
        "id": cid,
        "section_id": "ch1_s1",
        "text": "word word",
        "verdict": verdict,
        "sources": [{"url": "https://a.example/1", "supports": True, "excerpt": "word word"}],
    }
    claim.update(extra)
    return claim


def make_report(claims: list[dict] | None = None, passed: bool = True) -> dict:
    claims = claims if claims is not None else [_claim("c01"), _claim("c02")]
    verdicts = [c["verdict"] for c in claims]
    return {
        "version": "1.0",
        "script_title": "The Canal",
        "checked_at": "2026-12-12T10:00:00Z",
        "claims": claims,
        "summary": {
            "total_claims": len(claims),
            "supported": verdicts.count("supported"),
            "changed": sum(verdicts.count(v) for v in ("corrected", "softened", "removed")),
            "unverifiable": verdicts.count("unverifiable"),
            "passed": passed,
        },
    }


def _scene(sid: str, start: float, end: float, kind: str = "broll") -> dict:
    return {"id": sid, "type": kind, "description": "ship", "start_seconds": start, "end_seconds": end}


def _slot(sid: str, scene_id: str, duration: float, **extra) -> dict:
    slot = {
        "slot_id": sid,
        "scene_id": scene_id,
        "narration": "line",
        "queries": ["ship canal aerial", "cargo ship"],
        "must_be_authentic": False,
        "fallback": "still_image",
        "duration_seconds": duration,
    }
    slot.update(extra)
    return slot


def make_scene_plan() -> dict:
    """Title card 0-4, then broll 4-30, 30-62 (60s narration + 2s tail)."""
    return {
        "version": "1.0",
        "scenes": [
            _scene("ch1_title", 0, 4, "text_card"),
            _scene("ch1_shot01", 4, 30),
            _scene("ch1_shot02", 30, 62),
        ],
        "metadata": {
            "slots": [
                _slot("s001", "ch1_shot01", 26, must_be_authentic=True),
                _slot("s002", "ch1_shot02", 32),
            ],
        },
    }


def _asset(aid: str, scene_id: str, **extra) -> dict:
    asset = {
        "id": aid,
        "type": "video",
        "path": f"assets/video/{aid}.mp4",
        "source_tool": "direct_clip_search",
        "scene_id": scene_id,
        "provider": "pexels",
        "original_url": f"https://pexels.example/{aid}",
        "license": "Pexels License",
        "duration_seconds": 30,
    }
    asset.update(extra)
    return asset


def make_manifest() -> dict:
    return {
        "version": "1.0",
        "assets": [
            {
                "id": "narr_ch1",
                "type": "narration",
                "path": "assets/narration/ch1.mp3",
                "source_tool": "tts_selector",
                "scene_id": "narration",
                "duration_seconds": 60,
            },
            _asset("clip_a", "ch1_shot01"),
            _asset("clip_b", "ch1_shot02"),
            _asset(
                "music_bed",
                "music",
                type="music",
                source_tool="pixabay_music",
                provider="pixabay",
                path="assets/music/bed.mp3",
            ),
        ],
        "metadata": {
            "narration_total_seconds": 60,
            "footage_stats": {"stock_seconds": 58, "generated_seconds": 0, "generated_cap_seconds": 6},
        },
    }


def make_edit() -> dict:
    return {
        "version": "1.0",
        "render_runtime": "remotion",
        "renderer_family": "documentary-montage",
        "cuts": [
            {"id": "k0", "source": "", "in_seconds": 0, "out_seconds": 4},
            {"id": "k1", "source": "clip_a", "in_seconds": 0.5, "out_seconds": 26.5},
            # 24s of source at 0.75 speed fills 32s on the timeline.
            {"id": "k2", "source": "clip_b", "in_seconds": 1, "out_seconds": 25, "speed": 0.75},
        ],
        "metadata": {
            "chapters": [
                {"id": "ch1", "title": "One", "first_cut": 0, "last_cut": 1},
                {"id": "ch2", "title": "Two", "first_cut": 2, "last_cut": 2},
            ],
        },
    }


def make_proposal() -> dict:
    proposal = sample_artifact("proposal_packet")
    proposal["production_plan"]["render_runtime"] = "remotion"
    proposal["production_plan"]["renderer_family"] = "documentary-montage"
    return proposal


def _has(violations: list[str], *needles: str) -> bool:
    return any(all(n in v for n in needles) for v in violations)


# ---------------------------------------------------------------------------
# script
# ---------------------------------------------------------------------------


class TestScriptGate:
    def test_valid_script_passes(self):
        assert check_script({"script": make_script()}) == []

    def test_word_count_more_than_10_percent_off_fails(self):
        script = make_script()
        script["sections"][0]["text"] = _words(10)  # 110 words vs 150

        violations = check_script({"script": script})

        assert _has(violations, "110", "150")

    def test_word_count_within_10_percent_passes(self):
        script = make_script()
        script["sections"][0]["text"] = _words(40)  # 140 vs 150 (6.7%)

        assert check_script({"script": script}) == []

    def test_target_falls_back_to_duration_times_wpm(self):
        script = make_script()
        del script["metadata"]["target_words"]
        script["metadata"]["words_per_minute"] = 100  # target 100, have 150

        violations = check_script({"script": script})

        assert _has(violations, "150", "100")

    def test_missing_word_target_is_a_violation(self):
        script = make_script()
        del script["metadata"]["target_words"]
        del script["metadata"]["words_per_minute"]

        assert _has(check_script({"script": script}), "target_words")

    def test_claim_without_source_url_fails(self):
        script = make_script()
        del script["metadata"]["claims"][1]["source_url"]

        assert _has(check_script({"script": script}), "c02", "source_url")

    def test_missing_claims_list_fails(self):
        script = make_script()
        del script["metadata"]["claims"]

        assert _has(check_script({"script": script}), "claims")

    def test_chapter_missing_a_section_fails(self):
        script = make_script()
        script["metadata"]["chapters"][0]["section_ids"] = ["ch1_s1"]

        assert _has(check_script({"script": script}), "ch1_s2")

    def test_chapter_duplicate_section_fails(self):
        script = make_script()
        script["metadata"]["chapters"][1]["section_ids"] = ["ch1_s2", "ch2_s1"]

        assert _has(check_script({"script": script}), "ch1_s2", "more than once")

    def test_chapters_out_of_order_fail(self):
        script = make_script()
        script["metadata"]["chapters"][0]["section_ids"] = ["ch1_s2", "ch1_s1"]

        assert _has(check_script({"script": script}), "order")

    def test_chapter_unknown_section_fails(self):
        script = make_script()
        script["metadata"]["chapters"][1]["section_ids"].append("ch9_s9")

        assert _has(check_script({"script": script}), "ch9_s9")

    def test_missing_chapters_fails(self):
        script = make_script()
        del script["metadata"]["chapters"]

        assert _has(check_script({"script": script}), "chapters")

    def test_missing_script_artifact_is_reported(self):
        assert _has(check_script({}), "script")


# ---------------------------------------------------------------------------
# fact_check
# ---------------------------------------------------------------------------


class TestFactCheckGate:
    def test_valid_report_passes(self):
        violations = check_fact_check(
            {"fact_check_report": make_report()}, {"script": make_script()}
        )

        assert violations == []

    def test_passed_false_fails(self):
        violations = check_fact_check({"fact_check_report": make_report(passed=False)})

        assert _has(violations, "passed")

    def test_script_claim_missing_from_report_fails(self):
        report = make_report([_claim("c01")])

        violations = check_fact_check({"fact_check_report": report}, {"script": make_script()})

        assert _has(violations, "c02")

    def test_claim_coverage_skipped_without_script(self):
        report = make_report([_claim("c01")])

        assert check_fact_check({"fact_check_report": report}) == []

    def test_claims_added_in_revised_script_must_be_in_report(self):
        revised = make_script()
        revised["metadata"]["claims"].append(
            {"id": "c03", "section_id": "ch1_s2", "text": "word", "source_url": "https://a.example/3"}
        )

        violations = check_fact_check({"fact_check_report": make_report(), "script": revised})

        assert _has(violations, "c03")

    def test_supported_claim_without_excerpt_fails(self):
        claim = _claim("c01")
        claim["sources"] = [{"url": "https://a.example/1", "supports": True}]

        violations = check_fact_check({"fact_check_report": make_report([claim, _claim("c02")])})

        assert _has(violations, "c01", "excerpt")

    def test_summary_counts_must_match_claims(self):
        report = make_report()
        report["summary"]["supported"] = 1

        assert _has(check_fact_check({"fact_check_report": report}), "supported")

    def test_corrected_claim_must_appear_in_revised_script(self):
        revised = make_script()
        claim = _claim("c01", verdict="corrected", revised_text="seven days")
        report = make_report([claim, _claim("c02")])

        violations = check_fact_check({"fact_check_report": report, "script": revised})

        assert _has(violations, "c01", "revised")

    def test_corrected_claim_present_in_revised_script_passes(self):
        revised = make_script()
        revised["sections"][0]["text"] = _words(48) + " Seven days."
        claim = _claim("c01", verdict="corrected", revised_text="seven days")
        report = make_report([claim, _claim("c02")])

        assert check_fact_check({"fact_check_report": report, "script": revised}) == []

    def test_changed_claims_require_the_revised_script(self):
        claim = _claim("c01", verdict="softened", revised_text="about six days")
        report = make_report([claim, _claim("c02")])

        violations = check_fact_check({"fact_check_report": report})

        assert _has(violations, "revised script")


# ---------------------------------------------------------------------------
# scene_plan
# ---------------------------------------------------------------------------


class TestScenePlanGate:
    def test_valid_plan_passes(self):
        violations = check_scene_plan(
            {"scene_plan": make_scene_plan()}, {"narration_total_seconds": 60}
        )

        assert violations == []

    def test_gap_between_scenes_fails(self):
        plan = make_scene_plan()
        plan["scenes"][2]["start_seconds"] = 31

        assert _has(check_scene_plan({"scene_plan": plan}), "gap")

    def test_overlap_between_scenes_fails(self):
        plan = make_scene_plan()
        plan["scenes"][2]["start_seconds"] = 29

        assert _has(check_scene_plan({"scene_plan": plan}), "overlap")

    def test_small_rounding_is_tolerated(self):
        plan = make_scene_plan()
        plan["scenes"][2]["start_seconds"] = 30.04

        assert check_scene_plan({"scene_plan": plan}) == []

    def test_first_scene_must_start_at_zero(self):
        plan = make_scene_plan()
        plan["scenes"][0]["start_seconds"] = 1

        assert _has(check_scene_plan({"scene_plan": plan}), "0")

    def test_plan_ending_before_narration_fails(self):
        violations = check_scene_plan(
            {"scene_plan": make_scene_plan()}, {"narration_total_seconds": 70}
        )

        assert _has(violations, "narration")

    def test_broll_slot_needs_two_to_three_queries(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][1]["queries"] = ["only one"]

        assert _has(check_scene_plan({"scene_plan": plan}), "s002", "queries")

    def test_broll_slot_with_four_queries_fails(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][1]["queries"] = ["a", "b", "c", "d"]

        assert _has(check_scene_plan({"scene_plan": plan}), "s002", "queries")

    def test_broll_scene_without_slot_fails(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"].pop()

        assert _has(check_scene_plan({"scene_plan": plan}), "ch1_shot02")

    def test_authentic_slot_cannot_fall_back_to_generated(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][0]["fallback"] = "generated"

        assert _has(check_scene_plan({"scene_plan": plan}), "s001", "must_be_authentic")

    def test_invalid_fallback_fails(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][1]["fallback"] = "freeze_frame"

        assert _has(check_scene_plan({"scene_plan": plan}), "s002", "fallback")

    def test_generated_seconds_over_default_cap_fails(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][1]["fallback"] = "generated"  # 32s of 62s > 10%

        assert _has(check_scene_plan({"scene_plan": plan}), "generated", "cap")

    def test_generated_seconds_under_explicit_cap_passes(self):
        plan = make_scene_plan()
        plan["metadata"]["slots"][1]["fallback"] = "generated"

        violations = check_scene_plan({"scene_plan": plan}, {"generated_cap_seconds": 40})

        assert violations == []


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------


def _assets_context() -> dict:
    return {"slots": make_scene_plan()["metadata"]["slots"], "narration_total_seconds": 60}


class TestAssetsGate:
    def test_valid_manifest_passes(self):
        assert check_assets({"asset_manifest": make_manifest()}, _assets_context()) == []

    def test_generated_clip_on_authentic_slot_fails(self):
        manifest = make_manifest()
        manifest["assets"][1].update(subtype="ai_generated", source_tool="video_selector", provider="veo")

        violations = check_assets({"asset_manifest": manifest}, _assets_context())

        assert _has(violations, "clip_a", "must_be_authentic")

    def test_generated_clip_on_authentic_slot_skipped_without_slots(self):
        manifest = make_manifest()
        manifest["assets"][1].update(subtype="ai_generated", duration_seconds=4)
        manifest["metadata"]["footage_stats"]["generated_seconds"] = 4

        violations = check_assets({"asset_manifest": manifest}, {"generated_cap_seconds": 6})

        assert not _has(violations, "must_be_authentic")

    def test_generated_seconds_over_cap_fails(self):
        manifest = make_manifest()
        manifest["metadata"]["footage_stats"]["generated_seconds"] = 12

        violations = check_assets({"asset_manifest": manifest}, _assets_context())

        assert _has(violations, "12", "cap")

    def test_under_reported_generated_seconds_still_count(self):
        manifest = make_manifest()
        # Non-authentic 32s slot filled by a generated clip, stats claim 0s.
        manifest["assets"][2].update(subtype="ai_generated", source_tool="video_selector", provider="veo")

        violations = check_assets({"asset_manifest": manifest}, _assets_context())

        assert _has(violations, "32", "cap")

    def test_stock_asset_without_license_fails(self):
        manifest = make_manifest()
        del manifest["assets"][1]["license"]

        violations = check_assets({"asset_manifest": manifest}, _assets_context())

        assert _has(violations, "clip_a", "license")

    def test_generated_asset_needs_provider_but_no_url(self):
        manifest = make_manifest()
        gen = manifest["assets"][2]
        gen.update(subtype="ai_generated", source_tool="video_selector", duration_seconds=3)
        for key in ("original_url", "license", "provider"):
            gen.pop(key)
        manifest["metadata"]["footage_stats"]["generated_seconds"] = 3
        context = {"generated_cap_seconds": 6}

        violations = check_assets({"asset_manifest": manifest}, context)

        assert violations == [v for v in violations if "provider" in v]
        assert _has(violations, "clip_b", "provider")

    def test_narration_is_exempt_from_provenance(self):
        manifest = make_manifest()
        assert "provider" not in manifest["assets"][0]

        assert check_assets({"asset_manifest": manifest}, _assets_context()) == []

    def test_local_music_library_needs_only_license(self):
        manifest = make_manifest()
        music = manifest["assets"][3]
        music.update(source_tool="music_library")
        music.pop("provider")
        music.pop("original_url")

        assert check_assets({"asset_manifest": manifest}, _assets_context()) == []

    def test_footage_stats_required(self):
        manifest = make_manifest()
        del manifest["metadata"]["footage_stats"]

        assert _has(check_assets({"asset_manifest": manifest}), "footage_stats")


# ---------------------------------------------------------------------------
# edit
# ---------------------------------------------------------------------------


def _edit_context(**overrides) -> dict:
    context = {
        "proposal_packet": make_proposal(),
        "narration_total_seconds": 60,
        "timeline_end_seconds": 62,
        "asset_manifest": make_manifest(),
    }
    context.update(overrides)
    return context


class TestEditGate:
    def test_valid_edit_passes(self):
        assert check_edit({"edit_decisions": make_edit()}, _edit_context()) == []

    def test_missing_renderer_family_fails(self):
        edit = make_edit()
        del edit["renderer_family"]

        assert _has(check_edit({"edit_decisions": edit}), "renderer_family")

    def test_runtime_must_match_proposal(self):
        edit = make_edit()
        edit["render_runtime"] = "hyperframes"

        violations = check_edit({"edit_decisions": edit}, _edit_context())

        assert _has(violations, "render_runtime", "hyperframes", "remotion")

    def test_cut_total_far_from_timeline_fails(self):
        edit = make_edit()
        edit["cuts"][2]["speed"] = 1.0  # 24s instead of 32s -> total 54s

        violations = check_edit({"edit_decisions": edit}, _edit_context())

        assert _has(violations, "54")

    @staticmethod
    def _with_end_card(seconds: float) -> dict:
        edit = make_edit()
        edit["cuts"].append({"id": "k3", "type": "text_card", "source": "",
                             "text": "Some footage in this video is AI-generated.",
                             "in_seconds": 0, "out_seconds": seconds})
        edit["metadata"]["chapters"][1]["last_cut"] = 3
        return edit

    def test_closing_disclosure_card_is_allowed_past_the_timeline(self):
        # edit-director asks for a final AI-disclosure text card; it has no
        # scene in the scene plan, so it must not count against the timeline.
        edit = self._with_end_card(3)

        assert check_edit({"edit_decisions": edit}, _edit_context()) == []
        context = _edit_context()
        del context["timeline_end_seconds"]
        assert check_edit({"edit_decisions": edit}, context) == []

    def test_long_closing_card_still_counts(self):
        edit = self._with_end_card(12)

        assert _has(check_edit({"edit_decisions": edit}, _edit_context()), "74")

    def test_cut_total_checked_against_narration_plus_tail(self):
        context = _edit_context()
        del context["timeline_end_seconds"]

        assert check_edit({"edit_decisions": make_edit()}, context) == []

    def test_cut_total_too_long_for_narration_plus_tail_fails(self):
        context = _edit_context(narration_total_seconds=50)
        del context["timeline_end_seconds"]

        assert _has(check_edit({"edit_decisions": make_edit()}, context), "62")

    def test_overlay_cuts_do_not_count_toward_timeline(self):
        edit = make_edit()
        edit["cuts"].append(
            {"id": "ov", "source": "logo", "in_seconds": 0, "out_seconds": 5, "layer": "overlay"}
        )
        edit["metadata"]["chapters"][1]["last_cut"] = 3

        assert check_edit({"edit_decisions": edit}, _edit_context()) == []

    def test_chapters_must_cover_every_cut(self):
        edit = make_edit()
        edit["metadata"]["chapters"] = [{"id": "ch1", "title": "One", "first_cut": 0, "last_cut": 1}]

        assert _has(check_edit({"edit_decisions": edit}), "2")

    def test_overlapping_chapters_fail(self):
        edit = make_edit()
        edit["metadata"]["chapters"][1]["first_cut"] = 1

        assert _has(check_edit({"edit_decisions": edit}), "overlap")

    def test_missing_chapters_fail(self):
        edit = make_edit()
        del edit["metadata"]["chapters"]

        assert _has(check_edit({"edit_decisions": edit}), "chapters")

    def test_ai_footage_requires_disclosure_flag(self):
        manifest = make_manifest()
        manifest["assets"][2]["subtype"] = "ai_generated"

        violations = check_edit({"edit_decisions": make_edit()}, _edit_context(asset_manifest=manifest))

        assert _has(violations, "contains_ai_generated_footage")

    def test_ai_footage_with_disclosure_flag_passes(self):
        manifest = make_manifest()
        manifest["assets"][2]["subtype"] = "ai_generated"
        edit = make_edit()
        edit["metadata"]["contains_ai_generated_footage"] = True

        assert check_edit({"edit_decisions": edit}, _edit_context(asset_manifest=manifest)) == []


    # --- motion mix ---------------------------------------------------------

    @staticmethod
    def _slideshow() -> dict:
        """The first real run: one clip, then a run of stills."""
        edit = make_edit()
        edit["cuts"] = [
            {"id": "k0", "source": "", "in_seconds": 0, "out_seconds": 4},
            {"id": "k1", "source": "clip_a", "in_seconds": 0, "out_seconds": 10},
            *({"id": f"s{i}", "source": f"assets/images/s{i}.jpg", "in_seconds": 0, "out_seconds": 6}
              for i in range(8)),
        ]
        edit["metadata"]["chapters"] = [{"id": "ch1", "title": "One", "first_cut": 0, "last_cut": 9}]
        return edit

    def test_slideshow_edit_fails_the_motion_mix(self):
        violations = check_edit({"edit_decisions": self._slideshow()}, _edit_context())

        assert _has(violations, "17%", "60%")
        assert _has(violations, "8 stills in a row")

    def test_proposal_can_relax_the_motion_mix(self):
        proposal = make_proposal()
        proposal.setdefault("metadata", {})["motion_mix"] = {"min_motion_ratio": 0.1, "max_consecutive_stills": 8}

        violations = check_edit({"edit_decisions": self._slideshow()}, _edit_context(proposal_packet=proposal))

        assert not _has(violations, "footage time moves")
        assert not _has(violations, "in a row")

    # --- diagram facts --------------------------------------------------------

    @staticmethod
    def _with_diagram(diagram: dict) -> dict:
        edit = make_edit()
        edit["cuts"].append({"id": "dg", "type": "diagram", "source": "", "diagram": diagram,
                             "in_seconds": 0, "out_seconds": 0.4})
        edit["metadata"]["chapters"][1]["last_cut"] = 3
        return edit

    def test_diagram_number_backed_by_the_script_passes(self):
        script = {"sections": [{"id": "s1", "text": "Voyager 1 was launched in 1977."}]}
        edit = self._with_diagram({"type": "timeline", "events": [{"year": 1977, "label": "Launch"}]})

        assert check_edit({"edit_decisions": edit}, _edit_context(script=script)) == []

    def test_diagram_number_nobody_checked_fails(self):
        script = {"sections": [{"id": "s1", "text": "Voyager 1 was launched in 1977."}]}
        edit = self._with_diagram({"type": "counter", "from": 0, "to": 24, "suffix": " billion km"})

        violations = check_edit({"edit_decisions": edit}, _edit_context(script=script))

        assert _has(violations, "diagram cut dg", "24 billion")

# ---------------------------------------------------------------------------
# Context building + registry
# ---------------------------------------------------------------------------


class TestContextAndRegistry:
    def test_build_context_derives_prior_stage_inputs(self):
        plan = make_scene_plan()
        proposal = make_proposal()
        proposal["metadata"] = {"generated_cap_seconds": 9}

        context = build_context(
            {"script": make_script(), "proposal_packet": proposal,
             "asset_manifest": make_manifest(), "scene_plan": plan}
        )

        assert context["narration_total_seconds"] == 60
        assert context["timeline_end_seconds"] == 62
        assert context["generated_cap_seconds"] == 9
        assert context["slots"] == plan["metadata"]["slots"]
        assert context["script"]["title"] == "The Canal"

    def test_narration_total_falls_back_to_narration_asset_durations(self):
        manifest = make_manifest()
        del manifest["metadata"]["narration_total_seconds"]

        assert build_context({"asset_manifest": manifest})["narration_total_seconds"] == 60

    def test_only_researched_documentary_is_registered(self):
        assert set(STAGE_GATES) == {PIPELINE}
        assert set(STAGE_GATES[PIPELINE]) == {"script", "fact_check", "scene_plan", "assets", "edit"}

    def test_unregistered_pipeline_or_stage_has_no_violations(self):
        assert run_stage_gate("explainer", "script", {}) == []
        assert run_stage_gate(PIPELINE, "compose", {}) == []

    def test_enforce_raises_with_every_violation_listed(self):
        script = make_script()
        del script["metadata"]["claims"][0]["source_url"]
        del script["metadata"]["chapters"]

        with pytest.raises(GateViolationError) as excinfo:
            enforce_stage_gate(PIPELINE, "script", {"script": script})

        err = excinfo.value
        assert isinstance(err, CheckpointValidationError)
        assert err.stage == "script" and len(err.violations) == 2
        assert "c01" in str(err) and "chapters" in str(err)


# ---------------------------------------------------------------------------
# write_checkpoint integration
# ---------------------------------------------------------------------------


@pytest.fixture()
def project(tmp_path):
    init_project("doc", title="Doc", pipeline_type=PIPELINE, pipeline_dir=tmp_path)
    write_checkpoint(tmp_path, "doc", "research", "completed",
                     {"research_brief": sample_artifact("research_brief")})
    write_checkpoint(tmp_path, "doc", "proposal", "completed",
                     {"proposal_packet": make_proposal()}, human_approved=True)
    return tmp_path


class TestWriteCheckpointGate:
    def test_failing_gate_blocks_the_write(self, project):
        script = make_script()
        del script["metadata"]["claims"][0]["source_url"]

        with pytest.raises(GateViolationError, match="c01"):
            write_checkpoint(project, "doc", "script", "completed", {"script": script})

        assert not (project / "doc" / "checkpoint_script.json").exists()

    def test_passing_gate_writes(self, project):
        path = write_checkpoint(project, "doc", "script", "completed", {"script": make_script()})

        assert path.exists()

    def test_in_progress_is_not_gated(self, project):
        script = make_script()
        del script["metadata"]["chapters"]

        path = write_checkpoint(project, "doc", "script", "in_progress", {"script": script})

        assert path.exists()

    def test_gate_reads_prior_stage_artifacts_as_context(self, project):
        write_checkpoint(project, "doc", "script", "completed", {"script": make_script()})
        report = make_report([_claim("c01")])  # c02 from the script is missing

        with pytest.raises(GateViolationError, match="c02"):
            write_checkpoint(project, "doc", "fact_check", "completed", {"fact_check_report": report})

        assert not (project / "doc" / "checkpoint_fact_check.json").exists()

    def test_other_pipelines_are_not_gated(self, tmp_path):
        init_project("smoke", title="Smoke", pipeline_type="framework-smoke", pipeline_dir=tmp_path)
        brief = copy.deepcopy(sample_artifact("research_brief"))

        path = write_checkpoint(
            tmp_path, "smoke", "research", "completed", {"research_brief": brief}, human_approved=True
        )

        assert path.exists()
