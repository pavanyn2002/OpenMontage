"""Contract tests for the researched-documentary pipeline.

The pipeline's promise is: research -> sourced script -> fact-check before any
spend -> narration-first timing -> stock-first footage with a capped, labelled
AI fallback -> chapter rendering. These tests pin the parts of that promise that
live in the manifest, the artifact schema, and the director skills.
"""

from __future__ import annotations

from pathlib import Path

import jsonschema
import pytest
import yaml

from lib.pipeline_loader import get_stage_order, load_pipeline_readonly
from schemas.artifacts import ARTIFACT_NAMES, load_schema

ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = ROOT / "skills"
MANIFEST_PATH = ROOT / "pipeline_defs" / "researched-documentary.yaml"


@pytest.fixture(scope="module")
def manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def _skill_text(ref: str) -> str:
    return (SKILLS_DIR / f"{ref}.md").read_text(encoding="utf-8")


def test_manifest_validates_and_loads():
    loaded = load_pipeline_readonly("researched-documentary")

    assert loaded["name"] == "researched-documentary"


def test_stages_run_fact_check_and_narration_before_any_footage(manifest):
    order = get_stage_order(load_pipeline_readonly("researched-documentary"))

    assert order == [
        "research", "proposal", "script", "fact_check",
        "narration", "scene_plan", "assets", "edit", "compose",
    ]


def test_only_the_proposal_waits_for_a_human(manifest):
    gated = [s["name"] for s in manifest["stages"] if s.get("human_approval_default")]

    assert gated == ["proposal"]


def test_every_referenced_skill_exists(manifest):
    refs = set(manifest["required_skills"]) | {s["skill"] for s in manifest["stages"]}

    missing = [ref for ref in refs if not (SKILLS_DIR / f"{ref}.md").is_file()]

    assert not missing


def test_fact_check_report_is_a_registered_artifact():
    assert "fact_check_report" in ARTIFACT_NAMES


def test_fact_check_report_schema_accepts_a_passing_report():
    report = {
        "version": "1.0",
        "script_title": "The Week the Canal Stopped",
        "checked_at": "2026-12-12T10:00:00Z",
        "claims": [{
            "id": "c07",
            "section_id": "ch2_s3",
            "text": "The ship blocked the canal for six days.",
            "kind": "number",
            "verdict": "supported",
            "sources": [{
                "url": "https://example.org/report",
                "credibility": "primary_source",
                "supports": True,
                "excerpt": "refloated on 29 March, six days after it ran aground",
            }],
        }],
        "summary": {"total_claims": 1, "supported": 1, "changed": 0,
                    "unverifiable": 0, "passed": True},
    }

    jsonschema.validate(report, load_schema("fact_check_report"))


def test_fact_check_report_schema_rejects_unknown_verdicts():
    report = {
        "version": "1.0", "script_title": "t", "checked_at": "2026-12-12T10:00:00Z",
        "claims": [{"id": "c1", "section_id": "s1", "text": "x",
                    "verdict": "probably_fine", "sources": []}],
        "summary": {"total_claims": 1, "supported": 0, "changed": 0,
                    "unverifiable": 0, "passed": True},
    }

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(report, load_schema("fact_check_report"))


def test_generated_footage_never_stands_in_for_real_events():
    scene = _skill_text("pipelines/researched-documentary/scene-director")
    assets = _skill_text("pipelines/researched-documentary/asset-director")

    assert "must_be_authentic" in scene
    assert "must_be_authentic" in assets
    assert "No generated clip fills a `must_be_authentic` slot" in assets


def test_generated_footage_is_capped_and_disclosed():
    proposal = _skill_text("pipelines/researched-documentary/proposal-director")
    edit = _skill_text("pipelines/researched-documentary/edit-director")

    assert "Generated-footage cap" in proposal
    assert "AI-generated" in edit


def test_budget_refusal_falls_back_instead_of_retrying():
    assets = _skill_text("pipelines/researched-documentary/asset-director")

    assert "refused by the budget guard" in assets
    assert "Do not retry the same paid call" in assets


def test_compose_builds_one_audio_mix_and_renders_long_videos_by_chapter():
    compose = _skill_text("pipelines/researched-documentary/compose-director")

    assert "full_mix" in compose
    assert "chapter by chapter" in compose
    assert "render_runtime" in compose
