"""Unit tests for lib.eval.documentary_scorecard.

Every test builds a fake project directory in tmp_path. ffprobe is replaced
with a stub so these run without ffmpeg; the real probe is exercised by
tests/e2e/test_documentary_smoke.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lib.eval import documentary_scorecard as sc
from lib.eval.documentary_scorecard import compare_scorecards, score_project

METRIC_KEYS = {
    "fact_check_pass_rate",
    "claims_total",
    "clip_match_mean",
    "generated_ratio",
    "duration_error_seconds",
    "rendered_duration_seconds",
    "planned_duration_seconds",
    "render_success",
    "cost_usd",
    "cost_per_minute",
    "wall_time_seconds",
}


# ---------------------------------------------------------------- helpers


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _checkpoint(project: Path, stage: str, artifacts: dict, timestamp: str) -> None:
    _write_json(
        project / f"checkpoint_{stage}.json",
        {
            "version": "1.0",
            "project_id": project.name,
            "pipeline_type": "researched-documentary",
            "stage": stage,
            "status": "completed",
            "timestamp": timestamp,
            "artifacts": artifacts,
        },
    )


def _claim(i: int, verdict: str) -> dict:
    return {
        "id": f"c{i}",
        "section_id": "s1",
        "text": f"claim {i}",
        "verdict": verdict,
        "sources": [],
    }


def _fact_check(verdicts: list[str]) -> dict:
    return {
        "version": "1.0",
        "script_title": "t",
        "checked_at": "2026-01-01T00:00:00Z",
        "claims": [_claim(i, v) for i, v in enumerate(verdicts)],
        "summary": {
            "total_claims": len(verdicts),
            "supported": verdicts.count("supported"),
            "changed": 0,
            "unverifiable": verdicts.count("unverifiable"),
            "passed": True,
        },
    }


def _asset(asset_id: str, type_: str, **extra) -> dict:
    return {
        "id": asset_id,
        "type": type_,
        "path": f"assets/{asset_id}",
        "source_tool": "test",
        "scene_id": "s1",
        **extra,
    }


def _manifest(assets: list[dict], **metadata) -> dict:
    return {"version": "1.0", "assets": assets, "metadata": metadata}


def _render_artifacts(project: Path, review_status: str = "pass") -> dict:
    out = project / "renders" / "final.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"not really a video")
    return {
        "render_report": {
            "version": "1.0",
            "outputs": [
                {
                    "path": "renders/final.mp4",
                    "format": "mp4",
                    "resolution": "1920x1080",
                    "duration_seconds": 60.0,
                }
            ],
        },
        "final_review": {
            "version": "1.0",
            "output_path": str(out),
            "status": review_status,
            "checks": {},
        },
    }


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    path = tmp_path / "projects" / "demo"
    path.mkdir(parents=True)
    return path


@pytest.fixture()
def fake_probe(monkeypatch: pytest.MonkeyPatch):
    durations: dict[str, float] = {}

    def probe(path: Path) -> float | None:
        return durations.get(Path(path).name)

    monkeypatch.setattr(sc, "probe_duration", probe)
    return durations


# ---------------------------------------------------------------- robustness


def test_empty_project_returns_all_metrics_none(project: Path, fake_probe) -> None:
    result = score_project(project)

    assert set(result["metrics"]) == METRIC_KEYS
    assert all(value is None for value in result["metrics"].values())
    assert result["overall"] is None
    assert result["project_id"] == "demo"
    assert all(t["passed"] is None for t in result["thresholds"].values())


def test_missing_project_dir_does_not_crash(tmp_path: Path, fake_probe) -> None:
    result = score_project(tmp_path / "nope")

    assert result["overall"] is None


def test_corrupt_checkpoint_is_skipped(project: Path, fake_probe) -> None:
    (project / "checkpoint_script.json").write_text("{not json", encoding="utf-8")
    _checkpoint(
        project,
        "fact_check",
        {"fact_check_report": _fact_check(["supported"])},
        "2026-01-01T00:00:00+00:00",
    )

    result = score_project(project)

    assert result["metrics"]["fact_check_pass_rate"] == 1.0


def test_malformed_artifact_values_do_not_crash(project: Path, fake_probe) -> None:
    _checkpoint(
        project,
        "assets",
        {
            "asset_manifest": {"assets": "oops", "metadata": {"footage_stats": "x"}},
            "fact_check_report": {"claims": [None, 3]},
        },
        "garbage-timestamp",
    )
    _write_json(project / "cost_log.json", {"budget_spent_usd": "lots"})

    result = score_project(project)

    assert result["metrics"]["clip_match_mean"] is None
    assert result["metrics"]["cost_usd"] is None


# ---------------------------------------------------------------- fact check


def test_fact_check_pass_rate_counts_supported_and_hedged(project: Path, fake_probe) -> None:
    verdicts = ["supported", "supported", "supported", "unverifiable", "corrected"]
    _checkpoint(
        project, "fact_check", {"fact_check_report": _fact_check(verdicts)}, "2026-01-01T00:00:00Z"
    )

    metrics = score_project(project)["metrics"]

    assert metrics["fact_check_pass_rate"] == pytest.approx(0.8)
    assert metrics["claims_total"] == 5


def test_fact_check_falls_back_to_summary_counts(project: Path, fake_probe) -> None:
    report = {
        "summary": {"total_claims": 10, "supported": 7, "changed": 2, "unverifiable": 1}
    }
    _checkpoint(project, "fact_check", {"fact_check_report": report}, "2026-01-01T00:00:00Z")

    metrics = score_project(project)["metrics"]

    assert metrics["fact_check_pass_rate"] == pytest.approx(0.8)
    assert metrics["claims_total"] == 10


# ---------------------------------------------------------------- footage


def test_clip_match_mean_uses_footage_assets_only(project: Path, fake_probe) -> None:
    manifest = _manifest(
        [
            _asset("v1", "video", quality_score=0.8),
            _asset("v2", "video", quality_score=0.6),
            _asset("i1", "image"),  # no score: ignored
            _asset("n1", "narration", quality_score=0.1),
            _asset("m1", "music", quality_score=0.1),
        ]
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")

    assert score_project(project)["metrics"]["clip_match_mean"] == pytest.approx(0.7)


def test_generated_ratio_prefers_footage_stats(project: Path, fake_probe) -> None:
    manifest = _manifest(
        [_asset("v1", "video", subtype="ai_generated", duration_seconds=50.0)],
        footage_stats={
            "stock_seconds": 70.0,
            "still_seconds": 10.0,
            "text_card_seconds": 5.0,
            "generated_seconds": 20.0,
        },
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")

    assert score_project(project)["metrics"]["generated_ratio"] == pytest.approx(0.2)


def test_generated_ratio_falls_back_to_asset_durations(project: Path, fake_probe) -> None:
    manifest = _manifest(
        [
            _asset("v1", "video", subtype="stock", duration_seconds=30.0),
            _asset("v2", "video", subtype="ai_generated", duration_seconds=10.0),
            _asset("n1", "narration", duration_seconds=40.0),
        ]
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")

    assert score_project(project)["metrics"]["generated_ratio"] == pytest.approx(0.25)


def test_later_checkpoint_manifest_overrides_earlier(project: Path, fake_probe) -> None:
    early = _manifest([_asset("n1", "narration", duration_seconds=60.0)], narration_total_seconds=60.0)
    late = _manifest(
        [_asset("n1", "narration", duration_seconds=60.0), _asset("v1", "video", quality_score=0.9)],
        narration_total_seconds=60.0,
    )
    _checkpoint(project, "narration", {"asset_manifest": early}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "assets", {"asset_manifest": late}, "2026-01-01T00:10:00Z")

    assert score_project(project)["metrics"]["clip_match_mean"] == pytest.approx(0.9)


# ---------------------------------------------------------------- render


def test_render_success_and_duration_error(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 60.6
    manifest = _manifest([_asset("n1", "narration", duration_seconds=60.0)], narration_total_seconds=60.0)
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:30:00Z")

    metrics = score_project(project)["metrics"]

    assert metrics["render_success"] is True
    assert metrics["rendered_duration_seconds"] == pytest.approx(60.6)
    assert metrics["planned_duration_seconds"] == pytest.approx(60.0)
    assert metrics["duration_error_seconds"] == pytest.approx(0.6)


def test_planned_duration_uses_edit_timeline_including_tail(project: Path, fake_probe) -> None:
    # The edit adds a 1.5s tail after the narration (and speed-adjusted cuts);
    # the render is judged against what the edit planned, not narration alone.
    fake_probe["final.mp4"] = 61.6
    manifest = _manifest([_asset("n1", "narration", duration_seconds=60.0)], narration_total_seconds=60.0)
    edit = {
        "version": "1.0",
        "cuts": [
            {"id": "a", "source": "x", "in_seconds": 0, "out_seconds": 30},
            {"id": "b", "source": "y", "in_seconds": 0, "out_seconds": 24, "speed": 0.75},
            {"id": "o", "source": "z", "in_seconds": 0, "out_seconds": 9, "layer": "overlay"},
        ],
    }
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "edit", {"edit_decisions": edit}, "2026-01-01T00:20:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:30:00Z")

    metrics = score_project(project)["metrics"]

    assert metrics["planned_duration_seconds"] == pytest.approx(62.0)
    assert metrics["duration_error_seconds"] == pytest.approx(0.4)


def test_planned_duration_falls_back_to_narration_asset_sum(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 50.0
    manifest = _manifest(
        [
            _asset("n1", "narration", duration_seconds=30.0),
            _asset("n2", "narration", duration_seconds=22.0),
        ]
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:30:00Z")

    assert score_project(project)["metrics"]["duration_error_seconds"] == pytest.approx(2.0)


def test_render_fails_when_review_not_pass(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 60.0
    _checkpoint(project, "compose", _render_artifacts(project, "revise"), "2026-01-01T00:00:00Z")

    assert score_project(project)["metrics"]["render_success"] is False


def test_render_fails_when_output_missing(project: Path, fake_probe) -> None:
    artifacts = _render_artifacts(project)
    (project / "renders" / "final.mp4").unlink()
    _checkpoint(project, "compose", artifacts, "2026-01-01T00:00:00Z")

    metrics = score_project(project)["metrics"]

    assert metrics["render_success"] is False
    assert metrics["rendered_duration_seconds"] is None


def test_render_report_duration_used_when_probe_unavailable(project: Path, fake_probe) -> None:
    manifest = _manifest([], narration_total_seconds=59.0)
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:30:00Z")

    metrics = score_project(project)["metrics"]

    assert metrics["rendered_duration_seconds"] == pytest.approx(60.0)
    assert metrics["duration_error_seconds"] == pytest.approx(1.0)


def test_artifacts_dir_files_are_read(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 60.0
    for name, data in _render_artifacts(project).items():
        _write_json(project / "artifacts" / f"{name}.json", data)

    assert score_project(project)["metrics"]["render_success"] is True


# ---------------------------------------------------------------- cost and time


def test_cost_and_cost_per_minute(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 120.0
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:00:00Z")
    _write_json(
        project / "cost_log.json",
        {"version": "1.0", "budget_spent_usd": 2.5, "entries": []},
    )

    metrics = score_project(project)["metrics"]

    assert metrics["cost_usd"] == pytest.approx(2.5)
    assert metrics["cost_per_minute"] == pytest.approx(1.25)


def test_cost_falls_back_to_completed_entries(project: Path, fake_probe) -> None:
    entries = [
        {"id": "1", "status": "completed", "actual_usd": 0.4},
        {"id": "2", "status": "failed", "actual_usd": 9.0},
        {"id": "3", "status": "completed", "actual_usd": 0.1},
    ]
    _write_json(project / "cost_log.json", {"version": "1.0", "entries": entries})

    metrics = score_project(project)["metrics"]

    assert metrics["cost_usd"] == pytest.approx(0.5)
    assert metrics["cost_per_minute"] is None  # no duration known


def test_wall_time_spans_first_to_last_checkpoint_including_history(
    project: Path, fake_probe
) -> None:
    _checkpoint(project, "research", {}, "2026-01-01T00:10:00+00:00")
    _checkpoint(project, "compose", {}, "2026-01-01T01:00:00Z")
    _write_json(
        project / "history" / "checkpoint_research_old.json",
        {"stage": "research", "timestamp": "2026-01-01T00:00:00+00:00", "artifacts": {}},
    )

    assert score_project(project)["metrics"]["wall_time_seconds"] == pytest.approx(3600.0)


def test_pipeline_dir_locates_project_by_id(tmp_path: Path, fake_probe) -> None:
    root = tmp_path / "elsewhere"
    project = root / "demo"
    project.mkdir(parents=True)
    _checkpoint(
        project, "fact_check", {"fact_check_report": _fact_check(["supported"])}, "2026-01-01T00:00:00Z"
    )

    result = score_project(Path("demo"), pipeline_dir=root)

    assert result["metrics"]["fact_check_pass_rate"] == 1.0


# ---------------------------------------------------------------- overall + thresholds


def _perfect_project(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 60.0
    manifest = _manifest(
        [_asset("v1", "video", quality_score=1.0, subtype="stock", duration_seconds=60.0)],
        narration_total_seconds=60.0,
        footage_stats={"stock_seconds": 60.0, "generated_seconds": 0.0},
    )
    _checkpoint(
        project,
        "fact_check",
        {"fact_check_report": _fact_check(["supported"] * 4)},
        "2026-01-01T00:00:00Z",
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:20:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:40:00Z")
    _write_json(project / "cost_log.json", {"version": "1.0", "budget_spent_usd": 0.2, "entries": []})


def test_perfect_project_scores_ten_and_passes_every_threshold(project: Path, fake_probe) -> None:
    _perfect_project(project, fake_probe)

    result = score_project(project)

    assert result["overall"] == pytest.approx(10.0)
    assert all(t["passed"] is True for t in result["thresholds"].values()), result["thresholds"]
    assert result["missing"] == []


def test_weights_sum_to_one() -> None:
    assert sum(sc.WEIGHTS.values()) == pytest.approx(1.0)


def test_overall_renormalises_over_available_metrics(project: Path, fake_probe) -> None:
    _checkpoint(
        project,
        "fact_check",
        {"fact_check_report": _fact_check(["supported", "corrected"])},
        "2026-01-01T00:00:00Z",
    )

    result = score_project(project)

    assert result["overall"] == pytest.approx(5.0)
    assert "render_success" in result["missing"]


def test_failed_render_lowers_overall_and_fails_threshold(project: Path, fake_probe) -> None:
    _perfect_project(project, fake_probe)
    _checkpoint(project, "compose", _render_artifacts(project, "fail"), "2026-01-01T00:40:00Z")

    result = score_project(project)

    assert result["thresholds"]["render_success"]["passed"] is False
    assert result["overall"] == pytest.approx(10.0 * (1 - sc.WEIGHTS["render_success"]))


def test_threshold_failures_reported(project: Path, fake_probe) -> None:
    fake_probe["final.mp4"] = 65.0
    manifest = _manifest(
        [_asset("v1", "video", quality_score=0.19)],
        narration_total_seconds=60.0,
        footage_stats={"stock_seconds": 30.0, "generated_seconds": 30.0},
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")
    _checkpoint(project, "compose", _render_artifacts(project), "2026-01-01T00:30:00Z")

    thresholds = score_project(project)["thresholds"]

    assert thresholds["clip_match_mean"]["passed"] is False
    assert thresholds["generated_ratio"]["passed"] is False
    assert thresholds["duration_error_seconds"]["passed"] is False
    assert thresholds["render_success"]["passed"] is True


# ---------------------------------------------------------------- compare


def test_compare_scorecards_reports_numeric_deltas() -> None:
    a = {"overall": 6.0, "metrics": {"cost_usd": 2.0, "render_success": False, "claims_total": None}}
    b = {"overall": 7.5, "metrics": {"cost_usd": 1.5, "render_success": True, "claims_total": 12}}

    deltas = compare_scorecards(a, b)

    assert deltas["overall"] == {"a": 6.0, "b": 7.5, "delta": pytest.approx(1.5)}
    assert deltas["cost_usd"]["delta"] == pytest.approx(-0.5)
    assert deltas["render_success"] == {"a": False, "b": True, "delta": None}
    assert deltas["claims_total"]["delta"] is None


def test_clip_match_uses_footage_match_clip_scale(project: Path, fake_probe) -> None:
    # asset-director records footage_match's raw CLIP cosine as quality_score;
    # footage_match accepts at 0.22 and good matches sit around 0.25-0.35.
    manifest = _manifest([_asset("v1", "video", quality_score=0.27), _asset("v2", "video", quality_score=0.29)])
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:00:00Z")

    result = score_project(project)

    assert result["thresholds"]["clip_match_mean"]["passed"] is True
    assert sc._subscores(result["metrics"])["clip_match_mean"] == pytest.approx((0.28 - 0.18) / (0.30 - 0.18))


# ---------------------------------------------------------------- coverage (missing evidence)


def _perfect_but_clip_unmeasured(project: Path, fake_probe) -> None:
    _perfect_project(project, fake_probe)
    manifest = _manifest(
        [_asset("v1", "video", subtype="stock", duration_seconds=60.0)],  # no quality_score
        narration_total_seconds=60.0,
        footage_stats={"stock_seconds": 60.0, "generated_seconds": 0.0},
    )
    _checkpoint(project, "assets", {"asset_manifest": manifest}, "2026-01-01T00:20:00Z")


def test_unmeasured_metric_marks_overall_partial(project: Path, fake_probe) -> None:
    _perfect_but_clip_unmeasured(project, fake_probe)

    result = score_project(project)

    # overall keeps its meaning (renormalised over measured metrics) ...
    assert result["overall"] == pytest.approx(10.0)
    # ... but never travels without its coverage.
    assert result["partial"] is True
    assert result["measured_weight"] == pytest.approx(0.85)
    assert result["total_weight"] == pytest.approx(1.0)
    assert result["coverage"] == pytest.approx(0.85)
    assert result["unmeasured_scored"] == ["clip_match_mean"]
    assert result["overall_lower_bound"] == pytest.approx(8.5)


def test_complete_scorecard_is_not_partial(project: Path, fake_probe) -> None:
    _perfect_project(project, fake_probe)

    result = score_project(project)

    assert result["partial"] is False
    assert result["coverage"] == pytest.approx(1.0)
    assert result["unmeasured_scored"] == []
    assert result["overall_lower_bound"] == pytest.approx(result["overall"])


def test_empty_project_has_zero_coverage(project: Path, fake_probe) -> None:
    result = score_project(project)

    assert result["measured_weight"] == 0.0
    assert result["coverage"] == 0.0
    assert result["partial"] is True
    assert result["overall_lower_bound"] is None
    assert result["unmeasured_scored"] == list(sc.WEIGHTS)


def test_lower_bound_counts_unmeasured_as_zero(project: Path, fake_probe) -> None:
    _checkpoint(
        project,
        "fact_check",
        {"fact_check_report": _fact_check(["supported", "corrected"])},
        "2026-01-01T00:00:00Z",
    )

    result = score_project(project)

    assert result["overall"] == pytest.approx(5.0)
    assert result["overall_lower_bound"] == pytest.approx(10.0 * 0.25 * 0.5)
    assert result["coverage"] == pytest.approx(0.25)


def test_scorecard_keeps_existing_keys(project: Path, fake_probe) -> None:
    result = score_project(project)

    assert {"scorecard_version", "project_id", "project_dir", "metrics", "overall",
            "weights", "thresholds", "missing"} <= set(result)


def test_compare_reports_coverage_delta() -> None:
    a = {"overall": 9.0, "measured_weight": 0.85, "metrics": {}}
    b = {"overall": 8.0, "measured_weight": 1.0, "metrics": {}}

    deltas = compare_scorecards(a, b)

    assert deltas["measured_weight"]["delta"] == pytest.approx(0.15)
    assert compare_scorecards({"overall": 1.0, "metrics": {}}, b)["measured_weight"]["a"] is None


# ---------------------------------------------------------------- path resolution


def test_repo_relative_render_path_resolves_from_any_cwd(
    project: Path, fake_probe, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pipelines record "projects/<id>/renders/final.mp4" (relative to the repo
    # root). Scoring from another directory must still find the render.
    fake_probe["final.mp4"] = 60.0
    artifacts = _render_artifacts(project)
    repo_relative = "projects/demo/renders/final.mp4"
    artifacts["render_report"]["outputs"][0]["path"] = repo_relative
    artifacts["final_review"]["output_path"] = repo_relative
    _checkpoint(project, "compose", artifacts, "2026-01-01T00:00:00Z")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    metrics = score_project(project)["metrics"]

    assert metrics["render_success"] is True
    assert metrics["rendered_duration_seconds"] == pytest.approx(60.0)
