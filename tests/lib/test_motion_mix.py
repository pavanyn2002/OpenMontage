"""Motion-mix rule: a documentary must move, not play as a slideshow."""
from __future__ import annotations

import pytest

from lib.motion_mix import (
    DEFAULT_MAX_CONSECUTIVE_STILLS,
    DEFAULT_MIN_MOTION_RATIO,
    MotionPolicy,
    classify_cut,
    motion_mix_report,
    motion_mix_violations,
)


def _cut(cid: str, seconds: float, *, source: str = "", type_: str | None = None, **extra) -> dict:
    cut = {"id": cid, "source": source, "in_seconds": 0.0, "out_seconds": seconds, **extra}
    if type_:
        cut["type"] = type_
    return cut


COUNTER = {"type": "counter", "to": 55, "suffix": " languages"}

MANIFEST = {
    "assets": [
        {"id": "clip_a", "type": "video", "path": "assets/video/a.mp4"},
        {"id": "still_a", "type": "image", "path": "assets/images/a.jpg"},
        # A still pre-rendered to an mp4 is still a still: the manifest says so.
        {"id": "kb_a", "type": "image", "path": "assets/video/kenburns/a.mp4"},
    ]
}


class TestClassifyCut:
    @pytest.mark.parametrize("type_", ["text_card", "title", "hero_title"])
    def test_title_and_text_cards_are_cards(self, type_):
        assert classify_cut(_cut("t", 3, type_=type_), {}) == "card"

    def test_cut_without_source_is_a_card(self):
        assert classify_cut(_cut("t", 3), {}) == "card"

    def test_drawable_diagram_and_stat_card_count_as_motion(self):
        assert classify_cut(_cut("d", 4, type_="diagram", diagram={"type": "counter", "to": 55}), {}) == "graphic"
        assert classify_cut(_cut("s", 4, type_="stat_card", value="73%"), {}) == "graphic"

    @pytest.mark.parametrize("cut", [
        _cut("d", 4, type_="diagram", diagram={"type": "counter", "to": "24"}),   # renderer can't draw it
        _cut("d", 4, type_="diagram", diagram={"type": "pie"}),
        _cut("d", 4, type_="diagram"),
        _cut("a", 4, type_="diagram", diagram={"type": "annotated_image", "annotations": [{"x": 0.5, "y": 0.5, "label": "x"}]}),
        _cut("s", 4, type_="stat_card"),
        _cut("b", 4, type_="bar_chart"),
    ])
    def test_graphics_the_renderer_draws_as_static_title_cards_are_cards(self, cut):
        assert classify_cut(cut, {}) == "card"

    def test_annotated_image_with_a_still_is_a_graphic(self):
        assets = motion_mix_report({"cuts": []}, MANIFEST).assets_by_ref
        cut = _cut("a", 4, type_="diagram", source="still_a",
                   diagram={"type": "annotated_image", "annotations": [{"x": 0.5, "y": 0.5, "label": "x"}]})
        assert classify_cut(cut, assets) == "graphic"

    def test_image_extension_is_a_still(self):
        assert classify_cut(_cut("s", 4, source="/x/photo.JPG"), {}) == "still"

    def test_video_extension_is_motion(self):
        assert classify_cut(_cut("v", 4, source="/x/clip.mp4"), {}) == "video"

    def test_asset_id_resolves_through_the_manifest(self):
        assets = motion_mix_report({"cuts": []}, MANIFEST).assets_by_ref
        assert classify_cut(_cut("a", 4, source="clip_a"), assets) == "video"
        assert classify_cut(_cut("b", 4, source="still_a"), assets) == "still"

    def test_source_missing_from_the_manifest_gets_no_motion_credit(self):
        assets = motion_mix_report({"cuts": []}, MANIFEST).assets_by_ref
        assert classify_cut(_cut("x", 4, source="/elsewhere/unknown.mp4"), assets) == "still"

    def test_prerendered_still_matched_by_name_to_its_image_stays_a_still(self):
        # v1 of the Voyager film: kenburns/<shot>.mp4 rendered from images/<shot>.jpg, unlisted.
        assets = motion_mix_report({"cuts": []}, MANIFEST).assets_by_ref
        assert classify_cut(_cut("k", 4, source="C:/proj/assets/video/kenburns_v1/a.mp4"), assets) == "still"

    def test_relative_source_matches_an_absolute_manifest_path(self):
        manifest = {"assets": [{"id": "v", "type": "video", "path": "C:/proj/assets/video/a.mp4"}]}
        assets = motion_mix_report({"cuts": []}, manifest).assets_by_ref
        assert classify_cut(_cut("v", 4, source="assets/video/a.mp4"), assets) == "video"

    def test_prerendered_still_resolved_by_path_stays_a_still(self):
        assets = motion_mix_report({"cuts": []}, MANIFEST).assets_by_ref
        source = "C:\\proj\\assets\\video\\kenburns\\a.mp4"
        assert classify_cut(_cut("k", 4, source=source), assets) == "still"


class TestReport:
    def test_ratio_excludes_cards_and_counts_graphics_as_motion(self):
        edit = {"cuts": [
            _cut("title", 3, type_="text_card"),
            _cut("v", 4, source="a.mp4"),
            _cut("d", 2, type_="diagram", diagram=COUNTER),
            _cut("s", 4, source="a.jpg"),
        ]}
        report = motion_mix_report(edit)
        assert report.motion_seconds == pytest.approx(6)
        assert report.still_seconds == pytest.approx(4)
        assert report.card_seconds == pytest.approx(3)
        assert report.motion_ratio == pytest.approx(0.6)

    def test_speed_stretches_cut_length(self):
        report = motion_mix_report({"cuts": [_cut("v", 3, source="a.mp4", speed=0.75)]})
        assert report.motion_seconds == pytest.approx(4)

    def test_overlay_layers_are_ignored(self):
        edit = {"cuts": [_cut("v", 4, source="a.mp4"), _cut("o", 4, source="b.jpg", layer="overlay")]}
        assert motion_mix_report(edit).still_seconds == 0

    def test_longest_still_run_skips_cards(self):
        edit = {"cuts": [
            _cut("s1", 4, source="1.jpg"),
            _cut("t", 3, type_="text_card"),
            _cut("s2", 4, source="2.jpg"),
            _cut("s3", 4, source="3.jpg"),
            _cut("v", 4, source="v.mp4"),
            _cut("s4", 4, source="4.jpg"),
        ]}
        report = motion_mix_report(edit)
        assert [list(run) for run in report.still_runs] == [["s1", "s2", "s3"], ["s4"]]
        assert report.longest_still_run == 3

    def test_no_footage_gives_no_ratio(self):
        assert motion_mix_report({"cuts": [_cut("t", 3, type_="text_card")]}).motion_ratio is None


class TestPolicy:
    def test_defaults(self):
        policy = MotionPolicy.from_proposal(None)
        assert policy.min_motion_ratio == DEFAULT_MIN_MOTION_RATIO == 0.6
        assert policy.max_consecutive_stills == DEFAULT_MAX_CONSECUTIVE_STILLS == 2
        assert policy.enabled

    def test_proposal_metadata_overrides(self):
        proposal = {"metadata": {"motion_mix": {"min_motion_ratio": 0.4, "max_consecutive_stills": 4}}}
        policy = MotionPolicy.from_proposal(proposal)
        assert (policy.min_motion_ratio, policy.max_consecutive_stills) == (0.4, 4)

    def test_proposal_can_disable_the_rule(self):
        proposal = {"metadata": {"motion_mix": {"enabled": False}}}
        assert not MotionPolicy.from_proposal(proposal).enabled

    @pytest.mark.parametrize("bad", [{"min_motion_ratio": 1.5}, {"min_motion_ratio": "lots"},
                                     {"max_consecutive_stills": 0}])
    def test_invalid_values_fall_back_to_defaults(self, bad):
        policy = MotionPolicy.from_proposal({"metadata": {"motion_mix": bad}})
        assert policy == MotionPolicy()


class TestViolations:
    def test_slideshow_fails_with_ratio_and_still_run(self):
        # The first real run: 15 stills, 3 clips.
        cuts = [_cut(f"s{i}", 4.5, source=f"{i}.jpg") for i in range(15)]
        cuts += [_cut(f"v{i}", 4.5, source=f"{i}.mp4") for i in range(3)]
        violations = motion_mix_violations({"cuts": cuts})
        assert any("17%" in v and "60%" in v for v in violations)
        assert any("15 stills in a row" in v and "s0" in v for v in violations)

    def test_balanced_edit_passes(self):
        cuts = [
            _cut("v1", 4, source="1.mp4"), _cut("s1", 4, source="1.jpg"),
            _cut("d1", 4, type_="diagram", diagram=COUNTER), _cut("s2", 4, source="2.jpg"),
            _cut("v2", 4, source="2.mp4"),
        ]
        assert motion_mix_violations({"cuts": cuts}) == []

    def test_disabled_policy_reports_nothing(self):
        cuts = [_cut(f"s{i}", 4, source=f"{i}.jpg") for i in range(5)]
        proposal = {"metadata": {"motion_mix": {"enabled": False}}}
        assert motion_mix_violations({"cuts": cuts}, proposal=proposal) == []

    def test_all_cards_edit_is_not_judged(self):
        assert motion_mix_violations({"cuts": [_cut("t", 5, type_="text_card")]}) == []
