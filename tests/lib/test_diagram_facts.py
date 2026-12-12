"""Numbers drawn in a diagram must come from the fact-checked script or evidence."""
from __future__ import annotations

from lib.diagram_facts import diagram_numbers, reference_texts, unsupported_diagram_numbers

SCRIPT = {"sections": [{"id": "s1", "text": (
    "Launched in 1977, Voyager 1 crossed into interstellar space in 2012. "
    "The record carries greetings in fifty-five languages and more than one hundred images."
)}]}
REPORT = {"claims": [
    {"id": "c01", "section_id": "s1", "text": "Its radio signal takes a full day to reach us.",
     "verdict": "supported",
     "sources": [{"url": "https://nasa.gov/x", "supports": True,
                  "excerpt": "signals now take 24 hours to reach the spacecraft"}]},
    {"id": "c02", "section_id": "s1", "text": "It holds 116 images.", "verdict": "softened",
     "revised_text": "It holds more than one hundred images.",
     "sources": [{"url": "https://nasa.gov/y", "supports": True, "excerpt": "115 images are encoded"}]},
    {"id": "c03", "section_id": "s1", "text": "It weighs 900 kilograms.", "verdict": "removed",
     "sources": [{"url": "https://nasa.gov/z", "supports": False, "excerpt": "about 900 kg"}]},
]}


def _diagram(cid: str, diagram: dict, **extra) -> dict:
    return {"id": cid, "type": "diagram", "source": "", "in_seconds": 0, "out_seconds": 4,
            "diagram": diagram, **extra}


def _refs() -> list[str]:
    return reference_texts(SCRIPT, REPORT)


class TestDiagramNumbers:
    def test_counter_reads_the_end_value_with_its_scale(self):
        cut = _diagram("d", {"type": "counter", "from": 0, "to": 24, "suffix": " billion km"})
        assert [n.value for n in diagram_numbers(cut)] == [24_000_000_000]

    def test_counter_start_value_is_not_a_claim(self):
        cut = _diagram("d", {"type": "counter", "from": 1977, "to": 2012})
        assert [n.value for n in diagram_numbers(cut)] == [2012]

    def test_timeline_years_and_labels(self):
        cut = _diagram("d", {"type": "timeline", "events": [
            {"year": 1977, "label": "Launch"}, {"year": "2012", "label": "Interstellar space"}]})
        assert sorted(n.value for n in diagram_numbers(cut)) == [1977, 2012]

    def test_solar_map_checks_years_not_orbit_layout(self):
        cut = _diagram("d", {"type": "solar_map", "bodies": [{"name": "Neptune", "orbit_au": 30.1}],
                             "paths": [{"label": "Voyager 2", "via": ["Neptune"]}],
                             "year_from": 1977, "year_to": 2018})
        # "2" in "Voyager 2" is a name; 30.1 AU is drawing scale.
        assert sorted(n.value for n in diagram_numbers(cut)) == [1977, 2018]

    def test_labels_and_source_lines_are_read(self):
        cut = _diagram("d", {"type": "signal_travel", "from_label": "Voyager 1", "to_label": "Earth",
                             "travel_label": "about 23 hours one way"}, label="Signal delay")
        assert [n.value for n in diagram_numbers(cut)] == [23]

    def test_annotation_coordinates_are_not_numbers(self):
        cut = _diagram("d", {"type": "annotated_image", "annotations": [
            {"x": 0.3, "y": 0.7, "r": 0.1, "label": "Pulsar map"}]})
        assert diagram_numbers(cut) == []


def test_designator_lists_are_names_not_numbers():
    cut = _diagram("d", {"type": "timeline", "events": [{"year": 1973, "label": "Pioneer 10 and 11 plaques"}]})
    assert [n.value for n in diagram_numbers(cut)] == [1973]


class TestReferenceTexts:
    def test_includes_script_claims_revisions_and_supporting_excerpts(self):
        refs = " ".join(_refs())
        assert "fifty-five languages" in refs
        assert "24 hours" in refs
        assert "more than one hundred images" in refs

    def test_excludes_removed_claims_and_non_supporting_excerpts(self):
        refs = " ".join(_refs())
        assert "900" not in refs


class TestUnsupported:
    def test_supported_numbers_pass(self):
        cuts = [
            _diagram("t", {"type": "timeline", "events": [{"year": 1977, "label": "Launch"},
                                                         {"year": 2012, "label": "Interstellar"}]}),
            _diagram("w", {"type": "counter", "from": 0, "to": 55, "suffix": " languages"}),
            _diagram("s", {"type": "signal_travel", "from_label": "Voyager 1", "to_label": "Earth",
                           "travel_label": "24 hours one way"}),
        ]
        assert unsupported_diagram_numbers(cuts, _refs()) == []

    def test_number_with_no_source_is_reported(self):
        cut = _diagram("sig", {"type": "signal_travel", "from_label": "Voyager 1", "to_label": "Earth",
                               "travel_label": "about 23 hours one way"})
        [violation] = unsupported_diagram_numbers([cut], _refs())
        assert "sig" in violation and "23" in violation

    def test_number_only_in_a_removed_claim_is_reported(self):
        cut = _diagram("w", {"type": "counter", "from": 0, "to": 900, "suffix": " kg"})
        assert unsupported_diagram_numbers([cut], _refs())

    def test_scale_words_must_agree(self):
        cut = _diagram("c", {"type": "counter", "from": 0, "to": 24, "suffix": " billion km"})
        # 24 appears (24 hours) but 24 billion does not.
        assert unsupported_diagram_numbers([cut], _refs())

    def test_small_whole_numbers_must_match_exactly(self):
        # 99 is within 2% of a sourced 100, but a counter landing on 99 is a different claim.
        refs = ["There are more than one hundred images."]
        assert unsupported_diagram_numbers([_diagram("c", {"type": "counter", "to": 99})], refs)
        assert unsupported_diagram_numbers([_diagram("c", {"type": "counter", "to": 100})], refs) == []

    def test_rounding_tolerance_still_applies_to_large_and_decimal_values(self):
        refs = ["It is 23.5 billion kilometres away, about 150,000,000 km from the Sun."]
        cuts = [_diagram("a", {"type": "counter", "to": 23.6, "suffix": " billion km"}),
                _diagram("b", {"type": "counter", "to": 151000000, "suffix": " km"})]
        assert unsupported_diagram_numbers(cuts, refs) == []

    def test_non_diagram_cuts_are_ignored(self):
        cut = {"id": "s", "type": "stat_card", "source": "", "value": "999", "in_seconds": 0, "out_seconds": 3}
        assert unsupported_diagram_numbers([cut], _refs()) == []

    def test_no_references_means_no_judgement(self):
        cut = _diagram("c", {"type": "counter", "from": 0, "to": 900})
        assert unsupported_diagram_numbers([cut], []) == []
