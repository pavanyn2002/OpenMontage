"""Shot-level hint: does the narration explain something a diagram would show better?"""
from __future__ import annotations

import pytest

from lib.shot_planner import Shot
from lib.visual_hints import visual_hint


@pytest.mark.parametrize("narration, expected", [
    # Real lines from the Voyager Golden Record run.
    ("Voyager 1 is now so far from Earth that its radio signal takes a full day to reach us.",
     "signal_travel"),
    ("It carries greetings in fifty-five languages.", "word_grid"),
    ("There are more than one hundred images, encoded as sound.", "waveform_reveal"),
    ("A map locates our Sun using fourteen pulsars.", "annotated_image"),
    ("Launched in 1977, it crossed into interstellar space in 2012.", "timeline"),
    ("Voyager 2 flew past Jupiter, Saturn, Uranus and Neptune.", "solar_map"),
    ("The probe is now 24 billion kilometres away.", "counter"),
    ("Written for someone who shares none of our languages, it shows how to play the record.",
     "annotated_image"),
])
def test_explanatory_lines_get_a_diagram_hint(narration, expected):
    hint = visual_hint(narration)
    assert hint["visual_hint"] == "diagram"
    assert hint["suggested_diagrams"][0] == expected
    assert hint["reason"]


@pytest.mark.parametrize("narration", [
    "Carl Sagan led the committee that chose what to send.",
    "Two identical copies flew into space.",
    "And fixed to its side is a gift, addressed to whoever finds it.",
    "It was the same design that had flown on the Pioneer 10 and 11 plaques.",
])
def test_descriptive_lines_ask_for_footage(narration):
    hint = visual_hint(narration)
    assert hint == {"visual_hint": "footage", "suggested_diagrams": [], "reason": ""}


def test_a_single_year_is_not_a_timeline():
    assert visual_hint("The record was made in 1977.")["visual_hint"] == "footage"


def test_empty_narration_is_footage():
    assert visual_hint("")["visual_hint"] == "footage"


def test_broll_slot_carries_the_hint_and_title_cards_do_not():
    broll = Shot("ch1_shot01", "broll", 3.5, 9.0, "Its signal takes a full day to reach us.", "ch1")
    title = Shot("ch1_title", "title_card", 0.0, 3.5, "Its signal takes a full day.", "ch1")

    assert broll.to_slot()["visual_hint"] == "diagram"
    assert broll.to_slot()["suggested_diagrams"][0] == "signal_travel"
    assert "visual_hint" not in title.to_slot()


def test_caller_can_override_the_hint():
    broll = Shot("s", "broll", 0, 4, "Its signal takes a full day to reach us.", None)
    assert broll.to_slot(visual_hint="footage")["visual_hint"] == "footage"
