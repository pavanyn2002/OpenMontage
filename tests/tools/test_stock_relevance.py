"""Query-term overlap scorer shared by stock search tools."""
from __future__ import annotations

from tools.video.stock_sources.relevance import query_terms, score_candidate


def test_full_overlap_scores_one():
    score, matched = score_candidate(
        "pulsar sweeping beams", "A pulsar sweeps its radio beams across space"
    )
    assert score == 1.0
    assert matched == ["pulsar", "sweeping", "beams"]


def test_single_shared_word_scores_low():
    score, matched = score_candidate("pulsar sweeping beams", "Bajaj Pulsar 180 motorcycle")
    assert matched == ["pulsar"]
    assert 0 < score < 0.34


def test_zero_overlap_scores_zero():
    assert score_candidate("voyager golden record", "A kitten on a sofa") == (0.0, [])


def test_stop_words_and_case_are_ignored():
    assert query_terms("The Pale Blue Dot of the Voyager") == ["pale", "blue", "dot", "voyager"]
    score, _ = score_candidate("the voyager", "VOYAGER 1")
    assert score == 1.0


def test_years_count_as_terms():
    score, matched = score_candidate("Pale Blue Dot Voyager 1990", "Pale Blue Dot, 1990")
    assert matched == ["pale", "blue", "dot", "1990"]
    assert score == 0.8


def test_must_include_missing_forces_zero():
    score, matched = score_candidate(
        "golden record cover", "Golden record cover replica", must_include=["voyager"]
    )
    assert score == 0.0
    assert matched == ["golden", "record", "cover"]


def test_must_include_phrase_needs_every_word():
    text = "Voyager golden record cover"
    assert score_candidate("record cover", text, must_include=["golden record"])[0] == 1.0
    assert score_candidate("record cover", text, must_include=["silver record"])[0] == 0.0


def test_empty_query_scores_zero():
    assert score_candidate("", "anything") == (0.0, [])
