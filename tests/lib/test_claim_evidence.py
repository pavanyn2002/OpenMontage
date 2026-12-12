"""Unit tests for lib.claim_evidence: the pure text logic behind claim_verifier."""

from __future__ import annotations

import pytest

from lib.claim_evidence import (
    BM25,
    build_passages,
    check_facts,
    extract_dates,
    extract_facts,
    extract_numbers,
    extract_quotes,
    parse_number_words,
    quote_in_text,
    rank_passages,
    split_sentences,
    term_coverage,
    tokenize,
)


def _values(text: str) -> list[float]:
    return [m.value for m in extract_numbers(text)]


# ---- number words ---------------------------------------------------------


@pytest.mark.parametrize(
    "words, expected",
    [
        ("six", 6),
        ("twenty-five", 25),
        ("three hundred thousand", 300_000),
        ("three hundred and five", 305),
        ("a million", 1_000_000),
        ("one million five hundred thousand", 1_500_000),
    ],
)
def test_parse_number_words(words: str, expected: int) -> None:
    assert parse_number_words(words) == expected


def test_number_words_in_text_carry_their_unit() -> None:
    [m] = extract_numbers("The fleet lost six ships that winter.")
    assert m.value == 6
    assert m.unit == "ship"


def test_one_of_is_not_a_number() -> None:
    assert extract_numbers("It was one of the largest ships afloat.") == []


def test_separate_word_numbers_split_on_plain_and() -> None:
    assert _values("three and four") == [3, 4]


# ---- digit numbers ----------------------------------------------------------


def test_scaled_decimal() -> None:
    [m] = extract_numbers("The program cost 1.5 million to build.")
    assert m.value == 1_500_000
    assert m.kind == "number"


def test_currency_with_scale() -> None:
    [m] = extract_numbers("Construction cost $7.5 million.")
    assert m.value == 7_500_000
    assert m.kind == "currency"
    assert m.currency == "USD"


def test_currency_word_after_number() -> None:
    [m] = extract_numbers("They paid five million dollars for it.")
    assert m.value == 5_000_000
    assert m.currency == "USD"


@pytest.mark.parametrize("text", ["32 percent of riders", "32% of riders", "thirty-two percent of riders"])
def test_percentages(text: str) -> None:
    [m] = extract_numbers(text)
    assert m.value == 32
    assert m.kind == "percent"


def test_range() -> None:
    [m] = extract_numbers("The war lasted 1914-1918 in Europe.")
    assert m.kind == "range"
    assert (m.value, m.high) == (1914, 1918)


def test_range_shares_trailing_scale() -> None:
    [m] = extract_numbers("between 1.5-2 million viewers")
    assert (m.value, m.high) == (1_500_000, 2_000_000)


def test_decade() -> None:
    [m] = extract_numbers("popular in the 1990s across Europe")
    assert m.kind == "decade"
    assert m.value == 1990


def test_year_vs_count() -> None:
    [year] = extract_numbers("In 1912 Titanic sank.")
    assert year.kind == "year"
    [count] = extract_numbers("About 300,000 people attended.")
    assert count.kind == "number"
    assert count.value == 300_000
    assert count.unit == "people"


@pytest.mark.parametrize("text", ["COVID-19 spread", "the 15th century", "an A380 jet", "a 3D model"])
def test_identifiers_and_ordinals_are_not_numbers(text: str) -> None:
    assert extract_numbers(text) == []


# ---- dates --------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, normalized",
    [
        ("on April 15, 1912 at night", "1912-04-15"),
        ("on 15 April 1912 at night", "1912-04-15"),
        ("on the 15th of April, 1912", "1912-04-15"),
        ("on Apr. 15th 1912", "1912-04-15"),
        ("dated 1912-04-15 in the log", "1912-04-15"),
        ("in April 1912 the ship", "1912-04"),
        ("every April 15 since", "--04-15"),
    ],
)
def test_date_normalization(text: str, normalized: str) -> None:
    [d] = extract_dates(text)
    assert d.normalized == normalized


def test_lowercase_month_words_are_not_dates() -> None:
    assert extract_dates("Visitors may 5 times a year march 3 miles.") == []


def test_date_parts_are_not_reported_as_numbers() -> None:
    assert extract_numbers("She sank on April 15, 1912.") == []


# ---- quotes ---------------------------------------------------------------------


def test_extract_quotes_curly_and_straight() -> None:
    text = 'He said “We heard the band” and later "it was cold".'
    assert extract_quotes(text) == ["We heard the band", "it was cold"]


def test_single_curly_quote_survives_apostrophe() -> None:
    assert extract_quotes("She wrote ‘I don’t know’ in the margin.") == ["I don’t know"]


def test_quote_match_normalizes_quotes_case_whitespace_and_punctuation() -> None:
    passage = "A survivor recalled: “We heard the band   playing until the very end.”"
    assert quote_in_text('"we heard the band playing until the very end,"', passage)


def test_quote_mismatch() -> None:
    passage = "A survivor recalled: “We heard the band playing until the very end.”"
    assert not quote_in_text("We heard the orchestra playing", passage)


def test_quote_with_ellipsis_matches_fragments() -> None:
    passage = "We heard the band playing until the very end, and then silence."
    assert quote_in_text("We heard the band ... and then silence", passage)


# ---- fact checking against a passage ------------------------------------------------


def test_facts_found_via_words_and_digits() -> None:
    facts = extract_facts("Six lifeboats were launched.")
    result = check_facts(facts, "Only 6 lifeboats were launched before midnight.")
    assert result["numbers_found"] == ["Six"]
    assert result["numbers_missing"] == []


def test_missing_number() -> None:
    facts = extract_facts("More than 2,000 people died.")
    result = check_facts(facts, "More than 1,500 people died in the sinking.")
    assert result["numbers_missing"] == ["2,000"]


def test_conflicting_number_same_unit() -> None:
    facts = extract_facts("The ship carried 16 lifeboats.")
    result = check_facts(facts, "The ship carried 20 lifeboats, enough for half.")
    assert result["numbers_missing"] == ["16"]
    assert result["numbers_conflicting"] == [{"claim": "16", "source": "20", "context": "lifeboat"}]


def test_different_unit_is_missing_not_conflicting() -> None:
    facts = extract_facts("The ship carried 16 lifeboats.")
    result = check_facts(facts, "The voyage took 20 days.")
    assert result["numbers_conflicting"] == []


@pytest.mark.parametrize(
    ("claim", "passage"),
    [
        ("The Ever Given was 400 metres long.", "The Ever Given was 400 feet long and 59 metres wide."),
        ("It carried 2,224 passengers.", "It carried 2,224 tons of cargo. It had 2,240 passengers."),
        ("For six days, nothing moved.", "After 6 hours, six vessels were still waiting."),
    ],
)
def test_same_value_with_a_different_unit_is_not_found(claim: str, passage: str) -> None:
    # A matching number under a different unit noun must never count as
    # evidence: that is how a wrong claim would be marked "supported".
    result = check_facts(extract_facts(claim), passage)

    assert result["numbers_found"] == []
    assert len(result["numbers_missing"]) == 1


def test_wrong_unit_value_with_same_unit_conflict_is_reported() -> None:
    result = check_facts(extract_facts("It carried 2,224 passengers."),
                         "It carried 2,224 tons of cargo. It had 2,240 passengers.")

    assert result["numbers_conflicting"] == [{"claim": "2,224", "source": "2,240", "context": "passenger"}]


def test_unitless_source_number_still_matches() -> None:
    result = check_facts(extract_facts("It carried 2,224 passengers."), "Passengers aboard: 2,224.")

    assert result["numbers_found"] == ["2,224"]


def test_percent_must_match_percent() -> None:
    facts = extract_facts("32 percent of passengers lived.")
    assert check_facts(facts, "Lifeboat 32 was launched.")["numbers_missing"] == ["32 percent"]
    assert check_facts(facts, "Roughly 32% of passengers lived.")["numbers_found"] == ["32 percent"]


def test_year_found_inside_a_full_date() -> None:
    facts = extract_facts("Titanic sank in 1912.")
    result = check_facts(facts, "She sank on April 15, 1912.")
    assert result["numbers_found"] == ["1912"]


def test_month_year_claim_found_in_full_date() -> None:
    facts = extract_facts("Titanic sank in April 1912.")
    assert check_facts(facts, "She sank on April 15, 1912.")["numbers_found"] == ["April 1912"]


def test_full_date_claim_missing_from_month_year_source() -> None:
    facts = extract_facts("Titanic sank on April 15, 1912.")
    assert check_facts(facts, "She sank in April 1912.")["numbers_missing"] == ["April 15, 1912"]


def test_date_conflict_same_month_different_day() -> None:
    facts = extract_facts("Titanic sank on April 14, 1912.")
    result = check_facts(facts, "She sank on April 15, 1912.")
    assert result["numbers_missing"] == ["April 14, 1912"]
    assert result["numbers_conflicting"] == [
        {"claim": "April 14, 1912", "source": "April 15, 1912", "context": "date"}
    ]


def test_word_number_matches_digit_source() -> None:
    facts = extract_facts("Three hundred thousand people marched.")
    assert check_facts(facts, "Some 300,000 people marched.")["numbers_missing"] == []


def test_range_found_when_both_endpoints_present() -> None:
    facts = extract_facts("The war lasted 1914-1918.")
    assert check_facts(facts, "It began in 1914 and ended in 1918.")["numbers_found"] == ["1914-1918"]


def test_quotes_reported() -> None:
    facts = extract_facts('She said "the band played on" that night.')
    found = check_facts(facts, "Witnesses agreed the band played on.")
    assert found["quotes_found"] == ["the band played on"]
    missing = check_facts(facts, "Witnesses heard music.")
    assert missing["quotes_missing"] == ["the band played on"]


# ---- sentences, passages, BM25 ----------------------------------------------------


def test_sentence_split_respects_abbreviations_and_decimals() -> None:
    [para] = split_sentences("Dr. Smith joined the U.S. Navy in 1.5 years. He left later. Then he wrote.")
    assert para == ["Dr. Smith joined the U.S. Navy in 1.5 years.", "He left later.", "Then he wrote."]


def test_paragraphs_are_hard_boundaries() -> None:
    paras = split_sentences("First para one. First para two.\nSecond para.")
    assert paras == [["First para one.", "First para two."], ["Second para."]]


def test_build_passages_windows_of_up_to_three_sentences() -> None:
    passages = build_passages("A one. B two. C three. D four.")
    assert passages[0].text == "A one. B two. C three."
    assert passages[0].sentence_ids == (0, 1, 2)
    assert passages[-1].text == "D four."


def test_tokenize_lowercases_strips_accents_and_stems_plurals() -> None:
    assert tokenize("The Café ships") == ["cafe", "ship"]


def test_bm25_prefers_rarer_matching_terms() -> None:
    docs = [tokenize("iceberg struck the ship"), tokenize("the ship sailed"), tokenize("ship ship ship")]
    scores = BM25(docs).score(tokenize("iceberg ship"))
    assert scores[0] == max(scores)
    assert scores[0] > scores[1]


def test_term_coverage() -> None:
    assert term_coverage("Titanic struck an iceberg", "The iceberg was struck by Titanic.") == 1.0
    assert term_coverage("Titanic struck an iceberg", "Titanic sailed.") == pytest.approx(1 / 3)
    assert term_coverage("1912", "anything") == 0.0


def test_rank_passages_returns_non_overlapping_top_k() -> None:
    text = (
        "The museum opened in spring. Visitors liked the paintings. "
        "Titanic struck an iceberg at night. The iceberg tore the hull. "
        "Lunch was served at noon. The weather was mild."
    )
    ranked = rank_passages("Titanic struck an iceberg", build_passages(text), top_k=2)
    assert "Titanic struck an iceberg" in ranked[0].passage.text
    assert len(ranked) <= 2
    ids = [set(r.passage.sentence_ids) for r in ranked]
    assert all(not (a & b) for i, a in enumerate(ids) for b in ids[i + 1 :])
    assert all(r.score > 0 for r in ranked)


def test_rank_passages_empty_when_nothing_matches() -> None:
    assert rank_passages("quantum chromodynamics", build_passages("Cats sleep. Dogs bark."), top_k=3) == []
