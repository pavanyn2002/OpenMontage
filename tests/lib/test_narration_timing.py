"""Word timings from transcriber / TTS output, chapter merging, sentence spans."""

from __future__ import annotations

import json

import pytest

from lib.narration_timing import (
    ChapterAudio,
    Timing,
    Word,
    merge_chapters,
    sentence_spans,
    words_from_transcriber,
    words_from_tts_timestamps,
)


def _w(word: str, start: float, end: float) -> Word:
    return Word(word=word, start=start, end=end)


# ---------------------------------------------------------------- transcriber


def test_words_from_transcriber_reads_segment_words_and_strips_spaces():
    result = {
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "In 1956,",
             "words": [{"word": " In", "start": 0.12, "end": 0.24, "probability": 0.9},
                       {"word": " 1956,", "start": 0.3, "end": 0.9, "probability": 0.8}]},
            {"id": 1, "start": 1.2, "end": 2.0, "text": "it began.",
             "words": [{"word": " it", "start": 1.2, "end": 1.3, "probability": 0.9},
                       {"word": " began.", "start": 1.35, "end": 1.9, "probability": 0.9}]},
        ],
        "word_timestamps": [],
    }

    words = words_from_transcriber(result)

    assert [w.word for w in words] == ["In", "1956,", "it", "began."]
    assert words[0] == Word("In", 0.12, 0.24)
    assert words[-1].end == 1.9


def test_words_from_transcriber_falls_back_to_flat_word_timestamps():
    result = {"segments": [{"id": 0, "start": 0, "end": 1, "text": "Hi"}],
              "word_timestamps": [{"word": " Hi", "start": 0.1, "end": 0.4}]}

    assert words_from_transcriber(result) == [Word("Hi", 0.1, 0.4)]


def test_words_from_transcriber_accepts_tool_result_wrapper_and_drops_empty_words():
    wrapped = {"data": {"segments": [{"words": [
        {"word": " ", "start": 0.0, "end": 0.1},
        {"word": "Go", "start": 0.2, "end": 0.5},
    ]}]}}

    assert words_from_transcriber(wrapped) == [Word("Go", 0.2, 0.5)]


# ---------------------------------------------------------------- TTS shapes


def test_tts_word_timestamps_list_from_elevenlabs_data():
    data = {"word_timestamps": [{"word": "Hello", "start": 0.0, "end": 0.4},
                                {"word": "world.", "start": 0.5, "end": 0.9}]}

    assert words_from_tts_timestamps(data) == [Word("Hello", 0.0, 0.4), Word("world.", 0.5, 0.9)]


def test_tts_elevenlabs_character_alignment():
    alignment = {
        "characters": list("Hi you."),
        "character_start_times_seconds": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "character_end_times_seconds": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    }

    assert words_from_tts_timestamps({"alignment": alignment}) == [
        Word("Hi", 0.0, 0.2), Word("you.", 0.3, 0.7),
    ]
    # Raw alignment dict on its own works too.
    assert words_from_tts_timestamps(alignment)[1] == Word("you.", 0.3, 0.7)


def test_tts_grok_graph_times():
    raw = {"audio_timestamps": {"graph_chars": ["H", "i", " ", "o", "k"],
                                "graph_times": [[0, 0.1], [0.1, 0.2], [0.2, 0.3],
                                                [0.3, 0.4], [0.4, 0.5]]}}

    assert words_from_tts_timestamps(raw) == [Word("Hi", 0.0, 0.2), Word("ok", 0.3, 0.5)]


def test_tts_heygen_original_characters_list():
    chars = [{"text": c, "start_time": i * 0.1, "end_time": (i + 1) * 0.1}
             for i, c in enumerate("No way")]

    words = words_from_tts_timestamps(chars)

    assert [w.word for w in words] == ["No", "way"]
    assert words[1].start == pytest.approx(0.3)
    assert words[1].end == pytest.approx(0.6)


def test_tts_inworld_word_alignment():
    data = {"timestamps": {"wordAlignment": {
        "words": ["Deep", "water."],
        "wordStartTimeSeconds": [0.05, 0.5],
        "wordEndTimeSeconds": [0.45, 1.1],
    }}}

    assert words_from_tts_timestamps(data) == [Word("Deep", 0.05, 0.45), Word("water.", 0.5, 1.1)]


def test_tts_inworld_character_alignment():
    data = {"timestampInfo": {"characterAlignment": {
        "characters": list("A b"),
        "characterStartTimeSeconds": [0.0, 0.1, 0.2],
        "characterEndTimeSeconds": [0.1, 0.2, 0.3],
    }}}

    assert words_from_tts_timestamps(data) == [Word("A", 0.0, 0.1), Word("b", 0.2, 0.3)]


def test_tts_fal_text_start_end_list():
    data = {"timestamps": [{"text": "Hey", "start": 0.0, "end": 0.3},
                           {"text": "there", "start": 0.35, "end": 0.7}]}

    assert words_from_tts_timestamps(data) == [Word("Hey", 0.0, 0.3), Word("there", 0.35, 0.7)]


def test_tts_doubao_sentences_with_words_in_ms_keys():
    data = {"sentences": [
        {"text": "Hi.", "words": [{"word": "Hi.", "start_time_ms": 100, "end_time_ms": 400}]},
        {"text": "Yes.", "words": [{"word": "Yes.", "startTime": 0.6, "endTime": 0.9}]},
    ]}

    assert words_from_tts_timestamps(data) == [Word("Hi.", 0.1, 0.4), Word("Yes.", 0.6, 0.9)]


def test_tts_unknown_shape_raises():
    with pytest.raises(ValueError):
        words_from_tts_timestamps({"nothing": 1})


# ---------------------------------------------------------------- merging


def test_merge_chapters_offsets_words_by_cumulative_duration():
    ch1 = ChapterAudio(id="ch1", duration=10.0, words=(_w("One.", 0.1, 0.5),), path="a.mp3")
    ch2 = ChapterAudio(id="ch2", duration=5.0, words=(_w("Two.", 0.2, 0.6),), path="b.mp3")

    timing = merge_chapters([ch1, ch2])

    assert [(c.id, c.start, c.end) for c in timing.chapters] == [("ch1", 0.0, 10.0), ("ch2", 10.0, 15.0)]
    assert timing.words[1] == Word("Two.", 10.2, 10.6)
    assert timing.total_seconds == 15.0


def test_merge_chapters_with_gap():
    ch1 = ChapterAudio(id="ch1", duration=10.0, words=(_w("One.", 0.1, 0.5),))
    ch2 = ChapterAudio(id="ch2", duration=5.0, words=(_w("Two.", 0.2, 0.6),))

    timing = merge_chapters([ch1, ch2], gap_seconds=1.0)

    assert timing.chapters[1].start == 11.0
    assert timing.words[1].start == pytest.approx(11.2)


def test_timing_serializes_to_documented_shape_and_round_trips(tmp_path):
    ch1 = ChapterAudio(id="ch1", duration=71.4, words=(_w("In", 0.12, 0.24),), path="n/ch1.mp3")
    timing = merge_chapters([ch1])

    payload = timing.to_dict()

    assert payload == {
        "chapters": [{"id": "ch1", "start": 0.0, "end": 71.4, "path": "n/ch1.mp3"}],
        "words": [{"word": "In", "start": 0.12, "end": 0.24}],
    }
    path = tmp_path / "timing.json"
    timing.write(path)
    assert Timing.from_dict(json.loads(path.read_text())) == timing


def test_dataclasses_are_frozen():
    with pytest.raises(Exception):
        _w("x", 0, 1).start = 2  # type: ignore[misc]


# ---------------------------------------------------------------- sentences


def _words(text: str, start: float = 0.0, step: float = 0.4, gap: float = 0.1) -> list[Word]:
    out, t = [], start
    for token in text.split():
        out.append(Word(token, round(t, 3), round(t + step, 3)))
        t += step + gap
    return out


def test_sentence_spans_split_on_final_punctuation():
    words = _words("The ship ran aground. Nothing moved! Why? Six days… then relief.")

    spans = sentence_spans(words)

    assert [s.text for s in spans] == [
        "The ship ran aground.", "Nothing moved!", "Why?", "Six days…", "then relief.",
    ]
    assert spans[0].start == words[0].start
    assert spans[0].end == words[3].end
    assert spans[1].words == tuple(words[4:6])


def test_sentence_spans_handle_closing_quotes_and_abbreviations():
    words = _words('Dr. Smith said "stop." Then Mr. Jones left.')

    spans = sentence_spans(words)

    assert [s.text for s in spans] == ['Dr. Smith said "stop."', "Then Mr. Jones left."]


def test_sentence_spans_trailing_words_without_punctuation_form_a_span():
    spans = sentence_spans(_words("First one. and then"))

    assert [s.text for s in spans] == ["First one.", "and then"]


def test_sentence_spans_use_script_when_transcript_lacks_punctuation():
    words = _words("the ship ran aground nothing moved for six days")
    script = "The ship ran aground. Nothing moved for six days."

    spans = sentence_spans(words, script_text=script)

    assert [s.text for s in spans] == ["the ship ran aground", "nothing moved for six days"]


def test_sentence_spans_empty():
    assert sentence_spans([]) == []
