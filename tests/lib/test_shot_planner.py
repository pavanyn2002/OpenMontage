"""Shot planning from narration sentence spans: contiguity, hold bounds, determinism."""

from __future__ import annotations

import random

import pytest

from lib.narration_timing import ChapterAudio, Word, merge_chapters, sentence_spans
from lib.shot_planner import Shot, plan_shots

EPS = 1e-6


def _chapter_words(rng: random.Random, n_sentences: int) -> tuple[list[Word], float]:
    """Random narration: sentences of 2-40 words, word gaps 0.02-0.25s, sentence pauses 0.3-1s."""
    words: list[Word] = []
    t = rng.uniform(0.0, 0.4)
    for _ in range(n_sentences):
        count = rng.randint(2, 40)
        for i in range(count):
            dur = rng.uniform(0.15, 0.5)
            token = f"w{len(words)}"
            if i == count - 1:
                token += "."
            elif rng.random() < 0.1:
                token += ","
            words.append(Word(token, round(t, 3), round(t + dur, 3)))
            t += dur + (rng.uniform(0.3, 1.0) if i == count - 1 else rng.uniform(0.02, 0.25))
    return words, round(t + rng.uniform(0.0, 0.5), 3)


def _random_timing(seed: int):
    rng = random.Random(seed)
    chapters = []
    for c in range(rng.randint(1, 4)):
        words, duration = _chapter_words(rng, rng.randint(1, 12))
        chapters.append(ChapterAudio(id=f"ch{c + 1}", duration=duration, words=tuple(words)))
    return merge_chapters(chapters, gap_seconds=rng.choice([0.0, 0.5]))


def _plan(timing, **kwargs) -> list[Shot]:
    return plan_shots(sentence_spans(timing.words), chapter_bounds=timing.chapters, **kwargs)


def _assert_contiguous(shots: list[Shot], end: float) -> None:
    assert shots[0].start == 0.0
    for prev, cur in zip(shots, shots[1:]):
        assert cur.start == prev.end
        assert cur.end > cur.start
    assert shots[-1].end == pytest.approx(end, abs=1e-3)


@pytest.mark.parametrize("seed", range(60))
def test_property_contiguous_from_zero_to_narration_end_plus_tail(seed):
    timing = _random_timing(seed)

    shots = _plan(timing)

    _assert_contiguous(shots, timing.total_seconds + 1.5)


@pytest.mark.parametrize("seed", range(60))
def test_property_broll_shots_within_hold_bounds(seed):
    timing = _random_timing(seed)

    shots = _plan(timing)

    for shot in shots:
        assert shot.duration <= 12.0 + EPS, shot
        if shot.kind == "broll":
            assert shot.duration >= 3.0 - EPS, shot


@pytest.mark.parametrize("seed", range(20))
def test_property_deterministic(seed):
    timing = _random_timing(seed)

    assert _plan(timing) == _plan(timing)


@pytest.mark.parametrize("seed", range(30))
def test_property_title_card_opens_each_chapter(seed):
    timing = _random_timing(seed)

    shots = _plan(timing)

    for chapter in timing.chapters:
        opening = next(s for s in shots if s.chapter_id == chapter.id)
        assert opening.kind == "title_card"
        assert opening.start == pytest.approx(chapter.start, abs=1e-3)
    assert sum(1 for s in shots if s.kind == "title_card") == len(timing.chapters)


@pytest.mark.parametrize("seed", range(30))
def test_property_every_word_is_covered_once(seed):
    timing = _random_timing(seed)

    shots = _plan(timing)

    covered = " ".join(s.narration for s in shots if s.narration).split()
    assert covered == [w.word for w in timing.words]


def test_short_sentences_are_merged():
    words = []
    t = 0.0
    for i in range(8):  # eight one-second sentences
        words.append(Word(f"s{i}.", t, t + 0.8))
        t += 1.0
    spans = sentence_spans(words)

    shots = plan_shots(spans, title_card_seconds=0.0, tail_seconds=0.0)

    assert all(s.duration >= 3.0 - EPS for s in shots)
    assert len(shots) == 2


def test_long_sentence_split_at_largest_pause():
    # One 16-second sentence with a single long pause at ~8.0s.
    words = [Word(f"a{i}", i * 0.5, i * 0.5 + 0.45) for i in range(16)]
    words += [Word(f"b{i}", 9.0 + i * 0.5, 9.0 + i * 0.5 + 0.45) for i in range(14)]
    words[-1] = Word("end.", words[-1].start, words[-1].end)

    shots = plan_shots(sentence_spans(words), title_card_seconds=0.0, tail_seconds=0.0)

    assert len(shots) >= 2
    cut = shots[0].end
    assert 7.95 <= cut <= 9.0
    assert shots[0].narration.split()[-1] == "a15"


def test_no_chapters_means_no_title_card():
    words = [Word("Hello.", 0.0, 4.0)]

    shots = plan_shots(sentence_spans(words))

    assert [s.kind for s in shots] == ["broll"]
    assert shots[0].end == pytest.approx(5.5)
    assert shots[0].chapter_id is None


def test_short_chapter_content_is_absorbed_into_title_card():
    timing = merge_chapters([
        ChapterAudio(id="ch1", duration=5.0, words=(Word("Brief.", 0.5, 4.5),)),
        ChapterAudio(id="ch2", duration=8.0, words=(Word("Longer one here.", 0.5, 7.5),)),
    ])

    shots = _plan(timing)

    ch1 = [s for s in shots if s.chapter_id == "ch1"]
    assert [s.kind for s in ch1] == ["title_card"]
    assert ch1[0].end == pytest.approx(5.0)


def test_shot_to_dict_uses_scene_plan_field_names():
    timing = merge_chapters([ChapterAudio(id="ch1", duration=10.0, words=(Word("Hi.", 4.0, 9.0),))])

    payload = [s.to_dict() for s in _plan(timing)]

    assert payload[0]["type"] == "text_card"
    assert payload[0]["id"] == "ch1_title"
    assert payload[1]["type"] == "broll"
    assert payload[1]["id"] == "ch1_shot01"
    assert set(payload[1]) >= {"start_seconds", "end_seconds", "duration_seconds",
                               "narration", "chapter_id"}


def test_to_scene_is_schema_valid_scene_plan_entry():
    """scene-director builds scenes from to_scene(); a full scene_plan built
    that way must pass the scene_plan schema (scenes reject unknown keys)."""
    from schemas.artifacts import validate_artifact

    timing = merge_chapters([ChapterAudio(id="ch1", duration=10.0, words=(Word("Hi.", 4.0, 9.0),))])
    shots = _plan(timing)

    scenes = [s.to_scene(description="container ship aerial") for s in shots]
    validate_artifact("scene_plan", {"version": "1.0", "scenes": scenes})

    slot = shots[1].to_slot()
    assert slot["scene_id"] == shots[1].id
    assert slot["narration"] == shots[1].narration
    assert slot["duration_seconds"] == shots[1].duration
    assert slot["chapter_id"] == "ch1"


def test_invalid_hold_settings_raise():
    with pytest.raises(ValueError):
        plan_shots([], min_hold=5.0, max_hold=4.0)
