"""Narration word timings: read them, merge chapters, split into sentences.

Turns the output of ``transcriber`` (or of a TTS provider that returns
timestamps) into one timeline for the whole film, written as ``timing.json``::

    {"chapters": [{"id": "ch1", "start": 0.0, "end": 71.4, "path": "..."}],
     "words": [{"word": "In", "start": 0.12, "end": 0.24}, ...]}

All times are seconds. Every type here is a frozen dataclass; functions return
new objects and never mutate their inputs.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_ROUND = 3

# Sentence-final punctuation, optionally followed by closing quotes/brackets.
_CLOSERS = "\"'”’)]"
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*$")
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "etc", "inc", "ltd",
    "co", "corp", "gen", "col", "lt", "sgt", "capt", "rev", "no", "fig", "approx",
    "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
})
_NORMALIZE = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True)
class Word:
    word: str
    start: float
    end: float

    def shifted(self, offset: float) -> "Word":
        return replace(
            self,
            start=round(self.start + offset, _ROUND),
            end=round(self.end + offset, _ROUND),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"word": self.word, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class ChapterAudio:
    """One chapter's narration file and its words, timed from the file's start."""

    id: str
    duration: float
    words: tuple[Word, ...]
    path: str = ""


@dataclass(frozen=True)
class ChapterTiming:
    id: str
    start: float
    end: float
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "start": self.start, "end": self.end, "path": self.path}


@dataclass(frozen=True)
class Timing:
    chapters: tuple[ChapterTiming, ...]
    words: tuple[Word, ...]

    @property
    def total_seconds(self) -> float:
        ends = [c.end for c in self.chapters] + [w.end for w in self.words]
        return max(ends, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapters": [c.to_dict() for c in self.chapters],
            "words": [w.to_dict() for w in self.words],
        }

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Timing":
        chapters = tuple(
            ChapterTiming(
                id=str(c["id"]),
                start=float(c["start"]),
                end=float(c["end"]),
                path=str(c.get("path") or ""),
            )
            for c in data.get("chapters") or []
        )
        return cls(chapters=chapters, words=tuple(_words_from_entries(data.get("words") or [])))

    @classmethod
    def load(cls, path: str | Path) -> "Timing":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Span:
    """A run of consecutive words (normally one sentence)."""

    words: tuple[Word, ...]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return " ".join(w.word for w in self.words)


# ------------------------------------------------------------------ readers


def _unwrap(result: Any) -> Any:
    """Accept a ToolResult, its ``data`` dict, or the payload itself."""
    data = getattr(result, "data", None)
    if isinstance(data, Mapping):
        return data
    if isinstance(result, Mapping) and isinstance(result.get("data"), Mapping):
        return result["data"]
    return result


def _first_number(entry: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, (int, float)):
            scale = 0.001 if key.lower().endswith("ms") else 1.0
            return float(value) * scale
    return None


_TEXT_KEYS = ("word", "text", "token")
_START_KEYS = ("start", "start_time", "startTime", "start_seconds", "start_time_ms", "startTimeMs", "start_ms")
_END_KEYS = ("end", "end_time", "endTime", "end_seconds", "end_time_ms", "endTimeMs", "end_ms")


def _entry_text(entry: Mapping[str, Any]) -> str | None:
    for key in _TEXT_KEYS:
        if isinstance(entry.get(key), str):
            return entry[key]
    return None


def _words_from_entries(entries: Iterable[Mapping[str, Any]]) -> list[Word]:
    words: list[Word] = []
    for entry in entries:
        text = (_entry_text(entry) or "").strip()
        start = _first_number(entry, _START_KEYS)
        end = _first_number(entry, _END_KEYS)
        if not text or start is None or end is None:
            continue
        words.append(Word(text, round(start, _ROUND), round(end, _ROUND)))
    return words


def _group_characters(chars: Sequence[str], starts: Sequence[float], ends: Sequence[float]) -> list[Word]:
    """Group character timings into whitespace-delimited words."""
    if not (len(chars) == len(starts) == len(ends)):
        raise ValueError("character alignment lists have different lengths")
    text, owner = "", []
    for i, piece in enumerate(chars):
        text += piece
        owner.extend([i] * len(piece))
    return [
        Word(
            m.group(),
            round(float(starts[owner[m.start()]]), _ROUND),
            round(float(ends[owner[m.end() - 1]]), _ROUND),
        )
        for m in re.finditer(r"\S+", text)
    ]


def words_from_transcriber(result_data: Any) -> list[Word]:
    """Words from ``transcriber`` output (``segments[].words``, else ``word_timestamps``)."""
    data = _unwrap(result_data)
    if not isinstance(data, Mapping):
        raise ValueError("transcriber result must be a dict")
    entries = [w for seg in data.get("segments") or [] for w in seg.get("words") or []]
    if not entries:
        entries = list(data.get("word_timestamps") or [])
    return _words_from_entries(entries)


def _words_from_mapping(data: Mapping[str, Any]) -> list[Word] | None:
    if "characters" in data and "character_start_times_seconds" in data:
        return _group_characters(
            data["characters"], data["character_start_times_seconds"], data["character_end_times_seconds"]
        )
    if "characters" in data and "characterStartTimeSeconds" in data:
        return _group_characters(
            data["characters"], data["characterStartTimeSeconds"], data["characterEndTimeSeconds"]
        )
    if "graph_chars" in data and "graph_times" in data:
        times = data["graph_times"]
        return _group_characters(data["graph_chars"], [t[0] for t in times], [t[1] for t in times])
    if "words" in data and "wordStartTimeSeconds" in data:
        return [
            Word(str(w).strip(), round(float(s), _ROUND), round(float(e), _ROUND))
            for w, s, e in zip(data["words"], data["wordStartTimeSeconds"], data["wordEndTimeSeconds"])
            if str(w).strip()
        ]
    if isinstance(data.get("sentences"), list):
        return _words_from_entries(w for s in data["sentences"] for w in s.get("words") or [])
    return None


# Keys under which providers nest their timestamps, in priority order.
_NESTED_KEYS = (
    "word_timestamps", "wordAlignment", "alignment", "normalized_alignment",
    "audio_timestamps", "timestamps", "timestampInfo", "characterAlignment",
)


def _words_from_any(data: Any) -> list[Word] | None:
    if isinstance(data, list):
        return _words_from_list(data)
    if not isinstance(data, Mapping):
        return None
    direct = _words_from_mapping(data)
    if direct is not None:
        return direct
    for key in _NESTED_KEYS:
        if data.get(key):
            found = _words_from_any(data[key])
            if found:
                return found
    return None


def _words_from_list(items: list[Any]) -> list[Word] | None:
    entries = [i for i in items if isinstance(i, Mapping)]
    if not entries:
        return None
    if all("characters" in e for e in entries):  # chunked character alignment
        return [w for e in entries for w in (_words_from_mapping(e) or [])]
    texts = [_entry_text(e) or "" for e in entries]
    if any(t and not t.strip() for t in texts):  # whitespace entries => character level
        starts = [_first_number(e, _START_KEYS) or 0.0 for e in entries]
        ends = [_first_number(e, _END_KEYS) or 0.0 for e in entries]
        return _group_characters(texts, starts, ends)
    return _words_from_entries(entries)


def words_from_tts_timestamps(data: Any) -> list[Word]:
    """Words from a TTS provider's timestamps, whatever shape it returned.

    Supported: ``word_timestamps`` lists (ElevenLabs, Grok, HeyGen tools),
    ElevenLabs character ``alignment``, Grok ``audio_timestamps``
    (graph_chars/graph_times), HeyGen ``original_characters`` lists, Inworld
    ``timestampInfo`` word or character alignment, fal ``timestamps`` lists of
    ``{text, start, end}``, and Doubao ``sentences[].words``. Keys ending in
    ``ms`` are read as milliseconds.
    """
    words = _words_from_any(_unwrap(data))
    if words is None:
        raise ValueError("unrecognised TTS timestamp shape")
    return words


# ------------------------------------------------------------------ merging


def merge_chapters(chapters: Sequence[ChapterAudio], *, gap_seconds: float = 0.0) -> Timing:
    """One timeline: each chapter starts where the previous ended, plus ``gap_seconds``."""
    timings: list[ChapterTiming] = []
    words: list[Word] = []
    cursor = 0.0
    for index, chapter in enumerate(chapters):
        start = round(cursor + (gap_seconds if index else 0.0), _ROUND)
        end = round(start + float(chapter.duration), _ROUND)
        timings.append(ChapterTiming(id=chapter.id, start=start, end=end, path=chapter.path))
        words.extend(w.shifted(start) for w in chapter.words)
        cursor = end
    return Timing(chapters=tuple(timings), words=tuple(words))


# ------------------------------------------------------------------ sentences


def _ends_sentence(token: str) -> bool:
    if not _SENTENCE_END.search(token):
        return False
    bare = token.rstrip(_CLOSERS)
    if bare.endswith(".") and not bare.endswith(".."):
        stem = bare[:-1].lower()
        if stem in _ABBREVIATIONS or (len(stem) == 1 and stem.isalpha()):
            return False
    return True


def _normalize(token: str) -> str:
    return _NORMALIZE.sub("", token.lower())


def _script_boundaries(words: Sequence[Word], script_text: str) -> set[int]:
    """Indices of words that end a sentence, found by aligning words to the script."""
    script_tokens = script_text.split()
    script_norm = [_normalize(t) for t in script_tokens]
    word_norm = [_normalize(w.word) for w in words]
    matcher = difflib.SequenceMatcher(a=script_norm, b=word_norm, autojunk=False)
    script_to_word: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            script_to_word[block.a + k] = block.b + k
    boundaries: set[int] = set()
    for index, token in enumerate(script_tokens):
        if _ends_sentence(token):
            # Fall back to the closest earlier matched token when this one was not matched.
            for j in range(index, -1, -1):
                if j in script_to_word:
                    boundaries.add(script_to_word[j])
                    break
    return boundaries


def sentence_spans(words: Sequence[Word], script_text: str | None = None) -> list[Span]:
    """Split words into sentences.

    Without ``script_text`` a sentence ends at a word token ending in ``. ! ? …``
    (closing quotes allowed; common abbreviations and initials excluded). With
    ``script_text`` the boundaries come from the script, aligned to the words,
    which helps when the transcript lost its punctuation.
    """
    if not words:
        return []
    if script_text:
        boundaries = _script_boundaries(words, script_text)
    else:
        boundaries = {i for i, w in enumerate(words) if _ends_sentence(w.word)}
    spans: list[Span] = []
    current: list[Word] = []
    for index, word in enumerate(words):
        current.append(word)
        if index in boundaries:
            spans.append(Span(tuple(current)))
            current = []
    if current:
        spans.append(Span(tuple(current)))
    return spans
