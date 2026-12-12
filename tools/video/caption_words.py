"""Convert subtitle files into word-level captions for Remotion compositions.

Remotion's ``CaptionOverlay`` takes ``[{word, startMs, endMs}]``. Pipelines
usually hand over an ``.srt`` (cue-level timing only) or a JSON word-timing
file from a transcriber. This module turns either into caption words.

SRT has no per-word timing, so each cue's span is spread across its words in
proportion to word length. Word text is kept exactly as written in the cue.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# "00:00:01,500 --> 00:00:03,000" (also accepts "." millis and optional hours,
# so WebVTT timing lines parse too).
_TIMING_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)

# A one-letter word still needs on-screen time; this floor keeps short words
# from collapsing to a flash when spread proportionally to length.
_MIN_WORD_WEIGHT = 2


def _to_ms(hours: str | None, minutes: str, seconds: str, millis: str) -> int:
    return (
        int(hours or 0) * 3_600_000
        + int(minutes) * 60_000
        + int(seconds) * 1000
        + int(millis.ljust(3, "0"))
    )


def parse_srt_cues(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start_ms, end_ms, text)`` for every well-formed cue."""
    # "\r\r\n" is what a CRLF file becomes after one more text-mode write.
    normalized = re.sub(r"\r+\n|\r", "\n", text.lstrip("﻿"))
    cues: list[tuple[int, int, str]] = []
    for block in re.split(r"\n[ \t]*\n", normalized.strip()):
        lines = [line for line in block.split("\n") if line.strip()]
        matches = [(i, _TIMING_RE.search(line)) for i, line in enumerate(lines)]
        timing = next(((i, m) for i, m in matches if m is not None), None)
        if timing is None:
            continue
        timing_index, match = timing
        start_ms = _to_ms(*match.group(1, 2, 3, 4))
        end_ms = _to_ms(*match.group(5, 6, 7, 8))
        body = " ".join(line.strip() for line in lines[timing_index + 1:])
        if body and end_ms > start_ms:
            cues.append((start_ms, end_ms, body))
    return cues


def spread_cue_words(start_ms: int, end_ms: int, text: str) -> list[dict[str, Any]]:
    """Split one cue into words, timed proportionally to word length.

    Boundaries are integer ms, contiguous, start at ``start_ms`` and end at
    ``end_ms`` exactly.
    """
    words = text.split()
    if not words:
        return []
    weights = [max(len(word), _MIN_WORD_WEIGHT) for word in words]
    total = sum(weights)
    span = end_ms - start_ms
    boundaries = [start_ms]
    cumulative = 0
    for weight in weights:
        cumulative += weight
        boundaries.append(start_ms + round(span * cumulative / total))
    return [
        {"word": word, "startMs": boundaries[i], "endMs": boundaries[i + 1]}
        for i, word in enumerate(words)
    ]


def srt_to_word_captions(text: str) -> list[dict[str, Any]]:
    """Convert SRT (or WebVTT) text to caption words.

    The last word of each cue carries ``pageBreakAfter`` so CaptionOverlay
    never shows the tail of one cue on the same page as the next.
    """
    captions: list[dict[str, Any]] = []
    for start_ms, end_ms, body in parse_srt_cues(text):
        words = spread_cue_words(start_ms, end_ms, body)
        if words:
            words[-1] = {**words[-1], "pageBreakAfter": True}
        captions.extend(words)
    return captions


def _word_entry_to_caption(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    word = str(entry.get("word", entry.get("text", ""))).strip()
    if not word:
        return None
    try:
        if "startMs" in entry and "endMs" in entry:
            start_ms, end_ms = int(entry["startMs"]), int(entry["endMs"])
        else:
            start_ms = int(round(float(entry["start"]) * 1000))
            end_ms = int(round(float(entry["end"]) * 1000))
    except (KeyError, TypeError, ValueError):
        return None
    if end_ms < start_ms:
        return None
    return {"word": word, "startMs": start_ms, "endMs": end_ms}


def json_to_word_captions(data: Any) -> list[dict[str, Any]]:
    """Convert JSON word timings to caption words.

    Accepts a list of ``{word, start, end}`` (seconds), ``{"words": [...]}``,
    a transcriber-style ``{"segments": [{"words": [...]}]}``, or entries that
    are already ``{word, startMs, endMs}``. Malformed entries are skipped.
    """
    if isinstance(data, dict):
        if isinstance(data.get("words"), list):
            entries = data["words"]
        elif isinstance(data.get("segments"), list):
            entries = [
                word
                for segment in data["segments"]
                if isinstance(segment, dict)
                for word in (segment.get("words") or [])
            ]
        else:
            entries = []
    elif isinstance(data, list):
        entries = data
    else:
        entries = []
    captions = [_word_entry_to_caption(entry) for entry in entries]
    return [caption for caption in captions if caption is not None]


def load_word_captions(path: str | Path) -> list[dict[str, Any]]:
    """Load caption words from an ``.srt``/``.vtt`` or ``.json`` file.

    Raises ``OSError`` if the file cannot be read and ``ValueError`` if a
    ``.json`` file is not valid JSON.
    """
    source = Path(path)
    # Decode bytes ourselves: universal-newline reading turns "\r\r\n" into
    # a blank line, which would split every SRT cue apart.
    text = source.read_bytes().decode("utf-8-sig")
    if source.suffix.lower() == ".json":
        return json_to_word_captions(json.loads(text))
    return srt_to_word_captions(text)
