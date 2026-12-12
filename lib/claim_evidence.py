"""Deterministic text evidence for fact-checking claims against source text.

Pure functions with no I/O, used by ``tools/analysis/claim_verifier.py``:

* sentence splitting and 1-3 sentence passages,
* a small BM25 ranker (no dependencies) plus a claim-term coverage ratio,
* extraction and normalization of the checkable facts in a claim: numbers
  (digits, number words, scales, percentages, currency, ranges, years,
  decades), dates (full, month-year, month-day, ISO), and quoted strings,
* checking which of those facts a passage contains, misses, or contradicts.

The checks are literal on purpose. A number is "found" when the same value
appears in the passage; anything subtler (rounding, "more than", paraphrase)
is left for the reader of the passage to judge.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Optional

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his
    how i if in into is it its itself just me more most my myself no nor not now of off
    on once only or other our ours out over own same she should so some such than that
    the their theirs them then there these they this those through to too under until
    up very was we were what when where which while who whom why will with would you
    your yours less fewer roughly around approximately nearly almost about estimated
    some per cent percent
    """.split()
)

_UNIT_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALE_WORDS = {
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
    "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
}
_DIGIT_SCALES = {**_SCALE_WORDS, "bn": 1_000_000_000, "mn": 1_000_000}
NUMBER_WORDS = frozenset({*_UNIT_WORDS, *_TENS_WORDS, *_SCALE_WORDS})

_CURRENCY_SYMBOLS = {"us$": "USD", "a$": "AUD", "c$": "CAD", "$": "USD", "€": "EUR",
                     "£": "GBP", "¥": "JPY", "₹": "INR"}
_CURRENCY_CODES = ("USD", "EUR", "GBP", "JPY", "INR", "CAD", "AUD")
_CURRENCY_WORDS = {"dollars": "USD", "dollar": "USD", "euros": "EUR", "euro": "EUR",
                   "pounds": "GBP", "yen": "JPY", "rupees": "INR"}

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

_ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof st jr sr vs etc e.g i.e u.s u.k u.n inc ltd co corp no fig
    jan feb mar apr jun jul aug sep sept oct nov dec gen col lt sgt capt rev gov sen
    rep approx est mt ft
    """.split()
)

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumberMention:
    """A number in text. ``value`` is the low end when ``kind == "range"``."""

    raw: str
    value: float
    kind: str  # number | percent | currency | year | decade | range
    unit: Optional[str] = None  # stemmed noun right after the number ("people")
    currency: Optional[str] = None
    high: Optional[float] = None
    is_percent: bool = False
    start: int = 0
    end: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"raw": self.raw, "value": _num(self.value), "kind": self.kind}
        if self.high is not None:
            out["high"] = _num(self.high)
        if self.unit:
            out["unit"] = self.unit
        if self.currency:
            out["currency"] = self.currency
        return out


@dataclass(frozen=True)
class DateMention:
    raw: str
    year: Optional[int]
    month: int
    day: Optional[int]
    start: int = 0
    end: int = 0

    @property
    def normalized(self) -> str:
        if self.year is None:
            return f"--{self.month:02d}-{self.day:02d}"
        if self.day is None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {"raw": self.raw, "normalized": self.normalized}


@dataclass(frozen=True)
class ClaimFacts:
    numbers: tuple[NumberMention, ...]
    dates: tuple[DateMention, ...]
    quotes: tuple[str, ...]

    @property
    def checkable(self) -> bool:
        return bool(self.numbers or self.dates or self.quotes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "numbers": [n.to_dict() for n in self.numbers],
            "dates": [d.to_dict() for d in self.dates],
            "quotes": list(self.quotes),
        }


@dataclass(frozen=True)
class Passage:
    text: str
    sentence_ids: tuple[int, ...]


@dataclass(frozen=True)
class RankedPassage:
    passage: Passage
    score: float
    coverage: float


def _num(value: float) -> float | int:
    return int(value) if float(value).is_integer() else value


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_M = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"
_DATE_PATTERNS = (
    re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<mn>\d{2})-(?P<d>\d{2})(?!\d)"),
    re.compile(rf"\b(?P<m>{_M})\b\.?\s+(?P<d>\d{{1,2}}){_ORD}\b(?:,?\s+(?P<y>\d{{4}})\b)?", re.I),
    re.compile(rf"\b(?P<d>\d{{1,2}}){_ORD}\s+(?:of\s+)?(?P<m>{_M})\b\.?(?:,?\s+(?P<y>\d{{4}})\b)?", re.I),
    re.compile(rf"\b(?P<m>{_M})\b\.?,?\s+(?P<y>\d{{4}})\b", re.I),
)


def _date_from_match(match: re.Match[str]) -> Optional[DateMention]:
    groups = match.groupdict()
    if groups.get("mn"):
        month = int(groups["mn"])
    else:
        name = groups["m"]
        if not name[0].isupper():  # "may", "march" as ordinary words
            return None
        month = _MONTHS[name.lower()]
    day = int(groups["d"]) if groups.get("d") else None
    year = int(groups["y"]) if groups.get("y") else None
    if not 1 <= month <= 12 or (day is not None and not 1 <= day <= 31):
        return None
    raw = match.group(0).rstrip(".,")
    return DateMention(raw, year, month, day, match.start(), match.start() + len(raw))


def extract_dates(text: str) -> list[DateMention]:
    """Full dates, month-year, month-day and ISO dates; longest match wins."""
    candidates = [
        date
        for pattern in _DATE_PATTERNS
        for match in pattern.finditer(text)
        if (date := _date_from_match(match)) is not None
    ]
    candidates.sort(key=lambda d: (d.start, -(d.end - d.start)))
    chosen: list[DateMention] = []
    for date in candidates:
        if not chosen or date.start >= chosen[-1].end:
            chosen.append(date)
        elif (date.end - date.start) > (chosen[-1].end - chosen[-1].start) and date.start == chosen[-1].start:
            chosen[-1] = date
    return chosen


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

_SYM = r"US\$|A\$|C\$|\$|€|£|¥|₹"
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"thousand|million|billion|trillion|bn|mn"
_PCT = r"\s?%|\s+percent\b|\s+per\s+cent\b"
_DIGIT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.,\-])"
    rf"(?:(?P<sym>{_SYM})\s?|(?P<code>{'|'.join(_CURRENCY_CODES)})\s)?"
    rf"(?P<n1>{_NUM})(?:\s?(?P<s1>{_SCALE})\b)?(?P<p1>{_PCT})?"
    rf"(?:(?:\s*[-–—]\s*|\s+to\s+)(?:{_SYM})?(?P<n2>{_NUM})(?:\s?(?P<s2>{_SCALE})\b)?(?P<p2>{_PCT})?)?"
    rf"(?P<decade>s\b)?(?![A-Za-z0-9])",
    re.I,
)
_W = "|".join(sorted([*NUMBER_WORDS, "a", "an", "and"], key=len, reverse=True))
_WORD_RUN_RE = re.compile(rf"\b(?:{_W})(?:(?:\s+|-)(?:{_W}))*\b", re.I)
_TRAIL_PCT_RE = re.compile(_PCT, re.I)
_TRAIL_CUR_RE = re.compile(rf"\s+({'|'.join(_CURRENCY_WORDS)})\b", re.I)
_TRAIL_UNIT_RE = re.compile(r"\s+([a-z][a-z'\-]*[a-z])\b")  # lowercase nouns only
_ONE_SKIP_AFTER = {"of", "another", "day", "time"}
_ONE_SKIP_BEFORE = {"no", "any", "some", "every", "the", "this", "that", "each", "which"}


def parse_number_words(words: str) -> int:
    """Value of an English number phrase: "three hundred and five" -> 305."""
    total = current = 0
    for word in re.findall(r"[a-z]+", words.lower()):
        if word in ("a", "an"):
            current = max(current, 1)
        elif word in _UNIT_WORDS:
            current += _UNIT_WORDS[word]
        elif word in _TENS_WORDS:
            current += _TENS_WORDS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in _SCALE_WORDS:
            total += max(current, 1) * _SCALE_WORDS[word]
            current = 0
    return total + current


def _trailing(text: str, end: int, allow_pct: bool) -> tuple[int, bool, Optional[str], Optional[str]]:
    """Percent marker, currency word and unit noun following a number."""
    is_pct = False
    if allow_pct and (m := _TRAIL_PCT_RE.match(text, end)):
        is_pct, end = True, m.end()
    currency = None
    if m := _TRAIL_CUR_RE.match(text, end):
        currency, end = _CURRENCY_WORDS[m.group(1).lower()], m.end()
    unit = None
    if not is_pct and not currency and (m := _TRAIL_UNIT_RE.match(text, end)):
        word = m.group(1)
        if word not in STOPWORDS and word not in NUMBER_WORDS:
            unit = _stem(word)
    return end, is_pct, currency, unit


def _kind(value: float, raw_num: str, *, pct: bool, currency: Optional[str], unit: Optional[str],
          scaled: bool, decade: bool) -> str:
    if pct:
        return "percent"
    if currency:
        return "currency"
    if decade:
        return "decade"
    plain_int = raw_num.isdigit() and len(raw_num) == 4
    if plain_int and not scaled and unit is None and 1000 <= value <= 2199:
        return "year"
    return "number"


def _digit_value(num: str, scale: Optional[str]) -> float:
    value = float(num.replace(",", ""))
    return value * _DIGIT_SCALES[scale.lower()] if scale else value


def _digit_mentions(text: str) -> list[NumberMention]:
    out: list[NumberMention] = []
    for m in _DIGIT_RE.finditer(text):
        g = m.groupdict()
        s1, s2 = g["s1"], g["s2"]
        low = _digit_value(g["n1"], s1 or s2)
        high = _digit_value(g["n2"], s2) if g["n2"] else None
        pct = bool(g["p1"] or g["p2"])
        currency = None
        if g["sym"]:
            currency = _CURRENCY_SYMBOLS[g["sym"].lower()]
        elif g["code"]:
            currency = g["code"].upper()
        end, trail_pct, trail_cur, unit = _trailing(text, m.end(), allow_pct=False)
        currency = currency or trail_cur
        raw = m.group(0)
        if high is not None:
            kind = "range"
        else:
            kind = _kind(low, g["n1"], pct=pct, currency=currency, unit=unit,
                         scaled=bool(s1), decade=bool(g["decade"]))
        out.append(NumberMention(raw, low, kind, unit, currency, high, pct, m.start(), m.end()))
    return out


def _segments(tokens: list[tuple[str, int, int]]) -> list[list[tuple[str, int, int]]]:
    """Split a run of number words into separate numbers."""
    segments: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []

    def close() -> None:
        nonlocal current
        if any(w in NUMBER_WORDS for w, _, _ in current):
            segments.append(current)
        current = []

    for i, tok in enumerate(tokens):
        word = tok[0]
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        prev = current[-1][0] if current else ""
        if word == "and":
            if prev in _SCALE_WORDS and (nxt in _UNIT_WORDS or nxt in _TENS_WORDS):
                continue
            close()
        elif word in ("a", "an"):
            close()
            if nxt in _SCALE_WORDS:
                current = [tok]
        elif word in _SCALE_WORDS:
            current.append(tok)
        else:  # unit or tens word
            joinable = prev in _SCALE_WORDS or (prev in _TENS_WORDS and word in _UNIT_WORDS and _UNIT_WORDS[word] < 10)
            if current and not joinable:
                close()
            current.append(tok)
    close()
    return segments


def _word_mentions(text: str) -> list[NumberMention]:
    out: list[NumberMention] = []
    for run in _WORD_RUN_RE.finditer(text):
        tokens = [(t.group(0).lower(), t.start(), t.end())
                  for t in re.finditer(r"[A-Za-z]+", run.group(0))]
        tokens = [(w, run.start() + s, run.start() + e) for w, s, e in tokens]
        for seg in _segments(tokens):
            start, end = seg[0][1], seg[-1][2]
            words = [w for w, _, _ in seg]
            if words == ["one"]:
                before = re.findall(r"[A-Za-z]+", text[max(0, start - 20):start])
                after = re.match(r"\s+([A-Za-z]+)", text[end:])
                if (before and before[-1].lower() in _ONE_SKIP_BEFORE) or (
                    after and after.group(1).lower() in _ONE_SKIP_AFTER
                ):
                    continue
            value = float(parse_number_words(" ".join(words)))
            end2, pct, currency, unit = _trailing(text, end, allow_pct=True)
            kind = "percent" if pct else "currency" if currency else "number"
            out.append(NumberMention(text[start:end], value, kind, unit, currency, None, pct, start, end))
    return out


def _mask(text: str, spans: Iterable[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _numbers_and_dates(text: str) -> tuple[list[NumberMention], list[DateMention]]:
    dates = extract_dates(text)
    masked = _mask(text, ((d.start, d.end) for d in dates))
    digits = _digit_mentions(masked)
    words = _word_mentions(_mask(masked, ((n.start, n.end) for n in digits)))
    numbers = sorted(digits + words, key=lambda n: n.start)
    return numbers, dates


def extract_numbers(text: str) -> list[NumberMention]:
    """Numbers outside of dates, in reading order."""
    return _numbers_and_dates(text)[0]


# ---------------------------------------------------------------------------
# Quotes
# ---------------------------------------------------------------------------

_QUOTE_RE = re.compile(r"“([^”]+)”|\"([^\"]+)\"|‘(.+?)’(?![A-Za-z])")
_QUOTE_CHARS = str.maketrans({"“": " ", "”": " ", "‘": "'", "’": "'", '"': " ", "–": "-", "—": "-"})


def extract_quotes(text: str) -> list[str]:
    return [next(g for g in m.groups() if g is not None).strip() for m in _QUOTE_RE.finditer(text)]


def _normalize_for_quote(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS).casefold()
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """Exact match after quote, dash, case and whitespace normalization.

    An ellipsis in the quote splits it into fragments that must all appear,
    in order.
    """
    haystack = _normalize_for_quote(text)
    pos = 0
    for fragment in re.split(r"\.\.\.|…", _normalize_for_quote(quote)):
        fragment = fragment.strip(" .,;:!?'")
        if not fragment:
            continue
        found = haystack.find(fragment, pos)
        if found < 0:
            return False
        pos = found + len(fragment)
    return True


# ---------------------------------------------------------------------------
# Checking claim facts against a passage
# ---------------------------------------------------------------------------


def extract_facts(text: str) -> ClaimFacts:
    numbers, dates = _numbers_and_dates(text)
    return ClaimFacts(tuple(numbers), tuple(dates), tuple(extract_quotes(text)))


def _number_matches(claim: NumberMention, source: NumberMention) -> bool:
    if claim.is_percent != source.is_percent:
        return False
    if claim.currency and source.currency and claim.currency != source.currency:
        return False
    # "400 metres" is not evidence for "400 feet": when both sides name a unit
    # noun, it must be the same one. A bare source number still matches.
    if claim.unit and source.unit and claim.unit != source.unit:
        return False
    return _same(claim.value, source.value) or (source.high is not None and _same(claim.value, source.high))


def _number_found(claim: NumberMention, pool: list[NumberMention]) -> bool:
    if claim.high is None:
        return any(_number_matches(claim, s) for s in pool)
    for s in pool:
        if s.high is not None and _same(claim.value, s.value) and _same(claim.high, s.high):
            return True
    low = NumberMention(claim.raw, claim.value, "number", is_percent=claim.is_percent, currency=claim.currency)
    high = NumberMention(claim.raw, claim.high, "number", is_percent=claim.is_percent, currency=claim.currency)
    return _number_found(low, pool) and _number_found(high, pool)


def _context(n: NumberMention) -> Optional[str]:
    if n.is_percent:
        return "percent"
    return n.currency or n.unit


def _number_conflicts(claim: NumberMention, pool: list[NumberMention]) -> list[dict[str, str]]:
    ctx = _context(claim)
    if ctx is None:
        return []
    return [{"claim": claim.raw, "source": s.raw, "context": ctx}
            for s in pool if _context(s) == ctx and not _same(s.value, claim.value)]


def _date_found(claim: DateMention, dates: list[DateMention]) -> bool:
    return any(
        d.month == claim.month
        and (claim.year is None or d.year == claim.year)
        and (claim.day is None or d.day == claim.day)
        for d in dates
    )


def _date_conflicts(claim: DateMention, dates: list[DateMention]) -> list[dict[str, str]]:
    if claim.day is None:
        return []
    return [{"claim": claim.raw, "source": d.raw, "context": "date"}
            for d in dates
            if d.month == claim.month and d.day is not None and d.day != claim.day
            and (claim.year is None or d.year is None or d.year == claim.year)]


def check_facts(facts: ClaimFacts, text: str) -> dict[str, list]:
    """Which claim numbers, dates and quotes appear in ``text``.

    ``numbers_found`` / ``numbers_missing`` list the claim's own wording of each
    number and date. ``numbers_conflicting`` lists source values that share the
    claim value's context (same unit noun, percent, currency, or same month for a
    day-precise date) but differ, for claim values that were not found.
    """
    pool, dates = _numbers_and_dates(text)
    # A year written inside a full date still counts as that year.
    pool = pool + [NumberMention(d.raw, float(d.year), "year") for d in dates if d.year is not None]
    found: list[str] = []
    missing: list[str] = []
    conflicting: list[dict[str, str]] = []
    for n in facts.numbers:
        if _number_found(n, pool):
            found.append(n.raw)
        else:
            missing.append(n.raw)
            conflicting.extend(_number_conflicts(n, pool))
    for d in facts.dates:
        if _date_found(d, dates):
            found.append(d.raw)
        else:
            missing.append(d.raw)
            conflicting.extend(_date_conflicts(d, dates))
    quotes_found = [q for q in facts.quotes if quote_in_text(q, text)]
    return {
        "numbers_found": found,
        "numbers_missing": missing,
        "numbers_conflicting": conflicting,
        "quotes_found": quotes_found,
        "quotes_missing": [q for q in facts.quotes if q not in quotes_found],
    }


# ---------------------------------------------------------------------------
# Sentences and passages
# ---------------------------------------------------------------------------

_BOUNDARY_RE = re.compile(r"[.!?]+[\"'”’)\]]*\s+")


def _is_boundary(paragraph: str, match: re.Match[str]) -> bool:
    nxt = paragraph[match.end():match.end() + 1]
    if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in "\"'“‘(["):
        return False
    before = re.search(r"(\S+)$", paragraph[:match.start() + 1])
    word = before.group(1).lstrip("(\"'“‘[").rstrip(".").lower() if before else ""
    if word in _ABBREVIATIONS:
        return False
    return not (len(word) == 1 and word.isalpha())  # initials: "J. Smith"


def split_sentences(text: str) -> list[list[str]]:
    """Paragraphs (split on newlines) of sentences."""
    paragraphs: list[list[str]] = []
    for paragraph in text.split("\n"):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        sentences, start = [], 0
        for match in _BOUNDARY_RE.finditer(paragraph):
            if _is_boundary(paragraph, match):
                sentences.append(paragraph[start:match.end()].strip())
                start = match.end()
        if paragraph[start:].strip():
            sentences.append(paragraph[start:].strip())
        paragraphs.append(sentences)
    return paragraphs


def build_passages(text: str, max_sentences: int = 3, max_words: int = 80) -> list[Passage]:
    """Overlapping windows of 1-3 consecutive sentences within a paragraph.

    One window starts at every sentence and grows while it stays under
    ``max_words``; ``sentence_ids`` are global so overlaps can be detected.
    """
    passages: list[Passage] = []
    offset = 0
    for sentences in split_sentences(text):
        for i in range(len(sentences)):
            window = [i]
            words = len(sentences[i].split())
            for j in range(i + 1, min(i + max_sentences, len(sentences))):
                words += len(sentences[j].split())
                if words > max_words:
                    break
                window.append(j)
            passages.append(Passage(" ".join(sentences[k] for k in window),
                                    tuple(offset + k for k in window)))
        offset += len(sentences)
    return passages


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercased, accent-stripped, plural-stemmed tokens without stopwords."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) with the non-negative Lucene IDF."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.avg_len = (sum(len(d) for d in docs) / len(docs)) if docs else 0.0
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str]) -> list[float]:
        terms = set(query)
        scores = []
        for doc in self.docs:
            tf: dict[str, int] = {}
            for term in doc:
                if term in terms:
                    tf[term] = tf.get(term, 0) + 1
            norm = self.k1 * (1 - self.b + self.b * len(doc) / (self.avg_len or 1))
            scores.append(sum(self.idf[t] * f * (self.k1 + 1) / (f + norm) for t, f in tf.items()))
        return scores


def _content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if not t.isdigit() and t not in NUMBER_WORDS}


def term_coverage(claim: str, passage: str) -> float:
    """Share of the claim's content words (numbers excluded) found in the passage."""
    terms = _content_terms(claim)
    if not terms:
        return 0.0
    return len(terms & set(tokenize(passage))) / len(terms)


def rank_passages(claim: str, passages: list[Passage], top_k: int) -> list[RankedPassage]:
    """Top-k passages by BM25, skipping any that overlap a better one."""
    if not passages:
        return []
    scores = BM25([tokenize(p.text) for p in passages]).score(tokenize(claim))
    order = sorted(range(len(passages)), key=lambda i: (-scores[i], i))
    picked: list[RankedPassage] = []
    used: set[int] = set()
    for i in order:
        if len(picked) >= top_k or scores[i] <= 0:
            break
        ids = set(passages[i].sentence_ids)
        if ids & used:
            continue
        used |= ids
        picked.append(RankedPassage(passages[i], round(scores[i], 4),
                                    round(term_coverage(claim, passages[i].text), 4)))
    return picked
