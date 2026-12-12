"""Wikimedia Commons stock media adapter.

Provides image and video search over Wikimedia Commons using the
MediaWiki API. Commons is a uniquely useful documentary source because
it mixes public-domain historical imagery, recent CC-licensed videos,
and educational media under one searchable catalogue.

Sizes and politeness
--------------------
Commons answers HTTP 429 ("use thumbnail images in sizes listed on
https://w.wiki/GHai") to bursts of original-file downloads, and some
originals are huge (7200x3600 maps, 8K video). So:

- Images: the API is asked for a thumbnail at the size cap
  (``SearchFilters.max_width`` snapped to a standard thumbnail step,
  default 1920). Originals wider than the cap download as that
  thumbnail; smaller web-raster originals download as-is. SVG, TIFF,
  PDF and other non-web formats always download as the rendered
  PNG/JPEG thumbnail. ``extra["original_url"]`` and the original size
  are kept for provenance. ``thumbnail_url`` is the 960px step (the
  smallest standard step at least 640px wide) for contact sheets.
- Videos: originals wider than the cap download as the largest
  transcoded WebM/MP4 derivative within the cap; without one, an
  original over 4096px wide is skipped unless ``max_width`` allows it.
- Downloads from upload/thumb.wikimedia.org carry a descriptive
  User-Agent, are serialized with a minimum interval, honour
  ``Retry-After`` on 429 (``lib/http_retry.py``), and step down through
  smaller standard widths when 429s persist.
"""
from __future__ import annotations

import html
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from lib.http_retry import RetryConfig, classify_failure, download_to_path, get_with_retry
from .base import Candidate, SearchFilters


_API_URL = "https://commons.wikimedia.org/w/api.php"
# Wikimedia's User-Agent policy asks for a descriptive agent with a contact URL.
USER_AGENT = "OpenMontage/1.0 (https://github.com/OpenMontageInc/OpenMontage)"
_USER_AGENT = USER_AGENT
_COMMONS_LICENSE = "Wikimedia Commons (verify per-file license)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Standard thumbnail steps served by Wikimedia production, from
# https://www.mediawiki.org/wiki/Common_thumbnail_sizes (https://w.wiki/GHai).
# Direct thumbnail requests at other widths are rejected.
STANDARD_THUMB_WIDTHS = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)
DEFAULT_IMAGE_MAX_WIDTH = 1920
DEFAULT_VIDEO_MAX_WIDTH = 1920
# Video originals wider than this are skipped (when no derivative fits the
# cap) unless SearchFilters.max_width explicitly allows them.
MAX_VIDEO_ORIGINAL_WIDTH = 4096
# Contact-sheet thumbnail width: the smallest standard step >= 640px.
CONTACT_THUMB_WIDTH = 960
# Fallback widths on persistent 429 stop here; smaller is too soft for video.
_MIN_FALLBACK_WIDTH = 960
_WEB_RASTER_MIMES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_THUMB_STEP_RE = re.compile(r"(^|-)(\d+)px-")

# Polite media downloads: one at a time, at least this far apart.
MIN_MEDIA_INTERVAL_SECONDS = 1.0
_MEDIA_HOSTS = frozenset({"upload.wikimedia.org", "thumb.wikimedia.org"})
_MEDIA_RETRY = RetryConfig(max_attempts=2)
_media_lock = threading.Lock()
_last_media_request = [0.0]

# Stop words stripped from multi-term queries before the cascade runs.
# Commons' CirrusSearch defaults to AND semantics across multi-word
# queries, so each extra common token shrinks the result set fast.
_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into",
    "its", "their", "about", "over", "under", "while", "during",
    "your", "you", "our", "are", "was", "were", "have", "has",
})

# Tokens that refer to other stock archives — useless on Commons and
# will poison the cascade if they end up in top2_or because Commons
# file names don't reference Prelinger or other archives. Keeps the
# cascade parallel to ``archive_org.py``'s own source-hint stripping.
_SOURCE_HINT_TOKENS = frozenset({
    "prelinger", "archive", "archives", "stock", "footage",
})


class WikimediaSource:
    """Adapter for Wikimedia Commons media search."""

    name = "wikimedia"
    display_name = "Wikimedia Commons"
    provider = "wikimedia"
    priority = 25
    install_instructions = (
        "No setup required. Wikimedia Commons media search works without API keys."
    )
    supports = {"video": True, "image": True}

    def is_available(self) -> bool:
        return True

    def search(self, query: str, filters: SearchFilters) -> list[Candidate]:
        """Search Commons via CirrusSearch, cascading from precise to broad.

        Commons' search defaults to AND across multi-word queries, so
        our first diagnostic pass against the P2 query set returned 0
        video results for 10/10 queries — every query was too specific
        to intersect Commons' relatively sparse video holdings.

        The cascade (see ``_build_search_queries``) tries strict first,
        then narrows to 2 distinctive tokens, then to 1 — returning the
        first non-empty video result set.
        """

        for _label, search_text in _build_search_queries(query, filters.kind):
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": search_text,
                "gsrnamespace": 6,
                "gsrlimit": max(1, min(filters.per_page, 50)),
                "gsroffset": max(0, (max(filters.page, 1) - 1) * max(1, min(filters.per_page, 50))),
                "inprop": "url",
                **_info_params(filters),
            }

            r = get_with_retry(
                _API_URL,
                params=params,
                headers={"User-Agent": _USER_AGENT},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json()
            pages = list(((data.get("query") or {}).get("pages") or {}).values())
            if not pages:
                continue
            pages.sort(key=lambda page: int(page.get("index", 0)))

            out: list[Candidate] = []
            for page in pages:
                cand = _page_to_candidate(page, filters)
                if cand is not None:
                    out.append(cand)
            if out:
                return out

        return []

    def download(self, candidate: Candidate, out_path: Path) -> Path:
        """Download the capped rendition, stepping down widths on persistent 429."""
        if not candidate.download_url:
            raise ValueError(f"Candidate {candidate.clip_id} has no download_url")

        out_path = Path(out_path)
        urls = [candidate.download_url, *(candidate.extra.get("fallback_urls") or ())]
        rate_limited: list[str] = []
        for url in urls:
            try:
                return polite_download(url, out_path, timeout=300)
            except Exception as exc:
                if classify_failure(exc) != "rate_limit":
                    raise
                rate_limited.append(url)
        raise OSError(
            f"Wikimedia Commons answered HTTP 429 (too many requests) for "
            f"{candidate.clip_id} at every size tried: {', '.join(rate_limited)}. "
            f"Wait a few minutes before retrying."
        )

    def download_thumbnail(self, candidate: Candidate, out_path: Path) -> Path:
        """Download the contact-sheet thumbnail politely."""
        url = candidate.thumbnail_url or candidate.download_url
        if not url:
            raise ValueError(f"Candidate {candidate.clip_id} has no thumbnail_url")
        return polite_download(url, Path(out_path), timeout=60)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _monotonic() -> float:
    return time.monotonic()


def is_wikimedia_media_url(url: str) -> bool:
    """True for Commons file hosts that rate-limit bursts of downloads."""
    return (urllib.parse.urlsplit(url).hostname or "").lower() in _MEDIA_HOSTS


def polite_download(url: str, out_path: Path, *, timeout: Any = 300) -> Path:
    """Download ``url`` with the project User-Agent and retry policy.

    Requests to Commons media hosts are serialized and spaced at least
    ``MIN_MEDIA_INTERVAL_SECONDS`` apart; a 429's ``Retry-After`` is honoured
    by ``lib.http_retry`` (capped at its ``max_retry_after``).
    """
    headers = {"User-Agent": USER_AGENT}
    if not is_wikimedia_media_url(url):
        return download_to_path(url, out_path, headers=headers, timeout=timeout,
                                config=_MEDIA_RETRY)
    with _media_lock:
        wait = _last_media_request[0] + MIN_MEDIA_INTERVAL_SECONDS - _monotonic()
        if wait > 0:
            _sleep(wait)
        try:
            return download_to_path(url, out_path, headers=headers, timeout=timeout,
                                    config=_MEDIA_RETRY)
        finally:
            _last_media_request[0] = _monotonic()


def snap_thumb_width(width: int) -> int:
    """Largest standard thumbnail step not above ``width`` (at least 120px)."""
    steps = [s for s in STANDARD_THUMB_WIDTHS if 120 <= s <= width]
    return steps[-1] if steps else 120


def _info_params(filters: SearchFilters) -> dict[str, Any]:
    """imageinfo params for images; videoinfo (adds derivatives) otherwise."""
    url_width = snap_thumb_width(filters.max_width or DEFAULT_IMAGE_MAX_WIDTH)
    if (filters.kind or "video").lower() == "image":
        return {
            "prop": "imageinfo|info",
            "iiprop": "url|size|mime|extmetadata|mediatype",
            "iiurlwidth": url_width,
        }
    return {
        "prop": "videoinfo|info",
        "viprop": "url|size|mime|extmetadata|mediatype|derivatives",
        "viurlwidth": url_width,
    }


def _build_search_queries(query: str, kind: str) -> list[tuple[str, str]]:
    """Return a cascade of search queries to try in preference order.

    Commons' CirrusSearch defaults to AND semantics for multi-word
    queries, so a 4-word descriptive query like
    "1950s family watching television" intersects to 0 video hits.
    We walk from specific to loose:

    1. **full** — ``filetype:video <full query>``. Works when Commons
       has a file whose name/description contains all the tokens
       (e.g. "atomic bomb test civil defense" finds
       "Operation Cue 1955").
    2. **top2_or** — ``filetype:video <token1> <token2>`` using the
       two longest non-year tokens. AND-combines at the query level
       but with only 2 terms, it's loose enough to hit most
       documentary queries.
    3. **single_best** — ``filetype:video <longest_token>``.
       Last-resort single-token search. Noisy but non-empty.

    Year tokens are excluded from the distinctive-token picks — they
    rarely correlate with file name matches on Commons.
    """
    user_query = query.strip()
    kind_l = (kind or "video").lower()

    prefix = "filetype:video" if kind_l == "video" else (
        "filetype:image" if kind_l == "image" else ""
    )

    def _wrap(text: str) -> str:
        return f"{prefix} {text}".strip() if prefix else text

    if not user_query:
        return [("default", _wrap(""))]

    tokens = [
        t for t in user_query.split()
        if len(t) >= 3
        and t.lower() not in _STOP_WORDS
        and t.lower() not in _SOURCE_HINT_TOKENS
    ]
    non_year = [t for t in tokens if not _looks_like_year(t)]

    queries: list[tuple[str, str]] = [("full", _wrap(user_query))]

    if len(non_year) >= 2:
        top2 = sorted(non_year, key=lambda t: -len(t))[:2]
        queries.append(("top2_or", _wrap(f"{top2[0]} {top2[1]}")))

    if non_year:
        best = max(non_year, key=len)
        queries.append(("single_best", _wrap(best)))

    return queries


def _looks_like_year(token: str) -> bool:
    bare = token.rstrip("s")
    return bare.isdigit() and len(bare) == 4


@dataclass(frozen=True)
class _Rendition:
    """The file a candidate actually downloads, and its fallbacks."""

    url: str
    width: int
    height: int
    thumbnail_url: str
    fallback_urls: tuple[str, ...] = ()
    derivative: str = ""


def _scaled_height(width: int, height: int, new_width: int) -> int:
    return round(height * new_width / width) if width and height else 0


def _is_thumb_url(url: str) -> bool:
    return "/thumb/" in urllib.parse.urlsplit(url).path


def _thumb_url_width(url: str) -> int:
    """The ``<N>px-`` step in a Commons thumbnail URL's file name (0 if none)."""
    last = urllib.parse.urlsplit(url).path.rpartition("/")[2]
    match = _THUMB_STEP_RE.search(last)
    return int(match.group(2)) if match else 0


def _resize_thumb_url(url: str, width: int) -> str:
    """Same Commons thumbnail at another standard width ('' if not a thumb URL)."""
    parts = urllib.parse.urlsplit(url)
    if "/thumb/" not in parts.path:
        return ""
    head, _, last = parts.path.rpartition("/")
    new_last, count = _THUMB_STEP_RE.subn(lambda m: f"{m.group(1)}{width}px-", last, count=1)
    if not count:
        return ""
    return urllib.parse.urlunsplit(parts._replace(path=f"{head}/{new_last}"))


def _original_thumb_url(original_url: str, width: int) -> str:
    """Standard-width thumbnail URL for a web-raster Commons original."""
    parts = urllib.parse.urlsplit(original_url)
    marker = "/wikipedia/commons/"
    if marker not in parts.path or "/thumb/" in parts.path:
        return ""
    prefix, rest = parts.path.split(marker, 1)
    name = rest.rsplit("/", 1)[-1]
    path = f"{prefix}{marker}thumb/{rest}/{width}px-{name}"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _fallback_steps(served_width: int) -> list[int]:
    """Standard widths below ``served_width`` to try on persistent 429."""
    return [
        s for s in reversed(STANDARD_THUMB_WIDTHS)
        if _MIN_FALLBACK_WIDTH <= s < served_width
    ]


def _image_rendition(
    info: dict[str, Any], mime: str, width: int, height: int, cap: int
) -> Optional[_Rendition]:
    original = info.get("url") or ""
    thumburl = info.get("thumburl") or ""
    if mime in _WEB_RASTER_MIMES and (not width or width <= cap):
        fallbacks = tuple(
            u for s in _fallback_steps(width) if (u := _original_thumb_url(original, s))
        )
        thumb = _original_thumb_url(original, CONTACT_THUMB_WIDTH) if width > CONTACT_THUMB_WIDTH else ""
        return _Rendition(original, width, height, thumb or original, fallbacks)
    if _is_thumb_url(thumburl):
        # thumbwidth/thumbheight echo the request even when a smaller step is
        # served (a 453px TIFF comes back as .../lossy-page1-330px-...).
        served_w = _thumb_url_width(thumburl) or int(info.get("thumbwidth") or cap)
        served_h = _scaled_height(width, height, served_w) or int(info.get("thumbheight") or 0)
        fallbacks = tuple(
            u for s in _fallback_steps(served_w) if (u := _resize_thumb_url(thumburl, s))
        )
        thumb = _resize_thumb_url(thumburl, CONTACT_THUMB_WIDTH) if served_w > CONTACT_THUMB_WIDTH else ""
        return _Rendition(thumburl, served_w, served_h, thumb or thumburl, fallbacks)
    if mime in _WEB_RASTER_MIMES:
        # Wider than the cap but the API sent no scaled thumbnail.
        url = _original_thumb_url(original, cap)
        if not url:
            return None
        fallbacks = tuple(
            u for s in _fallback_steps(cap) if (u := _original_thumb_url(original, s))
        )
        thumb = _original_thumb_url(original, CONTACT_THUMB_WIDTH)
        return _Rendition(url, cap, _scaled_height(width, height, cap), thumb, fallbacks)
    return None  # SVG/TIFF/PDF without a rendered thumbnail: nothing usable


def _best_derivative(derivatives: list[dict[str, Any]], cap: int) -> Optional[dict[str, Any]]:
    """Largest WebM/MP4 transcode no wider than ``cap`` (WebM wins ties)."""
    usable = [
        d for d in derivatives
        if d.get("src")
        and str(d.get("type") or "").lower().startswith(("video/webm", "video/mp4"))
        and 0 < int(d.get("width") or 0) <= cap
    ]
    if not usable:
        return None
    return max(
        usable,
        key=lambda d: (int(d.get("width") or 0), str(d.get("type")).lower().startswith("video/webm")),
    )


def _video_rendition(
    info: dict[str, Any], width: int, height: int, filters: SearchFilters
) -> Optional[_Rendition]:
    original = info.get("url") or ""
    thumburl = info.get("thumburl") or ""
    thumb = _resize_thumb_url(thumburl, CONTACT_THUMB_WIDTH) or thumburl
    cap = filters.max_width or DEFAULT_VIDEO_MAX_WIDTH
    if not width or width <= cap:
        return _Rendition(original, width, height, thumb)
    derivative = _best_derivative(info.get("derivatives") or [], cap)
    if derivative is not None:
        return _Rendition(
            str(derivative["src"]),
            int(derivative.get("width") or 0),
            int(derivative.get("height") or 0),
            thumb,
            derivative=str(derivative.get("transcodekey") or ""),
        )
    if filters.max_width is None and width <= MAX_VIDEO_ORIGINAL_WIDTH:
        return _Rendition(original, width, height, thumb)
    return None


def _page_to_candidate(page: dict[str, Any], filters: SearchFilters) -> Candidate | None:
    infos = page.get("videoinfo") or page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    mime = (info.get("mime") or "").lower()
    kind = _kind_from_mime(mime, page.get("title", ""))

    requested_kind = (filters.kind or "video").lower()
    if requested_kind == "video" and kind != "video":
        return None
    if requested_kind == "image" and kind != "image":
        return None

    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    duration = float(info.get("duration") or 0.0)

    if filters.min_duration is not None and duration and duration < filters.min_duration:
        return None
    if filters.max_duration is not None and duration and duration > filters.max_duration:
        return None
    if filters.orientation and not _matches_orientation(filters.orientation, width, height):
        return None

    if kind == "image":
        cap = snap_thumb_width(filters.max_width or DEFAULT_IMAGE_MAX_WIDTH)
        rendition = _image_rendition(info, mime, width, height, cap)
    else:
        rendition = _video_rendition(info, width, height, filters)
    if rendition is None:
        return None
    if filters.min_width is not None and rendition.width and rendition.width < filters.min_width:
        return None

    meta = info.get("extmetadata") or {}
    object_name = _meta_value(meta, "ObjectName")
    description = _meta_value(meta, "ImageDescription")
    categories = _meta_value(meta, "Categories")
    creator = _meta_value(meta, "Artist")
    license_name = _meta_value(meta, "LicenseShortName")
    usage_terms = _meta_value(meta, "UsageTerms")
    source_tags = " ".join(part for part in (object_name, description, categories) if part).strip()
    if len(source_tags) > 500:
        source_tags = source_tags[:500]

    title = page.get("title", "")
    page_id = str(page.get("pageid") or title.replace("File:", "", 1))
    source_url = info.get("descriptionurl") or page.get("canonicalurl") or ""

    return Candidate(
        source=WikimediaSource.name,
        source_id=page_id,
        source_url=source_url,
        download_url=rendition.url,
        kind=kind,
        width=rendition.width,
        height=rendition.height,
        duration=duration,
        creator=creator,
        license=license_name or usage_terms or _COMMONS_LICENSE,
        source_tags=source_tags,
        thumbnail_url=rendition.thumbnail_url,
        extra={
            "mime": mime,
            "title": title,
            "mediatype": info.get("mediatype"),
            "descriptionshorturl": info.get("descriptionshorturl"),
            "original_url": info.get("url", "") or "",
            "original_width": width,
            "original_height": height,
            "fallback_urls": list(rendition.fallback_urls),
            "derivative": rendition.derivative,
        },
    )


def _kind_from_mime(mime: str, title: str) -> str:
    if mime.startswith("video/") or title.lower().endswith((".webm", ".ogv", ".ogg")):
        return "video"
    return "image"


def _matches_orientation(orientation: str, width: int, height: int) -> bool:
    if not width or not height:
        return True
    if orientation == "landscape":
        return width >= height
    if orientation == "portrait":
        return height > width
    if orientation == "square":
        return width == height
    return True


def _meta_value(meta: dict[str, Any], key: str) -> str:
    raw = ((meta.get(key) or {}).get("value")) or ""
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = _HTML_TAG_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
