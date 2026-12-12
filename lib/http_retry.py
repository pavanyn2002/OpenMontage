"""Bounded retry with backoff for idempotent HTTP reads.

Scope: stock-footage search GETs and file downloads. These are safe to
repeat. Do NOT use this for paid generation calls: a retried POST that
the provider already accepted can bill twice.

Policy
------
- Retry on connection errors, timeouts, broken/truncated streams, HTTP 429
  and HTTP 5xx. ``RetryConfig.extra_retry_statuses`` opts a caller into
  more (Openverse's CDNs answer 403 when throttling).
- Never retry other 4xx: a bad key or a bad request will not get better.
- Exponential backoff ``base_delay * 2**n`` capped at ``max_delay``, plus up
  to ``jitter`` x that delay of random jitter. A ``Retry-After`` header (seconds
  or HTTP-date) replaces the computed delay, capped at ``max_retry_after``.
- At most ``max_attempts`` calls. When retries run out on a status code the
  last response is returned so the caller's ``raise_for_status()`` reports
  it; when they run out on an exception the last exception is re-raised.
- ``deadline_scope(deadline)`` lets a caller with a wall-clock budget (see
  ``direct_clip_search``) stop retrying when the next wait would overrun it.

``requests`` is imported at call time, and ``requests.get`` looked up at call
time, so callers that wrap ``requests.get`` (deadline clamps, test fakes)
keep working.
"""
from __future__ import annotations

import os
import random
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

_DEADLINE: ContextVar[Optional[float]] = ContextVar("http_retry_deadline", default=None)

DEFAULT_CHUNK_SIZE = 1 << 16


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    max_retry_after: float = 30.0
    jitter: float = 0.5
    extra_retry_statuses: frozenset[int] = frozenset()


DEFAULT_RETRY = RetryConfig()


class EmptyDownloadError(OSError):
    """The server answered 2xx but sent no bytes."""


class IncompleteDownloadError(OSError):
    """Fewer bytes arrived than the response's Content-Length promised."""


class _RetryableStatus(Exception):
    def __init__(self, response: Any) -> None:
        super().__init__(f"HTTP {getattr(response, 'status_code', '?')}")
        self.response = response


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


@contextmanager
def deadline_scope(deadline: Optional[float]) -> Iterator[None]:
    """Within this block, never sleep past ``deadline`` (a ``time.time()``)."""
    token = _DEADLINE.set(deadline)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


# ----------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------


def _requests_module() -> Any:
    import requests  # lazy: tests and callers may swap the module

    return requests


def _transport_error_types() -> tuple[type, ...]:
    requests = _requests_module()
    exceptions = getattr(requests, "exceptions", None)
    candidates = (
        getattr(requests, "ConnectionError", None),
        getattr(requests, "Timeout", None),
        getattr(exceptions, "ChunkedEncodingError", None),
        getattr(exceptions, "ContentDecodingError", None),
    )
    return tuple(c for c in candidates if isinstance(c, type))


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(exc, IncompleteDownloadError):
        return True
    types = _transport_error_types()
    return bool(types) and isinstance(exc, types)


def is_retryable_status(status: Any, config: RetryConfig = DEFAULT_RETRY) -> bool:
    if not isinstance(status, int):
        return False
    return status == 429 or 500 <= status <= 599 or status in config.extra_retry_statuses


def _status_of(exc: BaseException) -> Optional[int]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def classify_failure(exc: BaseException) -> str:
    """Bucket a failure: transport, auth, rate_limit, server, client or error."""
    if _is_retryable_exception(exc) and _status_of(exc) is None:
        return "transport"
    status = _status_of(exc)
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status is not None and 500 <= status <= 599:
        return "server"
    if status is not None and 400 <= status <= 499:
        return "client"
    return "error"


def describe_failure(exc: BaseException) -> str:
    """One-line, agent-readable description such as ``rate_limit: HTTPError: 429``."""
    return f"{classify_failure(exc)}: {type(exc).__name__}: {exc}"[:300]


# ----------------------------------------------------------------------
# Backoff
# ----------------------------------------------------------------------


def _retry_after_seconds(response: Any) -> Optional[float]:
    headers = getattr(response, "headers", None) or {}
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except AttributeError:
        return None
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


def _backoff_delay(attempt: int, config: RetryConfig, response: Any = None) -> float:
    retry_after = _retry_after_seconds(response) if response is not None else None
    if retry_after is not None:
        return min(retry_after, config.max_retry_after)
    delay = min(config.max_delay, config.base_delay * (2 ** (attempt - 1)))
    return delay + random.uniform(0.0, delay * config.jitter)


def _wait_allowed(delay: float) -> bool:
    deadline = _DEADLINE.get()
    return deadline is None or time.time() + delay < deadline


def _close(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _run(attempt_fn: Callable[[], Any], config: RetryConfig) -> Any:
    """Call ``attempt_fn`` until it succeeds or the policy says stop."""
    attempts = max(1, config.max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return attempt_fn()
        except _RetryableStatus as signal:
            response = signal.response
            delay = _backoff_delay(attempt, config, response)
            if attempt == attempts or not _wait_allowed(delay):
                return response
            _close(response)
        except Exception as exc:
            if not _is_retryable_exception(exc):
                raise
            delay = _backoff_delay(attempt, config)
            if attempt == attempts or not _wait_allowed(delay):
                raise
        _sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def get_with_retry(url: str, *, config: RetryConfig = DEFAULT_RETRY, **kwargs: Any) -> Any:
    """``requests.get(url, **kwargs)`` with the retry policy above.

    Returns the response; the caller still calls ``raise_for_status()``.
    """

    def attempt() -> Any:
        response = _requests_module().get(url, **kwargs)
        if is_retryable_status(getattr(response, "status_code", None), config):
            raise _RetryableStatus(response)
        return response

    return _run(attempt, config)


def download_to_path(
    url: str,
    out_path: Path,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: Any = 120,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    config: RetryConfig = DEFAULT_RETRY,
) -> Path:
    """Stream ``url`` to ``out_path`` atomically, retrying transient failures.

    Bytes go to a temp file beside ``out_path`` that is renamed into place
    only after the body is complete and non-empty, so an interrupted or
    failed download never leaves a partial file at ``out_path``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"stream": True, "timeout": timeout}
    if headers is not None:
        kwargs["headers"] = headers

    def attempt() -> Path:
        response = _requests_module().get(url, **kwargs)
        if is_retryable_status(getattr(response, "status_code", None), config):
            raise _RetryableStatus(response)
        try:
            response.raise_for_status()
            _stream_atomically(response, out_path, chunk_size, url)
        finally:
            _close(response)
        return out_path

    result = _run(attempt, config)
    if result is not out_path:
        # Retries ran out on a retryable status: report it.
        try:
            result.raise_for_status()
        finally:
            _close(result)
        raise OSError(f"Download failed for {url}: HTTP {getattr(result, 'status_code', '?')}")
    return out_path


def _expected_length(response: Any) -> Optional[int]:
    headers = getattr(response, "headers", None) or {}
    try:
        if headers.get("Content-Encoding") or headers.get("content-encoding"):
            return None  # iter_content decodes; sizes will not match
        raw = headers.get("Content-Length") or headers.get("content-length")
    except AttributeError:
        return None
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _stream_atomically(response: Any, out_path: Path, chunk_size: int, url: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".part", dir=str(out_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
        size = tmp_path.stat().st_size
        if size == 0:
            raise EmptyDownloadError(f"Download from {url} returned an empty body")
        expected = _expected_length(response)
        if expected is not None and size < expected:
            raise IncompleteDownloadError(
                f"Download from {url} truncated: {size} of {expected} bytes"
            )
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
