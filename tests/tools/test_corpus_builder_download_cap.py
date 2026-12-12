"""corpus_builder must not download without bound when processing fails (#429).

`max_new_clips` counts added rows. When every candidate fails (e.g. CLIP
embedding raising on an incompatible transformers), no row is ever added,
so the run used to download every candidate of every query and source.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

import lib.clip_embedder as clip_embedder
import tools.video.stock_sources as stock_sources
from lib.corpus import Corpus
from tools.video import corpus_builder
from tools.video.corpus_builder import ClipEmbeddingError, CorpusBuilder


@dataclass
class _Candidate:
    clip_id: str


class _Source:
    name = "fake"

    def __init__(self, count: int) -> None:
        self.count = count

    def is_available(self) -> bool:
        return True

    def search(self, query, filters):
        return [_Candidate(f"{query}-clip-{index}") for index in range(self.count)]


@pytest.fixture
def run_builder(monkeypatch, tmp_path):
    def run(processor, *, candidates: int = 50, queries: int = 3, **inputs):
        monkeypatch.setattr(stock_sources, "available_sources", lambda: [_Source(candidates)])
        monkeypatch.setattr(stock_sources, "source_summary", lambda: {})
        monkeypatch.setattr(CorpusBuilder, "_process_candidate", processor)
        monkeypatch.setattr(Corpus, "has", lambda self, clip_id: False)
        return CorpusBuilder().execute({
            "corpus_dir": str(tmp_path / "corpus"),
            "queries": [{"query": f"q{i}"} for i in range(queries)],
            **inputs,
        })

    return run


def test_repeated_failures_stop_at_the_attempt_budget(run_builder) -> None:
    calls: list[str] = []

    def failing(self, cand, **kwargs):
        calls.append(cand.clip_id)
        raise OSError("download failed")

    result = run_builder(failing, max_new_clips=3)

    assert len(calls) == corpus_builder._attempt_budget(3)
    assert len(calls) < 150  # 3 queries x 50 candidates were available
    assert result.success is False
    assert result.data["stopped_reason"].startswith("attempt budget")


def test_attempt_budget_is_overridable(run_builder) -> None:
    calls: list[str] = []

    def failing(self, cand, **kwargs):
        calls.append(cand.clip_id)
        return None

    run_builder(failing, max_new_clips=3, max_attempts=4)

    assert len(calls) == 4


def test_embedding_failure_stops_the_run_after_the_first_candidate(run_builder) -> None:
    calls: list[str] = []

    def embed_broken(self, cand, **kwargs):
        calls.append(cand.clip_id)
        raise ClipEmbeddingError("AttributeError: 'BaseModelOutputWithPooling' object has no attribute 'norm'")

    result = run_builder(embed_broken, max_new_clips=3)

    assert calls == ["q0-clip-0"]
    assert result.success is False
    assert "BaseModelOutputWithPooling" in result.error
    assert result.data["stopped_reason"].startswith("CLIP embedding failed")


def test_successful_runs_are_not_capped_by_the_budget(run_builder) -> None:
    from types import SimpleNamespace

    def ok(self, cand, **kwargs):
        return SimpleNamespace(clip_id=cand.clip_id)

    result = run_builder(ok, max_new_clips=20, candidates=30, queries=1)

    assert result.success is True
    assert result.data["clips_added"] == 20


def test_embed_helper_wraps_embedder_errors(monkeypatch, tmp_path) -> None:
    def broken(*args, **kwargs):
        raise AttributeError("'BaseModelOutputWithPooling' object has no attribute 'norm'")

    monkeypatch.setattr(clip_embedder, "embed_images", broken)

    with pytest.raises(ClipEmbeddingError, match="BaseModelOutputWithPooling"):
        corpus_builder._embed_clip([tmp_path / "frame_00.jpg"], "tags")
