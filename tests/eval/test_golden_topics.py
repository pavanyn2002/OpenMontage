"""Shape check for tests/eval/golden_topics.yaml (data only, never executed)."""

from __future__ import annotations

from pathlib import Path

import yaml

from lib.eval.documentary_scorecard import METRIC_KEYS

GOLDEN = Path(__file__).resolve().parent / "golden_topics.yaml"


def test_golden_topics_are_well_formed() -> None:
    data = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    allowed = set(data["durations_seconds"])
    topics = data["topics"]

    assert len(topics) >= 10
    assert len({t["id"] for t in topics}) == len(topics)
    for topic in topics:
        assert topic["topic"] and topic["hard_because"], topic["id"]
        assert set(topic["durations_seconds"]) <= allowed, topic["id"]
        assert set(topic["watch_metrics"]) <= set(METRIC_KEYS), topic["id"]
