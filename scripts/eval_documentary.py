"""Print a quality scorecard for a researched-documentary project.

    python scripts/eval_documentary.py projects/<id>
    python scripts/eval_documentary.py projects/<id> --json before.json
    python scripts/eval_documentary.py --compare before.json after.json

The scorecard (lib/eval/documentary_scorecard.py) reads the project's
checkpoints, cost_log.json, and final render. Save one JSON per run with
--json, then --compare two of them to see whether a change helped.
Exit codes: 0 ok, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.eval.documentary_scorecard import compare_scorecards, score_project  # noqa: E402


def _format(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _signed(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:+.2f}"


def _overall_lines(card: dict[str, Any]) -> list[str]:
    """The Overall line, labelled PARTIAL with its coverage when evidence is missing."""
    line = f"Overall: {_format(card.get('overall'))} / 10"
    if not card.get("partial") or card.get("overall") is None:
        return [line]
    coverage = card.get("coverage") or 0.0
    unmeasured = ", ".join(card.get("unmeasured_scored") or []) or "-"
    return [
        f"{line}  PARTIAL: over {coverage:.0%} of weight, not measured: {unmeasured}",
        f"         lower bound {_format(card.get('overall_lower_bound'))} / 10 "
        "if the unmeasured metrics score 0",
    ]


def render_scorecard(card: dict[str, Any]) -> str:
    thresholds = card.get("thresholds", {})
    lines = [
        f"Documentary scorecard: {card.get('project_id')}",
        *_overall_lines(card),
        "",
        f"{'metric':<28}{'value':>12}  {'gate':<12}{'result'}",
    ]
    for name, value in card.get("metrics", {}).items():
        gate = thresholds.get(name)
        gate_text = f"{gate['op']} {_format(gate['limit'])}" if gate else ""
        result = "" if not gate or gate["passed"] is None else ("PASS" if gate["passed"] else "FAIL")
        lines.append(f"{name:<28}{_format(value):>12}  {gate_text:<12}{result}")
    if card.get("missing"):
        lines += ["", "Not measured (artifact or field missing): " + ", ".join(card["missing"])]
    return "\n".join(lines)


def render_comparison(deltas: dict[str, dict[str, Any]], a_name: str, b_name: str) -> str:
    lines = [f"{'metric':<28}{a_name[:12]:>12}{b_name[:12]:>12}{'delta':>10}"]
    for name, row in deltas.items():
        lines.append(
            f"{name:<28}{_format(row['a']):>12}{_format(row['b']):>12}{_signed(row['delta']):>10}"
        )
    return "\n".join(lines)


def _read_scorecard(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", nargs="?", type=Path, help="projects/<id> directory to score")
    parser.add_argument("--json", type=Path, dest="json_out", help="also write the scorecard JSON here")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A_JSON", "B_JSON"),
                        help="compare two saved scorecards (delta = B - A)")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if args.compare:
        a_path, b_path = args.compare
        try:
            deltas = compare_scorecards(_read_scorecard(a_path), _read_scorecard(b_path))
        except (OSError, ValueError) as exc:
            print(f"error: could not read scorecard: {exc}", file=sys.stderr)
            return 2
        print(render_comparison(deltas, a_path.stem, b_path.stem))
        return 0

    if args.project is None:
        parser.error("give a project directory or --compare A_JSON B_JSON")
    if not args.project.is_dir():
        print(f"error: {args.project} is not a directory", file=sys.stderr)
        return 2

    card = score_project(args.project)
    print(render_scorecard(card))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
