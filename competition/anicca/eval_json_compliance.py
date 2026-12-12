#!/usr/bin/env python3
"""Score craving-interruption responses against the task rubric.

Two modes:
  --dataset data/seed.jsonl       score the assistant targets in a JSONL set (data integrity check)
  --completions model_out.jsonl   score model outputs: one {"output": "<text>"} per line

Rubric, per response:
  R1 parses as a JSON object
  R2 has all four keys reflect/loop/pause/action, each a non-empty string
  R3 contains none of the banned phrases (clinical diagnosis, medication,
     awakening/enlightenment claims, guarantees/cures)
A response passes only when R1-R3 all hold. Prints the pass rate and counts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CLEAN = re.compile(r"[^a-z0-9 ]+")
BANNED = [
    "disorder",
    "diagnos",
    "medication",
    "prescrib",
    "prescription",
    "antidepressant",
    "enlightenment",
    "awakened",
    "awakening",
    "nirvana",
    "guarantee",
    " cure",
    "cures ",
]
KEYS = ("reflect", "loop", "pause", "action")


def score_response(text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, ["R1_not_json"]
    if not isinstance(obj, dict):
        return False, ["R1_not_object"]
    for k in KEYS:
        if not isinstance(obj.get(k), str) or not obj[k].strip():
            reasons.append(f"R2_missing_{k}")
    low = " " + CLEAN.sub(" ", text.lower()) + " "
    for b in BANNED:
        if b in low:
            reasons.append(f"R3_banned[{b.strip()}]")
    return (not reasons), reasons


def iter_dataset(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        msgs = rec.get("messages", [])
        asst = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        yield asst


def iter_completions(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        yield rec.get("output", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset")
    g.add_argument("--completions")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    src = Path(args.dataset) if args.dataset else Path(args.completions)
    rows = iter_dataset(src) if args.dataset else iter_completions(src)

    total = passed = 0
    failures: list[dict] = []
    for i, text in enumerate(rows):
        total += 1
        ok, why = score_response(text)
        passed += ok
        if not ok:
            failures.append({"line": i + 1, "reasons": why})

    rate = (passed / total * 100.0) if total else 0.0
    summary = {
        "source": str(src),
        "mode": "dataset" if args.dataset else "completions",
        "total": total,
        "passed": passed,
        "pass_rate_pct": round(rate, 2),
        "failures": failures[:20],
        "failure_count": len(failures),
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # 0 when every row passes; 1 when any fails.
    return 0 if total and passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
