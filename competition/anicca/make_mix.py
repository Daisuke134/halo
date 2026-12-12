#!/usr/bin/env python3
"""Derive the v3 mixed-condition training file from the public seed.jsonl.

The v3 run trained on seed-mix.jsonl: seed.jsonl with the system instruction
removed from every even-indexed row (0, 2, 4, ...), leaving 160/320 rows without
the format instruction. This script regenerates that file deterministically so
anyone can confirm the committed seed-mix.jsonl came from the public dataset.

    python3 competition/anicca/make_mix.py \
        competition/anicca/seed.jsonl competition/anicca/seed-mix.jsonl --check

Without --check it writes the file; with --check it only compares and exits 1 on
a mismatch.
"""
from __future__ import annotations

import json
import sys


def build_mix(rows: list[dict]) -> list[dict]:
    out = []
    for i, rec in enumerate(rows):
        messages = [
            m for m in rec["messages"]
            if not (i % 2 == 0 and m.get("role") == "system")
        ]
        out.append({"messages": messages})
    return out


def main(argv: list[str]) -> int:
    src = argv[1] if len(argv) > 1 else "competition/anicca/seed.jsonl"
    dst = argv[2] if len(argv) > 2 else "competition/anicca/seed-mix.jsonl"
    check = "--check" in argv

    with open(src, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    mix = build_mix(rows)

    if check:
        with open(dst, encoding="utf-8") as fh:
            have = [json.loads(line) for line in fh if line.strip()]
        if have != mix:
            print(f"MISMATCH: {dst} is not build_mix({src})")
            return 1
        print(f"ok: {dst} matches build_mix({src}) over {len(mix)} rows")
        return 0

    with open(dst, "w", encoding="utf-8") as fh:
        for rec in mix:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(mix)} rows to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
