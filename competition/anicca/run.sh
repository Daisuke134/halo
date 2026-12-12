#!/usr/bin/env bash
# Reproduce the v3 training run. Must be called from the checkout root, which
# whitehalo mounts at /workspace, so competition/anicca/seed-mix.jsonl resolves.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

python3 competition/anicca/make_mix.py \
  competition/anicca/seed.jsonl competition/anicca/seed-mix.jsonl --check

exec whitehalo launch sft competition/anicca/sft-qwen3-4b-anicca-v3.yaml \
  -n 1 --arch hopper -- --report_to=none
