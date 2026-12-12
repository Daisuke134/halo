#!/usr/bin/env bash
# Score the discriminating metric (system instruction removed, user turn only) on
# the 80 held-out prompts. One run with the tuned adapter prints base-nosys and
# tuned-nosys side by side, so baseline and value come from one job.
#
#   bash competition/anicca/eval.sh                      # tuned adapter (default)
#   bash competition/anicca/eval.sh <model-or-adapter>   # any public adapter
#   bash competition/anicca/eval.sh Qwen/Qwen3-4B-Instruct-2507   # base only
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

base="Qwen/Qwen3-4B-Instruct-2507"
model="${1:-DAsddss/qwen3-4b-anicca-craving-v3}"
args=(--eval competition/anicca/eval.jsonl --out outputs/eval --base "$base" --only-nosys)
if [ "$model" = "$base" ]; then
  args+=(--no-adapter)
else
  args+=(--adapter "$model")
fi
exec python3 competition/anicca/eval_job.py "${args[@]}"
