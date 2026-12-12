# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a (post-training)
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @Daisuke134
- Branch of the public fork that holds the final code: competition

## What changed and why

We post-trained Qwen/Qwen3-4B-Instruct-2507 with Halo 1.3.1 SFT (LoRA) on a
synthetic craving-interruption dataset. The model answers an urge to consume
(doomscroll, sugar, shopping, alcohol, news) or a clinging pattern (anger,
comparison, rumination, validation, procrastination) with exactly one JSON object
holding four keys: reflect, loop, pause, action. The targets are non-clinical,
claim no awakening, and always offer one small voluntary action. The dataset is
generated deterministically by `build_dataset.py` with no real user data. The v3
config drops the system instruction from half the training rows, so the model
learns the format from the data rather than from a prompt.

## Result

Discriminating metric: R1-R3 rubric pass rate with the system prompt removed
(user turn only) on 80 held-out prompts. It measures whether SFT internalised
the four-key behaviour instead of relying on the instruction. Conditions: base
Qwen3-4B-Instruct-2507, greedy decoding (`do_sample=false`), one run each.

- Baseline (base model, no system prompt): 0.0 % (0/80), eval job `6b1c120e83f78225c49c7dad`
- Value (v3 adapter, no system prompt): 100.0 % (80/80), eval job `6b1c198583f78225c49cadd2`
- Uplift: +100.0 points. The 80/80 completions are real four-key JSON objects, re-scored once more with `eval_json_compliance.py`.

The system-prompted rubric is saturated (base 100 % / tuned 100 %) and is context
only. v1 (9 steps) and v2 (120 steps) stayed at 0 % on the discriminating metric;
v3 trains on 160/320 rows with no system message and internalises the format.
Full job table: `team/halo/PROOF.md` section 8.

## How to reproduce

```bash
bash competition/anicca/run.sh
```

This checks that `seed-mix.jsonl` is `seed.jsonl` minus the system message on
every even row, then launches the SFT config in the H200 image. Score it with
`bash competition/anicca/eval.sh`, which prints base-nosys and tuned-nosys in one
job. GPUs: 1x H200. Measured training: 120 optimization steps, 220.9 s running
(v3 train job `6b1c182383f78225c49ca46c`). Eval job: 359 s.

## What it builds on

Nothing outside Halo itself and the public Qwen3-4B-Instruct-2507 base model.

## Limits

The system-prompted rubric already passes at 100 % for the base model, so it does
not measure an improvement; the reported result is the stricter system-removed
metric. v1 and v2 adapters scored 0 % on that metric because every training row
carried the format instruction; v3 fixes that by dropping the system message from
half the rows. The v3 prompted condition was not re-run in this job. Training is
small (120 steps, 320 synthetic rows), so this is a cheap proof of the pipeline,
not a broad capability claim. The dataset is synthetic and the model is not
clinical advice.

## Acknowledgment

- Rules read and accepted by: @Daisuke134, 2026-12-11
