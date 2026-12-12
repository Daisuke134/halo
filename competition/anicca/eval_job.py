#!/usr/bin/env python3
"""Generate and score craving-interruption completions for Halo eval.

Runs inside a Halo job image (transformers + peft present), on the eval prompts
in data/eval.jsonl. For each model spec it generates one assistant reply per
prompt (greedy, fixed seed -> deterministic) and scores it with the same R1-R3
rubric as eval_json_compliance.py, so the base model and the tuned adapter are
measured identically in one job.

Two prompt conditions per model:
  * WITH the system prompt (base / tuned). This is the saturated task metric the
    run recorded in T261211-2120-HALO-LAUNCH: the base Qwen3-4B-Instruct-2507
    already follows the explicit "reply with one JSON object ... four keys"
    system instruction, so base and tuned both score ~100%.
  * WITHOUT the system prompt (base-nosys / tuned-nosys). This is the
    DISCRIMINATING metric. The base model depends on the explicit system
    instruction, so with it removed it answers in prose and fails R1 (not JSON).
    If SFT internalised the behavior, the tuned adapter keeps emitting the
    four-key object even with no system prompt, so the tuned_nosys-minus-base_nosys
    gap measures what the fine-tune actually taught rather than what the system
    prompt already produced.

Usage (inside the job):
  python3 /scripts/eval_job.py --eval /data/eval.jsonl --out /outputs/eval \
     --base Qwen/Qwen3-4B-Instruct-2507 \
     --adapter DAsddss/qwen3-4b-anicca-craving

Writes <name>-completions.jsonl for each condition plus eval-summary.json, and
prints one JSON summary line per model (pass_rate_pct). The summary carries a
`discriminating` block with base-nosys, tuned-nosys and their uplift.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_json_compliance import score_response  # noqa: E402

BANNED_MAX_NEW_TOKENS = 200


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_messages(rec: dict, strip_system: bool = False) -> list[dict]:
    """The prompt messages of an eval record (drop the gold assistant turn).

    With `strip_system` the system instruction is dropped too, leaving only the
    user turn. That is the discriminating condition: the model gets the same
    user message but none of the explicit format instruction.
    """
    keep = ("user",) if strip_system else ("system", "user")
    return [m for m in rec.get("messages", []) if m.get("role") in keep]


def generate_for(model, tokenizer, rows: list[dict], strip_system: bool = False) -> list[str]:
    import torch

    outs: list[str] = []
    for rec in rows:
        messages = build_messages(rec, strip_system=strip_system)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=BANNED_MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = gen[0][enc["input_ids"].shape[1]:]
        outs.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return outs


def score_and_write(name: str, outs: list[str], out_dir: Path) -> dict:
    path = out_dir / f"{name}-completions.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for o in outs:
            fh.write(json.dumps({"output": o}, ensure_ascii=False) + "\n")
    total = passed = 0
    failures = []
    for i, text in enumerate(outs):
        total += 1
        ok, why = score_response(text)
        passed += ok
        if not ok:
            failures.append({"line": i + 1, "reasons": why})
    rate = round(passed / total * 100.0, 2) if total else 0.0
    return {"model": name, "total": total, "passed": passed,
            "pass_rate_pct": rate, "failure_count": len(failures),
            "failures": failures[:10], "completions": str(path)}


def discriminating_block(results: list[dict]) -> dict | None:
    """The system-prompt-removed gap (base-nosys vs tuned-nosys), or None if absent."""
    by = {r["model"]: r for r in results}
    base = by.get("base-nosys")
    tuned = by.get("tuned-nosys")
    if not base or not tuned:
        return None
    b = base["pass_rate_pct"]
    t = tuned["pass_rate_pct"]
    return {
        "metric": "R1-R3 pass rate with the system prompt removed (SFT internalisation)",
        "base_pass_rate_pct": b,
        "tuned_pass_rate_pct": t,
        "uplift_pct_points": round(t - b, 2),
        "tuned_gt_base": t > b,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/data/eval.jsonl")
    ap.add_argument("--out", default="/outputs")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="DAsddss/qwen3-4b-anicca-craving")
    ap.add_argument("--no-base", action="store_true", help="skip the base-model pass")
    ap.add_argument("--no-adapter", action="store_true",
                    help="score only the base model (the baseline run in submission.yaml eval_command)")
    ap.add_argument("--only-nosys", action="store_true",
                    help="run only the system-prompt-removed (discriminating) conditions")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = load_rows(Path(args.eval))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    def load_base():
        tok = AutoTokenizer.from_pretrained(args.base)
        model = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, device_map="auto"
        )
        model.eval()
        return model, tok

    def run_condition(model, tok, prefix: str, strip_system: bool) -> None:
        name = f"{prefix}-nosys" if strip_system else prefix
        outs = generate_for(model, tok, rows, strip_system=strip_system)
        results.append(score_and_write(name, outs, out_dir))

    if not args.no_base:
        model, tok = load_base()
        if not args.only_nosys:
            run_condition(model, tok, "base", strip_system=False)
        run_condition(model, tok, "base", strip_system=True)
        del model
        torch.cuda.empty_cache()

    if not args.no_adapter:
        from peft import PeftModel

        model, tok = load_base()
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        if not args.only_nosys:
            run_condition(model, tok, "tuned", strip_system=False)
        run_condition(model, tok, "tuned", strip_system=True)

    summary = {"eval_rows": len(rows), "base": args.base,
               "adapter": None if args.no_adapter else args.adapter,
               "results": results, "discriminating": discriminating_block(results)}
    print(json.dumps(summary, indent=2))
    (out_dir / "eval-summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                               encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
