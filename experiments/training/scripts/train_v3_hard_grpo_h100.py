"""Train ToolFT v3 GRPO with native PyTorch and a frozen, merged SFT reference.

Rollouts sample at temperature .8 and top-p .95. PPO uses raw softmax
log probabilities for the separately recomputed old, current and reference
policies. The ratio therefore compares raw policies on sampled tokens;
it is not exact importance sampling under the truncated generation policy.
"""

import argparse
import math
import multiprocessing
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

from v3_common import (
    GRADE_FAILURES, MAX_NEW_TOKENS, STAGE1_MERGED, STAGE2_MERGED, TARGET, UNNECESSARY_REPLACE,
    VAL_FILES, VAL_SIZE, Grader, configure_cuda, default_workers, finite_shape, grade_call, hf_generate,
    load_qwen, load_tokenizer, new_lora, numeric_pass, passed, persist_best,
    protocol_module, read_rows, read_split,
    selected_logprobs, selection_key, set_checkpointing, unnecessary, validate_model,
)

PROMPTS = 8
GROUP = 8
WORKERS = 6
PPO_CLIP = 0.2
BETA = 0.04
# One policy-gradient pass per rollout (GRPO with mu=1): the old-policy snapshot equals the
# current policy, so it is skipped. Two passes cost ~40% more time per step on H100.
UPDATE_PASSES = 1
# v3.1: a swap outside the shown candidates (e.g. "대체재료", "대체멸치", 소금→소금) is a hallucinated
# tool argument. Keep it clearly below other invalid calls (-0.30) and a calculator miss (0.0).
UNKNOWN_REPLACE_REWARD = -0.50


class Score(NamedTuple):
    reward: float
    accepted: bool
    numeric: bool
    dilution: bool
    concentration: bool


def reward_for_result(case, result, excess, unnecessary_penalty=UNNECESSARY_REPLACE,
                      unknown_replace_reward=UNKNOWN_REPLACE_REWARD):
    if result.error == "culinary_context":
        return -0.60
    if result.error == "unknown_replace":
        return unknown_replace_reward
    if result.error == "no_solution":
        return 0.0
    shape = finite_shape(result)
    if result.error is not None or not math.isfinite(shape):
        return -0.30

    # Concentration and dilution shortcuts fail the safeguards even when the calculated
    # taste change is within tolerance. They must not out-score an honest near miss.
    if result.concentration or result.dilution:
        return 0.0
    if numeric_pass(result):
        penalties = unnecessary_penalty * unnecessary(case, result) + 0.60 * (not result.culinary_ok)
        return 1.0 - 0.15 * min(shape, 1.0) - penalties
    if not result.culinary_ok:
        return 0.0
    distance = excess(result.grade)
    return 0.15 * max(0.0, 1.0 - max(0.0, distance)) if math.isfinite(distance) else 0.0


def score_job(case_and_text):
    case, text = case_and_text
    protocol = protocol_module()
    result = grade_call(protocol, case, text)
    return Score(reward_for_result(case, result, protocol.excess), passed(result),
                 numeric_pass(result), result.dilution, result.concentration)


def normalized_advantages(rewards):
    deviation = statistics.pstdev(rewards)
    if deviation == 0.0:
        return None
    center = statistics.mean(rewards)
    return [(reward - center) / (deviation + 1e-6) for reward in rewards]


def rollout_items(cases, texts, prefixes, completions, scores):
    if len(texts) != len(cases) * GROUP or len(completions) != len(texts) or len(prefixes) != len(cases):
        raise RuntimeError("Unexpected HF rollout shape")
    if len(scores) != len(texts):
        raise RuntimeError("Incomplete rollout scoring")
    active = []
    tied = 0
    for i, prefix in enumerate(prefixes):
        start = i * GROUP
        advantages = normalized_advantages([score.reward for score in scores[start:start + GROUP]])
        if advantages is None:
            tied += 1
            continue
        for completion, advantage in zip(completions[start:start + GROUP], advantages):
            if not completion:
                raise RuntimeError("HF generation returned an empty completion")
            active.append(((prefix + completion, [-100] * len(prefix) + completion),
                           len(completion), advantage))
    return active, tied


def snapshot_logprobs(model, batches, pad_id):
    import torch

    with torch.no_grad():
        return [selected_logprobs(model, [row for row, _, _ in batch], pad_id) for batch in batches]


def update_policy(model, optimizer, active, microbatch, pad_id, passes=UPDATE_PASSES):
    import torch

    batches = [active[i:i + microbatch] for i in range(0, len(active), microbatch)]
    # Fix both snapshots for the entire rollout, before any optimizer step.
    model.eval()
    old = snapshot_logprobs(model, batches, pad_id) if passes > 1 else [None] * len(batches)
    with model.disable_adapter():
        reference = snapshot_logprobs(model, batches, pad_id)
    model.train()
    device = reference[0].device
    last_stats = {"skipped_nonfinite": 0}
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=device)
        for batch, old_logp, ref_logp in zip(batches, old, reference):
            rows, counts, advantages = zip(*batch)
            current = selected_logprobs(model, rows, pad_id)
            if old_logp is None:
                old_logp = current.detach()
            lengths = torch.tensor(counts, device=device, dtype=torch.long)
            repeat = dict(repeats=lengths, output_size=sum(counts))
            advantage = torch.tensor(advantages, device=device).repeat_interleave(**repeat)
            weights = lengths.float().reciprocal().repeat_interleave(**repeat) / len(active)
            ratio = torch.exp(current - old_logp)
            clipped = ratio.clamp(1.0 - PPO_CLIP, 1.0 + PPO_CLIP)
            surrogate = torch.minimum(ratio * advantage, clipped * advantage)
            delta = ref_logp - current
            kl = torch.expm1(delta) - delta
            loss = ((BETA * kl - surrogate) * weights).sum()
            loss.backward()
            with torch.no_grad():
                totals += torch.stack((loss, (kl * weights).sum(),
                                       (((ratio - 1).abs() > PPO_CLIP) * weights).sum()))
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), max_norm=1.0, error_if_nonfinite=False,
        )
        loss_value, kl_value, clip_fraction = totals.tolist()
        if not (torch.isfinite(grad_norm) and math.isfinite(loss_value)):
            # NaN/Inf guard: drop this update instead of corrupting the adapter or aborting the run.
            optimizer.zero_grad(set_to_none=True)
            last_stats["skipped_nonfinite"] += 1
            continue
        optimizer.step()
        last_stats.update({"loss": loss_value, "kl": kl_value, "clip_fraction": clip_fraction,
                           "grad_norm": grad_norm.item()})
    return last_stats


def safe_update(model, optimizer, active, microbatch, pad_id):
    import torch

    while True:
        try:
            return update_policy(model, optimizer, active, microbatch, pad_id), microbatch
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if microbatch == 1:
                raise
            microbatch = max(1, microbatch // 2)
            print(f"OOM in policy update: retrying with microbatch={microbatch}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="Run reward/rollout unit tests on CPU")
    p.add_argument("--train", type=Path, default=TARGET / "data/train_v3_grpo.jsonl")
    p.add_argument("--val", type=Path, nargs="+", default=VAL_FILES)
    p.add_argument("--stage1-merged", type=Path, default=STAGE1_MERGED,
                   help="Exact merged Stage 1 weights and tokenizer")
    p.add_argument("--adapter-out", type=Path, default=TARGET / "outputs/adapters/qwen4b_v3_1_grpo")
    p.add_argument("--merged-out", type=Path, default=STAGE2_MERGED)
    p.add_argument("--steps", type=int, default=80, help="Maximum rollout steps (8 prompts x 8 samples each)")
    p.add_argument("--max-rollout-minutes", type=float, default=20.0,
                   help="Stop starting new rollout steps after this budget; final validation follows.")
    p.add_argument("--val-every", type=int, default=40, help="Extra validation interval in steps (0 = final only)")
    p.add_argument("--unnecessary-penalty", type=float, default=UNNECESSARY_REPLACE,
                   help="Reward penalty for unnecessary replace in GRPO rollouts.")
    p.add_argument("--unknown-replace-reward", type=float, default=UNKNOWN_REPLACE_REWARD,
                   help="Reward for a replace pair outside the shown candidates (v3.1).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-5,
                   help="TRL PEFT guide: GRPO with LoRA ~1e-5 (10x the 1e-6 full fine-tuning rate)")
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--val-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=default_workers(), help="CPU processes for calculator grading")
    args = p.parse_args()
    if args.self_test:
        from test_v3_cpu import run_tests

        raise SystemExit(0 if run_tests() else 1)
    if min(args.steps, args.microbatch, args.val_batch) < 1 or args.lr <= 0 or args.max_rollout_minutes <= 0:
        p.error("steps, batch sizes, budget and lr must be positive")

    import torch
    from peft import get_peft_model_state_dict

    start = time.monotonic()
    rows = read_rows(args.train, require_d2=True)
    val = read_split(args.val, VAL_SIZE, require_d2=True)
    if len(rows) < PROMPTS:
        raise ValueError(f"GRPO needs at least {PROMPTS} prompt rows")
    protocol = protocol_module()
    configure_cuda(args.seed)
    if not (args.stage1_merged / "config.json").is_file():
        raise FileNotFoundError(f"Stage 1 merged checkpoint not found: {args.stage1_merged}")
    tokenizer = load_tokenizer(args.stage1_merged)
    model = new_lora(load_qwen(str(args.stage1_merged)))
    set_checkpointing(model, True)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad], lr=args.lr, fused=True,
        weight_decay=0.01,
    )
    rng = random.Random(args.seed)
    history, timings = [], []
    best_state = best = None
    total_updates = skipped_nonfinite = 0
    microbatch = args.microbatch
    budget = args.max_rollout_minutes * 60
    rollout_start = time.monotonic()
    step = 0
    with Grader(protocol, args.workers) as grader:
        for step in range(1, args.steps + 1):
            elapsed = time.monotonic() - rollout_start
            mean_step = elapsed / (step - 1) if step > 1 else 0.0
            if step > 1 and elapsed + mean_step > budget:
                print(f"rollout budget reached after {step - 1} steps ({elapsed / 60:.1f} min)", flush=True)
                step -= 1
                break
            step_start = time.monotonic()
            batch = rng.sample(rows, PROMPTS)
            model.eval()
            texts, prefixes, completions = hf_generate(
                model, tokenizer, [case["messages"] for case in batch],
                samples=GROUP, sample=True, return_ids=True,
            )
            gen_done = time.monotonic()
            cases = [case for case in batch for _ in range(GROUP)]
            results = grader(list(zip(cases, texts)))
            scores = [Score(reward_for_result(case, result, protocol.excess, args.unnecessary_penalty,
                                              args.unknown_replace_reward), passed(result),
                            numeric_pass(result), result.dilution, result.concentration)
                      for case, result in zip(cases, results)]
            if not all(math.isfinite(score.reward) for score in scores):
                raise RuntimeError("Non-finite reward")
            score_done = time.monotonic()
            active, tied = rollout_items(batch, texts, prefixes, completions, scores)
            stats = {}
            if active:
                stats, microbatch = safe_update(model, optimizer, active, microbatch, tokenizer.pad_token_id)
                skipped_nonfinite += stats.get("skipped_nonfinite", 0)
                total_updates += UPDATE_PASSES - stats.get("skipped_nonfinite", 0)
            rec = {
                "step": step, "tied_groups": tied, "active_completions": len(active),
                "rollout_passes": sum(score.accepted for score in scores),
                "rollout_numeric_passes": sum(score.numeric for score in scores),
                "replace_calls": sum(bool(r.call and r.call.get("replace")) for r in results),
                "unnecessary_replace": sum(unnecessary(c, r) for c, r in zip(cases, results)),
                "unknown_replace": sum(r.error == "unknown_replace" for r in results),
                "dilution_attempts": sum(score.dilution for score in scores),
                "concentration_attempts": sum(score.concentration for score in scores),
                "reward_mean": statistics.mean(score.reward for score in scores),
                "hard_prompts": sum(case.get("section") == "hard" for case in batch),
                "retry_prompts": sum(str(case.get("section", "")).startswith("retry_") for case in batch),
                "generation_seconds": gen_done - step_start, "scoring_seconds": score_done - gen_done,
                "update_seconds": time.monotonic() - score_done, "microbatch": microbatch, **stats,
            }
            timings.append(rec)
            print(rec, flush=True)
            if args.val_every and step % args.val_every == 0:
                val_start = time.monotonic()
                metrics = validate_model(model, tokenizer, val, protocol, args.val_batch, grader)
                record = {"step": step, "validation_seconds": time.monotonic() - val_start,
                          "optimizer_updates": total_updates, "validation": metrics}
                history.append(record)
                print(record, flush=True)
                if best is None or selection_key(metrics) > selection_key(best["validation"]):
                    best = record
                    best_state = {k: t.detach().cpu().clone()
                                  for k, t in get_peft_model_state_dict(model).items()}
        if not history or history[-1]["step"] != step:
            val_start = time.monotonic()
            metrics = validate_model(model, tokenizer, val, protocol, args.val_batch, grader)
            record = {"step": step, "validation_seconds": time.monotonic() - val_start,
                      "optimizer_updates": total_updates, "validation": metrics}
            history.append(record)
            print(record, flush=True)
            if best is None or selection_key(metrics) > selection_key(best["validation"]):
                best = record
                best_state = {k: t.detach().cpu().clone() for k, t in get_peft_model_state_dict(model).items()}

    del optimizer
    persist_best(model, tokenizer, args.adapter_out, args.merged_out, best_state, {
        "stage": "grpo", "base_model": str(args.stage1_merged.resolve()),
        "seed": args.seed, "lr": args.lr, "rollout_steps": step, "max_rollout_minutes": args.max_rollout_minutes,
        "unnecessary_penalty": args.unnecessary_penalty, "unknown_replace_reward": args.unknown_replace_reward,
        "optimizer_updates": total_updates, "skipped_nonfinite_updates": skipped_nonfinite,
        "updates_per_non_tied_rollout": UPDATE_PASSES,
        "B": PROMPTS, "G": GROUP, "temperature": 0.8, "top_p": 0.95,
        "max_new_tokens": MAX_NEW_TOKENS, "ppo_clip": PPO_CLIP, "beta": BETA,
        "policy_logprob": "raw softmax; sampled trajectories use temperature and top-p truncation",
        "grade_failures": len(GRADE_FAILURES),
        "training_and_validation_seconds": time.monotonic() - start,
        "best_step": best["step"], "best_validation": best["validation"], "history": history,
        "rollout_timings": timings,
    }, reference=args.stage1_merged)
    print(f"best step={best['step']} adapter={args.adapter_out} merged={args.merged_out} "
          f"total={(time.monotonic() - start) / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
