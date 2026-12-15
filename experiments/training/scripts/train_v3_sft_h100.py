"""Train ToolFT v3 SFT on Qwen3.5-4B with the 15k adapter merged first."""

import argparse
import math
import random
import time
from pathlib import Path

from v3_common import (
    MODEL_ID, PRIOR_ADAPTER, STAGE1_MERGED, TARGET, VAL_FILES, VAL_SIZE, Grader, configure_cuda,
    default_workers, load_qwen, load_tokenizer, merge_adapter, new_lora, persist_best, prior_path,
    protocol_module, read_rows, read_split, render, selected_logprobs, selection_key,
    set_checkpointing, validate_model,
)


def encode_turns(tokenizer, rows):
    prompts, answers = [], []
    for row in rows:
        messages = row["messages"]
        roles = [m["role"] for m in messages]
        if roles not in (["system", "user", "assistant"],
                         ["system", "user", "assistant", "user", "assistant"]):
            raise ValueError(f"Unexpected SFT roles for {row['recipe_id']}: {roles}")
        # Recovery rows carry a failed r0 and real tool feedback as context.
        prompts.append(render(tokenizer, messages[:-1]))
        answers.append(messages[-1]["content"])
    prefixes = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    completions = tokenizer(answers, add_special_tokens=False)["input_ids"]
    encoded = []
    for prefix, completion in zip(prefixes, completions):
        if not completion:
            raise ValueError("Empty SFT target")
        if completion[-1] != tokenizer.eos_token_id:
            completion = [*completion, tokenizer.eos_token_id]
        encoded.append((prefix + completion, [-100] * len(prefix) + completion))
    return encoded


def train_batch(model, optimizer, rows, microbatch, pad_id):
    optimizer.zero_grad(set_to_none=True)
    # Count labeled tokens on CPU so every token gets the same update weight.
    n_tokens = sum(len(labels) - labels.count(-100) for _, labels in rows)
    losses = []
    for start in range(0, len(rows), microbatch):
        loss = -selected_logprobs(model, rows[start:start + microbatch], pad_id).sum()
        (loss / n_tokens).backward()
        losses.append(loss.detach())
    optimizer.step()
    return sum(losses) / n_tokens


def safe_train_batch(model, optimizer, rows, microbatch, pad_id):
    """On OOM drop every partial gradient, halve the microbatch and redo the whole batch."""
    import torch

    while True:
        try:
            return train_batch(model, optimizer, rows, microbatch, pad_id), microbatch
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if microbatch == 1:
                raise
            microbatch = max(1, microbatch // 2)
            print(f"OOM: retrying the same effective batch with microbatch={microbatch}", flush=True)


def lr_factor(update, total, warmup, floor=0.1):
    """Linear warmup, then cosine decay to floor * lr at the last planned update."""
    if update < warmup:
        return (update + 1) / warmup
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def autotune(model, params, encoded, pad_id, effective_batch, lr):
    import torch

    # Use the longest real rows to size memory, with identical tokens per timed update.
    probe = sorted(encoded, key=lambda row: len(row[0]), reverse=True)[:effective_batch]
    snapshot = [p.detach().cpu().clone() for p in params]
    rng = torch.cuda.get_rng_state()
    best = None
    measurements = []
    candidates = sorted({b for b in (1, 2, 4, 8, 16, 32, effective_batch) if b <= len(probe)},
                        reverse=True)

    def measure(microbatch):
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
        train_batch(model, optimizer, probe, microbatch, pad_id)
        torch.cuda.synchronize()
        start = time.monotonic()
        train_batch(model, optimizer, probe, microbatch, pad_id)
        torch.cuda.synchronize()
        return time.monotonic() - start

    for checkpoint in (False, True):
        set_checkpointing(model, checkpoint)
        for microbatch in candidates:
            record = {"checkpointing": checkpoint, "microbatch": microbatch}
            try:
                elapsed = measure(microbatch)
                record["seconds_per_probe_update"] = elapsed
                if best is None or elapsed < best[0]:
                    best = (elapsed, checkpoint, microbatch)
            except torch.OutOfMemoryError:
                record["oom"] = True
            finally:
                with torch.no_grad():
                    for param, value in zip(params, snapshot):
                        param.grad = None
                        param.copy_(value)
                torch.cuda.set_rng_state(rng)
                torch.cuda.empty_cache()
            measurements.append(record)
            print(f"autotune {record}", flush=True)
    if best is None:
        raise RuntimeError("SFT autotune ran out of memory in every configuration")
    _, checkpoint, microbatch = best
    set_checkpointing(model, checkpoint)
    return checkpoint, microbatch, measurements


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=TARGET / "data/train_v3_sft.jsonl")
    p.add_argument("--val", type=Path, nargs="+", default=VAL_FILES)
    p.add_argument("--base-adapter", type=Path, default=PRIOR_ADAPTER)
    p.add_argument("--adapter-out", type=Path, default=TARGET / "outputs/adapters/qwen4b_v3_1_sft")
    p.add_argument("--merged-out", type=Path, default=STAGE1_MERGED)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=1,
                   help="The 15k adapter is merged first, so one pass over the v3 rows fits the time budget.")
    p.add_argument("--effective-batch", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=16,
                   help="lor/01 Qwen3.5-4B: checkpointing + 16 peaked at 19.5 GB; OOM halves it automatically.")
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--autotune", action="store_true", help="Probe (checkpointing, microbatch); costs ~3 minutes.")
    p.add_argument("--max-train-minutes", type=float, default=22.0,
                   help="Shrink the planned update count (and its cosine schedule) to fit this budget.")
    p.add_argument("--val-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=default_workers(), help="CPU processes for calculator grading")
    args = p.parse_args()
    if min(args.effective_batch, args.val_batch, args.microbatch, args.epochs) < 1 or args.lr <= 0:
        p.error("batch sizes, epochs and lr must be positive")

    import torch
    from peft import get_peft_model_state_dict

    start = time.monotonic()
    train_rows = read_rows(args.train)
    val_rows = read_split(args.val, VAL_SIZE, require_d2=True)
    protocol = protocol_module()
    grader = Grader(protocol, args.workers)
    configure_cuda(args.seed)
    prior = prior_path(args.base_adapter)
    tokenizer = load_tokenizer(MODEL_ID)
    model = new_lora(merge_adapter(load_qwen(MODEL_ID), prior))
    trainable = [param for param in model.parameters() if param.requires_grad]
    encoded = encode_turns(tokenizer, train_rows)
    sample_prefix, sample_target = encoded[0][0], [t for t in encoded[0][1] if t != -100]
    print(f"sample prefix tail={tokenizer.decode(sample_prefix[:len(sample_prefix) - len(sample_target)][-40:])!r} "
          f"target={tokenizer.decode(sample_target)!r}", flush=True)
    model.train()
    probes = []
    if args.autotune:
        checkpoint, microbatch, probes = autotune(
            model, trainable, encoded, tokenizer.pad_token_id, args.effective_batch, args.lr,
        )
    else:
        checkpoint, microbatch = not args.no_checkpointing, min(args.microbatch, args.effective_batch)
        set_checkpointing(model, checkpoint)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, fused=True)
    per_epoch = math.ceil(len(encoded) / args.effective_batch)
    planned = per_epoch * args.epochs
    warmup = max(1, round(0.05 * planned))
    print(f"SFT rows={len(train_rows)} supervised turns={len(encoded)} epochs={args.epochs} updates={planned} "
          f"checkpointing={checkpoint} microbatch={microbatch} grading_workers={grader.workers}", flush=True)
    rng = random.Random(args.seed)
    history = []
    best_state = best = None
    update = 0
    train_start = time.monotonic()
    warm_start = None
    budget = args.max_train_minutes * 60
    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        rng.shuffle(encoded)
        losses = []
        for i in range(0, len(encoded), args.effective_batch):
            if update >= planned:
                stopped_early = True
                break
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_factor(update, planned, warmup)
            rows = sorted(encoded[i:i + args.effective_batch], key=lambda row: len(row[0]))
            loss, microbatch = safe_train_batch(model, optimizer, rows, microbatch, tokenizer.pad_token_id)
            update += 1
            losses.append(float(loss.item()))
            if update == 5:
                warm_start = time.monotonic()
            if update == 15 and warm_start is not None:
                # Fit remaining schedule using warm steady-state step rate (excluding initial Triton JIT).
                per_update = (time.monotonic() - warm_start) / 10.0
                fit = update + int(max(0.0, budget - (time.monotonic() - train_start)) / max(per_update, 0.1))
                if fit < planned:
                    print(f"time budget: warm {per_update:.2f}s/update, shrinking {planned} -> {fit} updates", flush=True)
                    planned = max(fit, warmup + 1)
                else:
                    print(f"time budget ok: warm {per_update:.2f}s/update, keeping full {planned} updates (~{per_update*(planned-update)/60:.1f}min left)", flush=True)
            if update % 25 == 0:
                rate = (time.monotonic() - train_start) / update
                print(f"epoch={epoch} update={update}/{planned} loss={losses[-1]:.4f} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} {rate:.2f}s/update "
                      f"eta={rate * (planned - update) / 60:.1f}min peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB",
                      flush=True)
        train_seconds = time.monotonic() - epoch_start
        val_start = time.monotonic()
        metrics = validate_model(model, tokenizer, val_rows, protocol, args.val_batch, grader)
        record = {
            "epoch": epoch, "updates": update, "train_seconds": train_seconds,
            "mean_update_loss": sum(losses) / max(1, len(losses)),
            "validation_seconds": time.monotonic() - val_start, "validation": metrics,
        }
        history.append(record)
        print(record, flush=True)
        if best is None or selection_key(metrics) > selection_key(best["validation"]):
            best = record
            best_state = {k: t.detach().cpu().clone() for k, t in get_peft_model_state_dict(model).items()}
        if stopped_early or update >= planned:
            break
    grader.close()
    del optimizer
    persist_best(model, tokenizer, args.adapter_out, args.merged_out, best_state, {
        "stage": "sft", "base_model": MODEL_ID, "prerequisite_adapters": [str(prior)],
        "note": "Adapter deltas apply on top of Qwen3.5-4B with the prerequisite 15k adapter merged first; "
                "use the merged directory for inference.",
        "seed": args.seed, "lr": args.lr, "schedule": "5% linear warmup + cosine to 0.1x",
        "effective_batch": args.effective_batch, "epochs": args.epochs, "optimizer_updates": update,
        "train_rows": len(train_rows), "supervised_turns": len(encoded),
        "training_and_validation_seconds": time.monotonic() - start,
        "checkpointing": checkpoint, "microbatch": microbatch, "autotune": probes,
        "best_epoch": best["epoch"], "best_validation": best["validation"], "history": history,
    }, reference=MODEL_ID)
    print(f"best epoch={best['epoch']} adapter={args.adapter_out} merged={args.merged_out} "
          f"total={(time.monotonic() - start) / 60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
