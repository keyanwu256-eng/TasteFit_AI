"""Standalone H100/A100-80GB LoRA SFT trainer for lor/01_clean_15k_lfm3_vs_qwen4b.

Supports both:
  --model lfm3   -> LiquidAI/LFM3-1.7B
  --model qwen4b -> Qwen/Qwen3.5-4B

Features:
  - Verifies manifest.json SHA-256 of all data/ & protocol/ files before training
  - Logs installed fastpath kernels (fla, causal_conv1d) + runs 10s auto-benchmark
    to pick the fastest OOM-free (gradient_checkpointing, micro_batch, token_budget) on 80GB
  - 2 epochs on data/train_short_json.jsonl (15,150 rows, effective batch 32, cosine LR 2e-4)
  - Clean OOM retry (zero_grad + half micro-batch full chunk replay, zero gradient double-add)
  - Periodic 100-step checkpoints under outputs/checkpoints/<tag>/
  - Validation after every epoch on val_mfds (166) + val_r10k (240) = 406 cases (r0, r0+r1, val_loss)
  - Saves winning PEFT adapter to outputs/adapters/<tag>/ AND merged BF16 weights to outputs/merged_<tag>
    for fast vLLM evaluation (test splits are NEVER read by this script!).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

MODEL_SPECS = {
    "lfm3": {
        "model_id": "LiquidAI/LFM3-1.7B",
        "trust_remote_code": True,
        "lora_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"],
        "expect_prefix_end": "<think></think>",
    },
    "qwen4b": {
        "model_id": "Qwen/Qwen3.5-4B",
        "trust_remote_code": True,
        "lora_modules": None,  # auto-discover all linear projection layers excluding lm_head/embed
        "expect_prefix_end": None,
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def verify_manifest(exp_dir: Path) -> None:
    m = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    for sec in ("data", "protocol"):
        for fn, info in m[sec].items():
            p = exp_dir / sec / fn
            h = hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            if h != info["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {sec}/{fn}")
    log(f"Manifest verified: {sum(len(m[s]) for s in ('data', 'protocol'))} files intact")


def discover_qwen_lora_targets(model) -> list[str]:
    """Match ToolFT v2 exactly: all text Linear modules, excluding visual/vision/lm_head/mtp/merger/audio."""
    skip = ("visual", "vision", "lm_head", "mtp", "merger", "audio")
    return [
        full_name
        for full_name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and not any(s in full_name for s in skip)
    ]


def get_eos_str(tok) -> str:
    return "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else (tok.eos_token or "")


def encode_supervised_batch(tok, rows_msgs: list[list[dict]], expect_end: str | None, eos_str: str) -> list[tuple[list[int], list[int]]]:
    prefixes = []
    targets = []
    for messages in rows_msgs:
        prefix_str = tok.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if expect_end is not None:
            assert prefix_str.endswith(expect_end), f"Prefix ending mismatch: {prefix_str[-50:]!r}"
        prefixes.append(prefix_str)
        targets.append(messages[-1]["content"] + eos_str)
    p_all = tok(prefixes, add_special_tokens=False)["input_ids"]
    t_all = tok(targets, add_special_tokens=False)["input_ids"]
    return [(p + t, [-100] * len(p) + t) for p, t in zip(p_all, t_all)]


def micro_batches(pairs: list[tuple[list[int], list[int]]], max_bs: int, token_budget: int):
    batch: list[tuple[list[int], list[int]]] = []
    max_len = 0
    for item in pairs:
        n = len(item[0])
        nxt = max(max_len, n)
        if batch and (len(batch) >= max_bs or nxt * (len(batch) + 1) > token_budget):
            yield batch
            batch, max_len = [item], n
        else:
            batch.append(item)
            max_len = nxt
    if batch:
        yield batch


def pad_batch(tok, batch: list[tuple[list[int], list[int]]]):
    width = max(len(ids) for ids, _ in batch)
    pad_id = tok.pad_token_id
    ids = torch.tensor([x + [pad_id] * (width - len(x)) for x, _ in batch], device="cuda", dtype=torch.long)
    labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch], device="cuda", dtype=torch.long)
    attn = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch], device="cuda", dtype=torch.long)
    return ids, labels, attn


def ce_loss(pm, ids, attn, labels, dtype):
    with torch.autocast("cuda", dtype=dtype):
        base = pm.get_base_model()
        hidden = base.model(input_ids=ids, attention_mask=attn).last_hidden_state
        target = labels[:, 1:]
        keep = target != -100
        logits = base.lm_head(hidden[:, :-1][keep]).float()
        logp = torch.log_softmax(logits, dim=-1)
        token_nll = -logp.gather(-1, target[keep].unsqueeze(-1)).squeeze(-1)
    return token_nll.mean(), int(keep.sum().item())


def auto_pick_speed_config(tok, base, pm, sample_encoded: list, dtype, tag: str) -> tuple[bool, int, int]:
    """Benchmark ckpt=False vs ckpt=True on worst-case long sequences to pick fastest OOM-free 80GB config."""
    longest = sorted(sample_encoded, key=lambda x: -len(x[0]))[:32]
    candidates = [
        (False, 32, 49152),
        (False, 16, 24576),
        (False, 8, 12288),
        (True, 32, 49152),
        (True, 16, 24576),
        (True, 8, 12288),
    ]
    best = None
    pm.train()
    for ckpt, mbs, tbud in candidates:
        if ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        else:
            base.gradient_checkpointing_disable()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # 1 warmup + 1 timed step over 32 longest examples
            times = []
            for rep in range(2):
                pm.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.monotonic()
                tot_sup = sum(sum(t != -100 for t in lbl) for _, lbl in longest)
                for mb in micro_batches(longest, mbs, tbud):
                    ids, labels, attn = pad_batch(tok, mb)
                    loss, ntok = ce_loss(pm, ids, attn, labels, dtype)
                    (loss * (ntok / max(tot_sup, 1))).backward()
                torch.cuda.synchronize()
                times.append(time.monotonic() - t0)
            pm.zero_grad(set_to_none=True)
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            step_s = times[-1]
            log(f"[{tag} bench] ckpt={ckpt} mbs={mbs} tbud={tbud}: {step_s:.2f}s/step (worst-case 32 long), peak={peak_gb:.1f}/{vram_gb:.1f} GB")
            # Require >= 10% headroom on worst-case long sequences
            if peak_gb < 0.88 * vram_gb:
                if best is None or step_s < best[0]:
                    best = (step_s, ckpt, mbs, tbud)
        except torch.OutOfMemoryError:
            pm.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log(f"[{tag} bench] ckpt={ckpt} mbs={mbs} tbud={tbud}: OOM")
    if best is None:
        log(f"[{tag} bench] Falling back to safe ckpt=True mbs=8 tbud=12288")
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        return True, 8, 12288
    _, ckpt, mbs, tbud = best
    if ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    else:
        base.gradient_checkpointing_disable()
    log(f"[{tag} bench] SELECTED fastest safe config: ckpt={ckpt}, micro_max={mbs}, token_budget={tbud} ({best[0]:.2f}s worst-case step)")
    return ckpt, mbs, tbud


def eval_val_split(tok, pm, val_rows: list[dict], expect_end: str | None, dtype, gen_bs: int = 64) -> dict:
    import toolft_v2_protocol as P

    merged = {}
    for c in val_rows:
        merged.update(c["components"])
    P.install_components(merged)

    pm.eval()
    t0 = time.monotonic()

    # 1. val_loss on gold calls
    eos_str = get_eos_str(tok)
    val_msgs = [
        [*c["messages"], {"role": "assistant", "content": P.call_text(c["gold_call"])}]
        for c in val_rows if c.get("gold_call") is not None
    ]
    enc_val = encode_supervised_batch(tok, val_msgs, expect_end, eos_str)
    tot_loss, tot_tok = 0.0, 0
    with torch.inference_mode():
        for mb in micro_batches(sorted(enc_val, key=lambda x: len(x[0])), 8, 12288):
            ids, labels, attn = pad_batch(tok, mb)
            loss, ntok = ce_loss(pm, ids, attn, labels, dtype)
            tot_loss += float(loss.item()) * ntok
            tot_tok += ntok
    val_loss = round(tot_loss / max(tot_tok, 1), 5)

    def gen_batch(msgs_list: list[list[dict]]) -> list[str]:
        prompts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for m in msgs_list
        ]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out_texts = [""] * len(prompts)
        orig_side = tok.padding_side
        tok.padding_side = "left"
        pad_id = tok.pad_token_id
        with torch.inference_mode():
            for s in range(0, len(order), gen_bs):
                idxs = order[s:s + gen_bs]
                enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                n_in = enc["input_ids"].shape[1]
                out = pm.generate(
                    **enc,
                    max_new_tokens=96,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                decoded = tok.batch_decode(out[:, n_in:], skip_special_tokens=True)
                for i, raw in zip(idxs, decoded):
                    txt = raw.strip()
                    if "</think>" in txt:
                        txt = txt.rsplit("</think>", 1)[-1].strip()
                    out_texts[i] = txt
        tok.padding_side = orig_side
        return out_texts

    # 2. r0 + r1 on val
    t_r0 = gen_batch([c["messages"] for c in val_rows])
    g0 = [P.apply_call(c, txt) for c, txt in zip(val_rows, t_r0)]
    fails = [i for i, g in enumerate(g0) if not g.passed]
    r0_pass = len(val_rows) - len(fails)

    r1_extra = 0
    if fails:
        h1 = [
            [*val_rows[i]["messages"], {"role": "assistant", "content": t_r0[i] or "{}"}, {"role": "user", "content": g0[i].feedback}]
            for i in fails
        ]
        t_r1 = gen_batch(h1)
        g1 = [P.apply_call(val_rows[i], txt) for i, txt in zip(fails, t_r1)]
        r1_extra = sum(g.passed for g in g1)
    r01_pass = r0_pass + r1_extra

    return {
        "n": len(val_rows),
        "val_loss": val_loss,
        "r0_pass": r0_pass,
        "r0_rate": round(r0_pass / len(val_rows), 4),
        "r01_pass": r01_pass,
        "r01_rate": round(r01_pass / len(val_rows), 4),
        "r0_errors": dict(Counter(g.error for g in g0 if g.error)),
        "seconds": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lfm3", "qwen4b"], required=True)
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    exp_dir = args.exp_dir.resolve()
    sys.path.insert(0, str(exp_dir / "protocol"))
    verify_manifest(exp_dir)

    spec = MODEL_SPECS[args.model]
    tag = "lfm3_1_7b" if args.model == "lfm3" else "qwen3_5_4b"
    t_all = time.monotonic()

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    log(f"[{tag}] GPU: {gpu} | torch={torch.__version__} | fla={importlib.util.find_spec('fla') is not None} | causal_conv1d={importlib.util.find_spec('causal_conv1d') is not None}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(spec["model_id"], trust_remote_code=spec["trust_remote_code"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(
            spec["model_id"],
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=spec["trust_remote_code"],
        )
    except Exception as e:
        log(f"[{tag}] AutoModelForCausalLM fallback -> AutoModelForImageTextToText ({repr(e)[:160]})")
        base = AutoModelForImageTextToText.from_pretrained(
            spec["model_id"],
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=spec["trust_remote_code"],
        )
    log(f"[{tag}] Loaded {type(base).__name__} ({torch.cuda.memory_allocated()/1e9:.2f} GB)")
    base.config.use_cache = False

    if args.model == "qwen4b":
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as qm
            for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):
                f = getattr(qm, fn, None)
                if f is not None:
                    cells = dict(zip(f.__code__.co_freevars, [c.cell_contents for c in (f.__closure__ or [])]))
                    impl = cells.get("implementation")
                    log(f"[qwen4b fastpath] {fn} -> {getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}")
        except Exception as e:
            log(f"[qwen4b fastpath check note] {e}")

    lora_targets = spec["lora_modules"] or discover_qwen_lora_targets(base)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=lora_targets, task_type="CAUSAL_LM",
    )
    pm = get_peft_model(base, lora_cfg)
    trainable = [p for _, p in pm.named_parameters() if p.requires_grad]
    log(f"[{tag}] LoRA params={sum(p.numel() for p in trainable):,} | n_target_entries={len(lora_targets)}")

    train_rows = read_jsonl(exp_dir / "data/train_short_json.jsonl")
    val_mfds = read_jsonl(exp_dir / "data/val_mfds.jsonl")
    val_r10k = read_jsonl(exp_dir / "data/val_r10k.jsonl")
    log(f"[{tag}] Data loaded: train={len(train_rows)}, val_mfds={len(val_mfds)}, val_r10k={len(val_r10k)}")

    t_enc = time.monotonic()
    eos_str = get_eos_str(tok)
    encoded = encode_supervised_batch(tok, [r["messages"] for r in train_rows], spec["expect_prefix_end"], eos_str)
    ex_ids, ex_lbl = encoded[0]
    sup_ids = [t for t, l in zip(ex_ids, ex_lbl) if l != -100]
    pref_ids = [t for t, l in zip(ex_ids, ex_lbl) if l == -100]
    log(f"[{tag}] Encoded {len(encoded)} rows in {time.monotonic()-t_enc:.1f}s | ex0 pref_tail={tok.decode(pref_ids[-10:], skip_special_tokens=False)!r} | sup={tok.decode(sup_ids, skip_special_tokens=False)!r}")

    dtype = torch.bfloat16
    use_ckpt, micro_max, token_budget = auto_pick_speed_config(tok, base, pm, encoded, dtype, tag)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, fused=True)
    steps_per_ep = math.ceil(len(encoded) / args.eff_batch)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)

    ckpt_root = exp_dir / "outputs/checkpoints" / tag
    ckpt_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = exp_dir / "outputs/adapters" / tag
    adapter_dir.mkdir(parents=True, exist_ok=True)

    best_key = None
    best_epoch = None
    best_state = None
    history = []
    global_step = 0

    for ep in range(1, args.epochs + 1):
        pm.train()
        base.config.use_cache = False
        t_ep = time.monotonic()
        idxs = list(range(len(encoded)))
        rng.shuffle(idxs)
        ep_loss_sum, ep_tok_sum, ep_steps = 0.0, 0, 0

        for start in range(0, len(idxs), args.eff_batch):
            chunk = [encoded[i] for i in idxs[start:start + args.eff_batch]]
            chunk.sort(key=lambda pair: len(pair[0]))
            chunk_sup = sum(sum(t != -100 for t in lbl) for _, lbl in chunk)
            m_cap, t_cap = micro_max, token_budget
            while True:
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                try:
                    for mb in micro_batches(chunk, m_cap, t_cap):
                        ids, labels, attn = pad_batch(tok, mb)
                        loss, ntok = ce_loss(pm, ids, attn, labels, dtype)
                        scale = ntok / max(chunk_sup, 1)
                        (loss * scale).backward()
                        step_loss += float(loss.item()) * scale
                    break
                except torch.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if m_cap <= 1:
                        raise
                    m_cap = max(1, m_cap // 2)
                    t_cap = max(2048, t_cap // 2)
                    log(f"[{tag}] OOM -> clean zero_grad retry micro={m_cap}, tbud={t_cap}")
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            ep_steps += 1
            ep_loss_sum += step_loss * chunk_sup
            ep_tok_sum += chunk_sup

            if ep_steps == 20 or ep_steps % 50 == 0 or ep_steps == steps_per_ep:
                dt = time.monotonic() - t_ep
                s_per_step = dt / ep_steps
                eta = s_per_step * (steps_per_ep - ep_steps)
                peak = torch.cuda.max_memory_allocated() / 1e9
                log(
                    f"[{tag}] ep {ep}/{args.epochs} step {ep_steps}/{steps_per_ep} "
                    f"loss={ep_loss_sum/max(ep_tok_sum,1):.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"{s_per_step:.2f}s/step elapsed={dt:.0f}s eta={eta:.0f}s peak={peak:.1f}GB"
                )
            if global_step % 100 == 0:
                cdir = ckpt_root / f"step_{global_step}"
                cdir.mkdir(parents=True, exist_ok=True)
                pm.save_pretrained(str(cdir))
                # Keep only latest 2 step checkpoints
                old = sorted(ckpt_root.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
                for p_old in old[:-2]:
                    shutil.rmtree(p_old, ignore_errors=True)

        train_sec = round(time.monotonic() - t_ep, 1)
        train_loss = round(ep_loss_sum / max(ep_tok_sum, 1), 5)

        base.config.use_cache = True
        v_mfds = eval_val_split(tok, pm, val_mfds, spec["expect_prefix_end"], dtype, gen_bs=64)
        v_r10k = eval_val_split(tok, pm, val_r10k, spec["expect_prefix_end"], dtype, gen_bs=64)
        comb_r0 = v_mfds["r0_pass"] + v_r10k["r0_pass"]
        comb_r01 = v_mfds["r01_pass"] + v_r10k["r01_pass"]
        comb_loss = round((v_mfds["val_loss"] * v_mfds["n"] + v_r10k["val_loss"] * v_r10k["n"]) / (v_mfds["n"] + v_r10k["n"]), 5)
        ep_key = (comb_r01, comb_r0, -comb_loss)
        rec = {
            "epoch": ep,
            "train_loss": train_loss,
            "train_seconds": train_sec,
            "val_mfds": v_mfds,
            "val_r10k": v_r10k,
            "val_combined_r0": comb_r0,
            "val_combined_r01": comb_r01,
            "val_combined_loss": comb_loss,
        }
        history.append(rec)
        log(
            f"[{tag}] === EP {ep} DONE ({train_sec}s) | loss={train_loss} | "
            f"val_mfds r0={v_mfds['r0_pass']}/166 r01={v_mfds['r01_pass']}/166 | "
            f"val_r10k r0={v_r10k['r0_pass']}/240 r01={v_r10k['r01_pass']}/240 | "
            f"comb r01={comb_r01}/406 ({comb_r01/406*100:.1f}%) val_loss={comb_loss} ==="
        )
        if best_key is None or ep_key > best_key:
            best_key = ep_key
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(pm).items()}
            pm.save_pretrained(str(adapter_dir))
            tok.save_pretrained(str(adapter_dir))

    # Restore best epoch, save final PEFT adapter + merged BF16 model for fast vLLM eval
    assert best_state is not None
    set_peft_model_state_dict(pm, best_state)
    pm.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    merged_dir = exp_dir / "outputs" / f"merged_{tag}"
    log(f"[{tag}] Merging best ep{best_epoch} LoRA -> {merged_dir} for vLLM evaluation...")
    merged = pm.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))
    try:
        proc = AutoProcessor.from_pretrained(spec["model_id"], trust_remote_code=spec["trust_remote_code"])
        proc.save_pretrained(str(merged_dir))
    except Exception:
        pass

    total_sec = round(time.monotonic() - t_all, 1)
    meta = {
        "tag": tag,
        "model_id": spec["model_id"],
        "gpu": gpu,
        "speed_config": {"grad_ckpt": use_ckpt, "micro_max": micro_max, "token_budget": token_budget},
        "train_rows": len(train_rows),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_modules": lora_targets,
        "total_train_seconds": total_sec,
        "est_a100_80gb_usd": round(total_sec / 3600.0 * 2.72, 3),
        "history": history,
    }
    (adapter_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"[{tag}] TRAIN COMPLETE in {total_sec}s (~${meta['est_a100_80gb_usd']}) | best ep{best_epoch}")

    del merged, pm, base
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
