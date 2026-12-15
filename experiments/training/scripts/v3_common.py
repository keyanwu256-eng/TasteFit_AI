"""Shared data, model and validation code for the three ToolFT v3 entry points."""

import importlib
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3.5-4B"
VAL_SIZE = 406
TEST_SIZE = 999
VAL_FILES = (TARGET / "data/val_v3_mfds.jsonl", TARGET / "data/val_v3_r10k.jsonl")
TEST_FILES = (TARGET / "data/test_v3_mfds.jsonl", TARGET / "data/test_v3_r10k.jsonl")
MAX_NEW_TOKENS = 72
RANK = 16
ALPHA = 32
UNNECESSARY_REPLACE = 0.25
STAGE1_MERGED = TARGET / "outputs/merged_v3_1_sft"
STAGE2_MERGED = TARGET / "outputs/merged_v3_1_grpo"
PRIOR_ADAPTER = TARGET / "initial/outputs/adapters/qwen3_5_4b"
LOCAL_PRIOR = TARGET / "data/exp01_15k"


@lru_cache(maxsize=1)
def protocol_module():
    sys.path.insert(0, str(TARGET.parents[1] / "toolft" / "protocol"))
    return importlib.import_module("toolft_v3_protocol")


def read_rows(path, *, require_d2=False):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError(f"{path}: expected a nonempty JSONL file")
    if require_d2 and any(type(row.get("is_d2_solvable")) is not bool for row in rows):
        raise ValueError(f"{path}: every row needs a boolean is_d2_solvable")
    return rows


def read_split(paths, count, *, require_d2=False):
    rows = [row for path in paths for row in read_rows(path, require_d2=require_d2)]
    if len(rows) != count:
        raise ValueError(f"Expected {count} total rows from {paths}, got {len(rows)}")
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".partial")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".partial")
    with staging.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    staging.replace(path)


def render(tokenizer, messages):
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Generation requires a conversation ending in a user message")
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def prompt_messages(case):
    # Validation/test normally end in a user turn. Stop before any stored labels.
    messages = case["messages"]
    if len(messages) < 2 or [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError("Expected an initial system/user pair")
    return messages[:2]


def retry_messages(messages, text, result, protocol):
    feedback = result.feedback
    if not feedback and numeric_pass(result):
        # The protocol's numeric-pass path currently leaves feedback empty.
        warnings = []
        if result.dilution:
            warnings.append("재료를 희석해서 요청한 맛을 바꾸는 방식은 사용할 수 없습니다.")
        if result.concentration:
            warnings.append("다른 재료의 양을 줄여 요청한 맛을 농축하는 방식은 사용할 수 없습니다.")
        if not result.culinary_ok:
            warnings.append("이 요리에 맞는 재료 조합을 사용하세요.")
        if warnings:
            # v3.1: restate the swap candidates shown in this conversation's first user message.
            # A v2-format prompt has no candidate line; it keeps the generic retry line.
            shown = protocol.candidates_from_messages(messages, default=None)
            line = protocol.NEXT_CALL if shown is None else protocol.next_call_line(shown)
            feedback = "[계산기 결과] " + " ".join(warnings) + "\n" + line
    if not feedback:
        raise ValueError("ToolFT protocol returned an empty failure feedback message")
    return [*messages, {"role": "assistant", "content": text},
            {"role": "user", "content": feedback}]


GRADE_FAILURES = []


def grade_call(protocol, case, text):
    try:
        return protocol.apply_call(case, text, precision="v3", enforce_context=True)
    except (ValueError, ArithmeticError, RuntimeError, KeyError, TypeError) as error:
        # A numerical failure on one generated call must not stop a paid GPU run.
        # Grade it as an unsolvable call (no reward, counts as a failure) and keep a record.
        GRADE_FAILURES.append({"recipe_id": str(case.get("recipe_id")), "text": str(text)[:200],
                               "error": f"{type(error).__name__}: {error}"[:300]})
        if len(GRADE_FAILURES) <= 5:
            print(f"grade_call failure #{len(GRADE_FAILURES)}: {GRADE_FAILURES[-1]}", flush=True)
        return protocol._error(case, None, "no_solution", [])


def _grade_job(case_and_text):
    case, text = case_and_text
    result = grade_call(protocol_module(), case, text)
    return result, GRADE_FAILURES[-1] if GRADE_FAILURES and result.error == "no_solution" and result.call is None else None


def default_workers():
    return max(1, min(16, (os.cpu_count() or 2) - 2))


class Grader:
    """Grade (case, text) pairs, in a spawn process pool when workers > 1 (order preserved)."""

    def __init__(self, protocol, workers=None):
        self.protocol = protocol
        self.workers = default_workers() if workers is None else workers
        self.pool = (ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"))
                     if self.workers > 1 else None)

    def __call__(self, pairs):
        pairs = list(pairs)
        if self.pool is None or len(pairs) < 8:
            return [grade_call(self.protocol, case, text) for case, text in pairs]
        results = []
        for result, failure in self.pool.map(_grade_job, pairs, chunksize=max(1, len(pairs) // (4 * self.workers))):
            if failure is not None:
                GRADE_FAILURES.append(failure)
            results.append(result)
        return results

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def numeric_pass(result):
    return bool(result.error is None and result.passed)


def passed(result):
    return bool(numeric_pass(result) and result.culinary_ok
                and not result.dilution and not result.concentration)


def unnecessary(case, result):
    """A swap is unnecessary when D2 already solves the request or the same call passes without it."""
    if not result.used_replace:
        return False
    return bool(case.get("is_d2_solvable", False) or not getattr(result, "replace_needed", True))


def selection_key(metrics):
    return (metrics["selection_score"], metrics["r01_pass"], metrics["r0_pass"])


def greedy_retries(cases, generate, protocol, retries, grader=None):
    """Run one batch per round, advancing only failed cases."""
    if grader is None:
        def grader(pairs):
            return [grade_call(protocol, case, text) for case, text in pairs]
    conversations = [prompt_messages(case) for case in cases]
    attempts = [[] for _ in cases]
    active = list(range(len(cases)))
    for round_index in range(retries + 1):
        if not active:
            break
        outputs = generate([conversations[i] for i in active])
        if len(outputs) != len(active):
            raise RuntimeError("Generation returned a different number of completions")
        remaining = []
        results = grader([(cases[i], text) for i, text in zip(active, outputs)])
        for i, text, result in zip(active, outputs, results):
            attempts[i].append((text, result))
            if not passed(result) and round_index < retries:
                conversations[i] = retry_messages(conversations[i], text, result, protocol)
                remaining.append(i)
        active = remaining
    return attempts


def validation_metrics(cases, attempts):
    first_passes = sum(passed(row[0][1]) for row in attempts)
    winners = [(case, result) for case, row in zip(cases, attempts)
               for _, result in row if passed(result)]
    extra_attempts = sum(unnecessary(case, result) for case, row in zip(cases, attempts)
                         for _, result in row)
    return {
        "n": len(cases),
        "r0_pass": first_passes,
        "r01_pass": len(winners),
        "r0_numeric_pass": sum(numeric_pass(row[0][1]) for row in attempts),
        "r01_numeric_pass": sum(any(numeric_pass(result) for _, result in row) for row in attempts),
        "dilution_attempts": sum(result.dilution for row in attempts for _, result in row),
        "concentration_attempts": sum(result.concentration for row in attempts for _, result in row),
        "unnecessary_replace_passes": sum(unnecessary(case, result) for case, result in winners),
        "unnecessary_replace_attempts": extra_attempts,
        # v3.1: reported only (selection_score is unchanged from v3 for comparability).
        "unknown_replace_attempts": sum(result.error == "unknown_replace" for row in attempts for _, result in row),
        "retry_attempts": sum(len(row) - 1 for row in attempts),
        "selection_score": len(winners) - UNNECESSARY_REPLACE * extra_attempts,
    }


def configure_cuda(seed):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training needs a CUDA GPU with BF16 support (target: H100)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)


def load_tokenizer(source):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(source))
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise RuntimeError("Qwen tokenizer must define EOS and padding IDs")
    return tokenizer


def load_qwen(model_id):
    import torch
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": "cuda"}, output_loading_info=True,
    )
    if type(model).__name__ != "Qwen3_5ForCausalLM":
        raise RuntimeError(f"Expected Qwen3_5ForCausalLM, got {type(model).__name__}")
    missing = set(info.get("missing_keys", ()))
    if model.lm_head.weight is model.model.embed_tokens.weight:
        missing.discard("lm_head.weight")
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Incomplete Qwen text checkpoint load: {info}")
    return model


def merge_adapter(base, path):
    from peft import PeftModel

    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"PEFT adapter not found: {path}")
    wrapped = PeftModel.from_pretrained(base, str(path), is_trainable=False)
    return wrapped.merge_and_unload(safe_merge=True)


def new_lora(base):
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import LoraLayer

    mlp = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    attn = {
        "linear_attention": tuple(f"linear_attn.{name}" for name in
                                  ("out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
        "full_attention": tuple(f"self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")),
    }
    expected = {
        f"model.layers.{i}.{name}"
        for i, kind in enumerate(base.config.layer_types)
        for name in (*mlp, *attn[kind])
    }
    actual = {name for name, layer in base.named_modules()
              if name.startswith("model.layers.") and isinstance(layer, torch.nn.Linear)}
    if len(expected) != 248 or actual != expected:
        raise RuntimeError(
            f"Qwen text LoRA target mismatch ({len(actual)}): "
            f"missing={sorted(expected - actual)} unexpected={sorted(actual - expected)}"
        )
    # Zero dropout keeps rollout, snapshot and train log probabilities comparable.
    model = get_peft_model(base, LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none",
        target_modules=sorted(expected), task_type="CAUSAL_LM",
    ))
    injected = {name for name, module in base.named_modules() if isinstance(module, LoraLayer)}
    if injected != expected:
        raise RuntimeError("PEFT injected LoRA into a different module set")
    print(f"LoRA targets={len(injected)} trainable="
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    return model


def prior_path(path):
    return path if path != PRIOR_ADAPTER or path.is_dir() else LOCAL_PRIOR


def set_checkpointing(model, enabled):
    base = model.get_base_model()
    if enabled:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base.gradient_checkpointing_disable()


def selected_logprobs(model, batch, pad_id):
    """Return log p for labeled next tokens, without projecting prompt tokens to vocab."""
    import torch

    base = model.get_base_model()
    device = base.lm_head.weight.device
    width = max(len(ids) for ids, _ in batch)
    ids = torch.tensor([seq + [pad_id] * (width - len(seq)) for seq, _ in batch],
                       device=device, dtype=torch.long)
    labels = torch.tensor([seq + [-100] * (width - len(seq)) for _, seq in batch],
                          device=device, dtype=torch.long)
    attention = torch.tensor([[1] * len(seq) + [0] * (width - len(seq)) for seq, _ in batch],
                             device=device, dtype=torch.long)
    keep = labels[:, 1:] != -100
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = base.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[:, :-1][keep])
        nll = torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][keep], reduction="none")
    return -nll


def hf_generate(model, tokenizer, conversations, *, samples=1, sample=False, return_ids=False):
    import torch
    from transformers import GenerationConfig

    prompts = [render(tokenizer, messages) for messages in conversations]
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True,
                       padding_side="left", return_tensors="pt").to("cuda")
    eos = tokenizer.eos_token_id
    config = GenerationConfig(
        do_sample=sample, num_return_sequences=samples, max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.8 if sample else 1.0, top_p=0.95 if sample else 1.0, top_k=0,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate(**inputs, generation_config=config)
    width = inputs.input_ids.shape[1]
    tails = outputs[:, width:].tolist()
    completions = [tail[:tail.index(eos) + 1] if eos in tail else tail for tail in tails]
    # Strip only the generation terminator. Unexpected role/control tokens must
    # reach the JSON parser so they cannot turn malformed text into a valid call.
    payloads = [tail[:-1] if tail and tail[-1] == eos else tail for tail in completions]
    texts = tokenizer.batch_decode(payloads, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not return_ids:
        return texts
    input_rows = inputs.input_ids.tolist()
    masks = inputs.attention_mask.tolist()
    prefix_ids = [[i for i, use in zip(row, mask) if use] for row, mask in zip(input_rows, masks)]
    return texts, prefix_ids, completions


def validate_model(model, tokenizer, val_rows, protocol, batch_size, grader=None):
    mode = model.training
    model.eval()
    try:
        def generate(conversations):
            return [text for start in range(0, len(conversations), batch_size)
                    for text in hf_generate(model, tokenizer, conversations[start:start + batch_size])]

        attempts = greedy_retries(val_rows, generate, protocol, retries=1, grader=grader)
        return validation_metrics(val_rows, attempts) | {"grade_failures": len(GRADE_FAILURES)}
    finally:
        model.train(mode)


def persist_best(model, tokenizer, adapter_dir, merged_dir, best_state, metadata, reference):
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, best_state)
    model.peft_config["default"].base_model_name_or_path = str(reference)
    model.save_pretrained(adapter_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter_dir)
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    write_json(adapter_dir / "train_meta.json", metadata)
    write_json(merged_dir / "train_meta.json", metadata)


def finite_shape(result):
    value = result.grade.get("shape")
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
        return float(value)
    return math.inf
