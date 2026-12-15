"""Evaluate both merged ToolFT v3.1 models on 999 held-out cases with vLLM 0.35.0."""

import argparse
import inspect
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from v3_common import (
    GRADE_FAILURES, MAX_NEW_TOKENS, STAGE1_MERGED, STAGE2_MERGED, TARGET, TEST_FILES, TEST_SIZE, VAL_FILES,
    VAL_SIZE, Grader, default_workers, finite_shape, greedy_retries, load_tokenizer, numeric_pass, passed,
    prompt_messages, protocol_module, read_split, render, retry_messages, selection_key, unnecessary,
    write_json, write_jsonl,
)

VLLM_VERSION = "0.35.0"
FP8_SCHEMES = ("fp8", "fp8_per_tensor")


class VLLMRunner:
    def __init__(self, model_path, args, *, prefix_cache=None, quantization=None):
        """prefix_cache=None keeps vLLM's default (the lor/01 evaluation setting). Qwen3.5 hybrid
        prefix caching runs in vLLM's experimental Mamba "align" mode, so only the speed workers set it."""
        import torch
        import vllm
        from vllm.engine.arg_utils import EngineArgs

        if vllm.__version__ != VLLM_VERSION:
            print(f"WARNING: expected vLLM {VLLM_VERSION}, got {vllm.__version__}", flush=True)
        settings = {
            "language_model_only": True,
            "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
            "seed": args.seed, "generation_config": "vllm", "dtype": "bfloat16",
        }
        if prefix_cache is not None:
            settings["enable_prefix_caching"] = prefix_cache
        if quantization is not None:
            settings["quantization"] = quantization
        parameters = inspect.signature(EngineArgs).parameters
        if "language_model_only" not in parameters:
            settings.pop("language_model_only")
            settings["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        self.seed = args.seed
        self.tokenizer = load_tokenizer(model_path)
        start = time.monotonic()
        self.engine = vllm.LLM(model=str(model_path), **settings)
        self.load_seconds = time.monotonic() - start
        self.gpu = torch.cuda.get_device_name()
        config = getattr(getattr(self.engine.llm_engine, "vllm_config", None), "cache_config", None)
        live_prefix = getattr(config, "enable_prefix_caching", None)
        if prefix_cache is not None and live_prefix is not None and live_prefix != prefix_cache:
            raise RuntimeError("vLLM changed the requested prefix-cache setting")
        self.settings = {
            **settings, "gpu": self.gpu, "vllm_version": vllm.__version__,
            "live_prefix_caching": live_prefix, "mamba_block_size": getattr(config, "mamba_block_size", None),
        }
        self.sampling_params = vllm.SamplingParams
        print(f"Loaded {model_path} in {self.load_seconds:.2f}s {self.settings}", flush=True)

    def render(self, conversations):
        return [render(self.tokenizer, messages) for messages in conversations]

    def run(self, prompts, *, n=1, sample=False, seed_offset=0):
        params = self.sampling_params(
            n=n, max_tokens=MAX_NEW_TOKENS, seed=self.seed + seed_offset,
            temperature=0.8 if sample else 0.0, top_p=0.95 if sample else 1.0,
            skip_special_tokens=False, include_stop_str_in_output=False,
        )
        start = time.monotonic()
        outputs = self.engine.generate(prompts, params, use_tqdm=False)
        seconds = time.monotonic() - start
        if len(outputs) != len(prompts) or any(len(out.outputs) != n for out in outputs):
            raise RuntimeError("Incomplete vLLM batch")
        completions = [completion for req in outputs for completion in req.outputs]
        tokens = sum(len(completion.token_ids) for completion in completions)
        cache_hits = [getattr(req, "num_cached_tokens", None) for req in outputs]
        stats = {
            "seconds": seconds, "requests": len(prompts), "completions": len(completions),
            "requests_per_second": len(prompts) / seconds,
            "completion_tokens": tokens, "completion_tokens_per_second": tokens / seconds,
            "prompt_tokens": sum(len(req.prompt_token_ids or ()) for req in outputs),
            "cached_prompt_tokens": sum(cache_hits) if all(n is not None for n in cache_hits) else None,
        }
        return [[c.text for c in sorted(req.outputs, key=lambda c: c.index)]
                for req in outputs], stats


def finite_or_null(value):
    return value if math.isfinite(value) else None


def add_only_swap(protocol, case, result):
    """v3.1 [ADD_ONLY] audit: a numeric-pass swap that fails kr_modify_v3.reduces_source."""
    if not (numeric_pass(result) and result.used_replace and result.items and result.call
            and result.call.get("replace")):
        return False
    calc = protocol.C
    source = calc.clean(result.call["replace"]["from"])
    before = sum(item["grams"] for item in case["items"] if calc.clean(item["name"]) == source)
    after = sum(item["grams"] for item in result.items if calc.clean(item["name"]) == source)
    return not protocol.M.reduces_source(before, after, result.replaced_grams)


def v3_1_audit(cases, records, bon):
    """Acceptance-gate counters for the v3.1 fixes (NEXT_V3_1_FIXES.md)."""
    def has_replace(attempt):
        return bool(attempt and attempt["call"] and attempt["call"].get("replace"))

    def unknown(attempt):
        return bool(attempt and attempt["error"] == "unknown_replace")

    def greedy_final(row):
        return next((row[r] for r in ("r0", "r1", "r2") if row[r] and row[r]["passed"]), None)

    def bon_final(row):
        chosen = row["candidates"][row["selected_index"]]
        if chosen["passed"]:
            return chosen
        return row["r1"] if row["r1"] and row["r1"]["passed"] else None

    d2 = [case.get("is_d2_solvable") is True for case in cases]
    hard = [case.get("is_d3_solvable") is False for case in cases]
    greedy = list(zip(d2, hard, records))
    return {
        "d2_cases": sum(d2), "hard_cases": sum(hard),
        "unknown_replace": {
            **{turn: sum(unknown(row[turn]) for row in records) for turn in ("r0", "r1", "r2")},
            "bon8_candidates": sum(unknown(c) for row in bon for c in row["candidates"]),
            "bon8_r1": sum(unknown(row["r1"]) for row in bon),
        },
        "add_only_passes": {
            "greedy_attempts": sum(bool(row[t] and row[t]["add_only"]) for row in records for t in ("r0", "r1", "r2")),
            "bon8_candidates": sum(bool(c["add_only"]) for row in bon for c in row["candidates"]),
            "bon8_r1_retry": sum(bool(row["r1"] and row["r1"]["add_only"]) for row in bon),
            "bon8_r1_final": sum(bool((p := bon_final(row)) and p["add_only"]) for row in bon),
        },
        # Invalid swaps carry no parsed call, so they are counted apart from the replace attempts below.
        "d2_invalid_replace_attempts_r0": sum(d and unknown(row["r0"]) for d, _, row in greedy),
        # Exp 02 summed all three into one unnecessary_replace_r0 count (kept below for comparability).
        "d2_unnecessary_replace_attempts_r0": sum(d and has_replace(row["r0"]) for d, _, row in greedy),
        "d2_unnecessary_replace_passes_r0": sum(d and has_replace(row["r0"]) and row["r0"]["passed"]
                                                for d, _, row in greedy),
        "hard_replace_failed_attempts_r0": sum(h and has_replace(row["r0"]) and not row["r0"]["passed"]
                                               for _, h, row in greedy),
        "d2_unnecessary_replace_passes_r2": sum(d and bool((p := greedy_final(row)) and p["used_replace"])
                                                for d, _, row in greedy),
        "d2_unnecessary_replace_passes_bon8_r1": sum(d and bool((p := bon_final(row)) and p["used_replace"])
                                                     for d, row in zip(d2, bon)),
    }


def record_call(protocol, case, text, result):
    # Calculator failure grades may contain infinity; emit strict JSON Lines.
    grade = {key: (finite_or_null(value) if isinstance(value, float) else value)
             for key, value in result.grade.items()}
    return {
        "text": text, "passed": passed(result), "numeric_pass": numeric_pass(result),
        "call": result.call, "error": result.error,
        "feedback": result.feedback, "grade": grade, "items": result.items,
        "used_replace": result.used_replace, "replace_needed": getattr(result, "replace_needed", False),
        "culinary_ok": result.culinary_ok,
        # Official D2/D3 criterion counts each changed name (a swap = 2 changes).
        "official_nchg_pass": passed(result) and (result.grade.get("n_changed") or 0) <= 3,
        "dilution": result.dilution, "concentration": result.concentration,
        "unnecessary_replace": unnecessary(case, result),
        "add_only": add_only_swap(protocol, case, result),
        "excess": finite_or_null(protocol.excess(result.grade)),
    }


def case_record(case):
    return {key: case[key] for key in ("recipe_id", "title", "taste", "goal", "request")} | {
        "is_d2_solvable": case.get("is_d2_solvable"), "is_d3_solvable": case.get("is_d3_solvable"),
    } | {key: case[key] for key in ("case", "dataset") if key in case}


def ids_key(row):
    return str(row["recipe_id"]), row.get("taste"), row.get("goal")


def attach_d2_flags(cases, entries):
    if isinstance(entries, dict):
        entries = [entry for suite in entries.values() for entry in suite]
    flags = {}
    for entry in entries:
        flag = entry.get("is_d2_solvable", entry.get("d2_pass"))
        if type(flag) is bool:
            key = ids_key(entry)
            if key in flags and flag != flags[key]:
                raise ValueError(f"Conflicting oracle D2 flags for {key}")
            flags[key] = flag
    for case in cases:
        if type(case.get("is_d2_solvable")) is not bool and ids_key(case) in flags:
            case["is_d2_solvable"] = flags[ids_key(case)]


def load_test_cases(test_paths, oracle_path):
    cases = read_split(test_paths, TEST_SIZE)
    if oracle_path.is_file():
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        attach_d2_flags(cases, oracle["cases"])
        # Hard = the official D3 calculator fails (132 cases). Used only for post-hoc reporting.
        d3 = {ids_key(entry): entry["d3_pass"] for suite in oracle["cases"].values() for entry in suite}
        for case in cases:
            case["is_d3_solvable"] = d3.get(ids_key(case))
    require_difficulty_flags(cases, oracle_path)
    return cases


def require_difficulty_flags(cases, oracle_path):
    """v3.1: D2/Hard counters in v3_1_audit read 0 when flags are missing, so fail before any GPU work."""
    missing = [ids_key(case) for case in cases
               if type(case.get("is_d2_solvable")) is not bool or type(case.get("is_d3_solvable")) is not bool]
    if missing:
        raise ValueError(f"{len(missing)}/{len(cases)} test cases lack D2/D3 oracle flags "
                         f"(oracle {oracle_path}); first {missing[:3]}")


def best_candidate(case, scored, protocol):
    unique = {}
    for i, (_, result) in enumerate(scored):
        key = protocol.call_key(result.call)
        # Invalid schema may canonicalize like an otherwise valid call.
        if key is None or result.error is not None:
            continue
        unique.setdefault(key, i)
    indices = list(unique.values()) or list(range(len(scored)))

    def rank(i):
        result = scored[i][1]
        if passed(result):
            return (0, unnecessary(case, result), bool(result.dilution), finite_shape(result), i)
        return (1, result.error is not None, not result.culinary_ok, result.dilution or result.concentration,
                protocol.excess(result.grade), finite_shape(result), i)

    return min(indices, key=rank)


def best_of_eight(cases, runner, protocol, grader):
    messages = [prompt_messages(case) for case in cases]
    texts, first_stats = runner.run(runner.render(messages), n=8, sample=True, seed_offset=1)
    graded = grader([(case, text) for case, candidates in zip(cases, texts) for text in candidates])
    records = []
    to_retry, retry_indices = [], []
    for i, (case, candidates) in enumerate(zip(cases, texts)):
        scored = list(zip(candidates, graded[8 * i:8 * i + 8]))
        chosen = best_candidate(case, scored, protocol)
        text, result = scored[chosen]
        records.append({
            **case_record(case), "selected_index": chosen,
            "candidates": [record_call(protocol, case, *candidate) for candidate in scored],
            "r1": None, "bon8_pass": passed(result), "bon8_r1_pass": passed(result),
        })
        if not passed(result):
            retry_indices.append(i)
            to_retry.append(retry_messages(messages[i], text, result, protocol))
    retry_stats = None
    if to_retry:
        replies, retry_stats = runner.run(runner.render(to_retry))
        retried = grader([(cases[i], text) for i, (text,) in zip(retry_indices, replies)])
        for i, (text,), result in zip(retry_indices, replies, retried):
            records[i]["r1"] = record_call(protocol, cases[i], text, result)
            records[i]["bon8_r1_pass"] = passed(result)
    return records, {"bon8": first_stats, "bon8_retry": retry_stats}


def evaluate(args):
    cases = load_test_cases(args.test, args.oracle)
    protocol = protocol_module()
    grader = Grader(protocol, args.workers)
    runner = VLLMRunner(args.worker_model, args)

    times = {}

    def generate(conversations):
        outputs, stats = runner.run(runner.render(conversations))
        times[f"r{len(times)}"] = stats
        return [text for (text,) in outputs]

    attempts = greedy_retries(cases, generate, protocol, retries=2, grader=grader)
    records = []
    for case, row in zip(cases, attempts):
        output = case_record(case)
        cumulative = cumulative_numeric = cumulative_official = False
        for r in range(3):
            attempt = record_call(protocol, case, *row[r]) if r < len(row) else None
            if attempt is not None:
                cumulative = cumulative or attempt["passed"]
                cumulative_numeric = cumulative_numeric or attempt["numeric_pass"]
                cumulative_official = cumulative_official or attempt["official_nchg_pass"]
            output[f"r{r}"] = attempt
            output[f"r{r}_cumulative_pass"] = cumulative
            output[f"r{r}_cumulative_numeric_pass"] = cumulative_numeric
            output[f"r{r}_cumulative_official_nchg_pass"] = cumulative_official
        records.append(output)

    tag = args.worker_tag
    write_jsonl(args.out / f"{tag}_r0_r1_r2.jsonl", records)
    bon, bon_times = best_of_eight(cases, runner, protocol, grader)
    grader.close()
    write_jsonl(args.out / f"{tag}_bon8_r1.jsonl", bon)
    summary = {
        "model": str(args.worker_model), "cases": len(cases),
        "d2_flags_available": sum(type(case.get("is_d2_solvable")) is bool for case in cases),
        "load_seconds": runner.load_seconds, "engine": runner.settings,
        "passes": {name: sum(row[f"{name}_cumulative_pass"] for row in records)
                   for name in ("r0", "r1", "r2")},
        "numeric_passes": {name: sum(row[f"{name}_cumulative_numeric_pass"] for row in records)
                           for name in ("r0", "r1", "r2")},
        "official_nchg_passes": {name: sum(row[f"{name}_cumulative_official_nchg_pass"] for row in records)
                                 for name in ("r0", "r1", "r2")},
        "greedy_guard_attempts": {
            flag: sum(bool(row[r][flag]) for row in records for r in ("r0", "r1", "r2") if row[r])
            for flag in ("dilution", "concentration")
        },
        "bon8_pass": sum(row["bon8_pass"] for row in bon),
        "bon8_r1_pass": sum(row["bon8_r1_pass"] for row in bon),
        # Official D3 rule (each changed name counts, <= 3), comparable to the D2/D3 baselines.
        "bon8_official_nchg_pass": sum(row["candidates"][row["selected_index"]]["official_nchg_pass"] for row in bon),
        "bon8_r1_official_nchg_pass": sum(row["candidates"][row["selected_index"]]["official_nchg_pass"]
                                          or bool(row["r1"] and row["r1"]["official_nchg_pass"]) for row in bon),
        "replace_used_r0": sum(bool(row["r0"] and row["r0"]["used_replace"]) for row in records),
        "unnecessary_replace_r0": sum(bool(row["r0"] and row["r0"]["unnecessary_replace"]) for row in records),
        "hard_cases": sum(case.get("is_d3_solvable") is False for case in cases),
        "hard_passes_r2": sum(row["r2_cumulative_pass"] for row, case in zip(records, cases)
                              if case.get("is_d3_solvable") is False),
        "v3_1_audit": v3_1_audit(cases, records, bon),
        "grade_failures": len(GRADE_FAILURES),
        "generation_timing": {**times, **bon_times},
    }
    write_json(args.out / f"{tag}_eval_summary.json", summary)
    print(f"{tag} {summary['passes']} BoN8+r1={summary['bon8_r1_pass']}/{len(cases)}", flush=True)


def benchmark(args):
    cases = read_split(args.val, VAL_SIZE, require_d2=True)
    picked = random.Random(args.seed).sample(cases, args.bench_cases)
    mode = args.worker.removeprefix("speed-")
    runner = None
    if mode == "fp8":
        errors = []
        for scheme in FP8_SCHEMES:
            try:
                runner = VLLMRunner(args.worker_model, args, prefix_cache=False, quantization=scheme)
                break
            except Exception as error:  # noqa: BLE001 - try the next online FP8 scheme name
                errors.append(f"{scheme}: {type(error).__name__}: {error}"[:400])
        if runner is None:
            raise RuntimeError("; ".join(errors))
    else:
        runner = VLLMRunner(args.worker_model, args, prefix_cache=(mode == "on"))
    prompts = runner.render([prompt_messages(case) for case in picked])
    # The first request follows engine startup (including its own warmups).
    # Compile/capture and prefix state then warm on the same prompts in every engine.
    first, cold = runner.run(prompts)
    for _ in range(2):
        runner.run(prompts)
    warm = [runner.run(prompts)[1] for _ in range(args.bench_repeats)]
    single = prompts[:1]
    runner.run(single)
    warm_single = [runner.run(single)[1] for _ in range(args.bench_repeats)]
    protocol = protocol_module()
    quality = [passed(grade) for grade in (Grader(protocol, 1)([(case, text) for case, (text,) in zip(picked, first)]))]
    write_json(args.out / f"_speed_v3_{mode}.json", {
        "engine": runner.settings, "engine_load_seconds": runner.load_seconds,
        "first_batch_after_engine_start": cold, "timed_warm_batches": warm,
        "warm_median_seconds": statistics.median(row["seconds"] for row in warm),
        "warm_median_completion_tokens_per_second": statistics.median(
            row["completion_tokens_per_second"] for row in warm),
        "timed_warm_single_requests": warm_single,
        "warm_single_median_seconds": statistics.median(row["seconds"] for row in warm_single),
        "warm_single_median_completion_tokens_per_second": statistics.median(
            row["completion_tokens_per_second"] for row in warm_single),
        "greedy_r0_passes_on_benchmark_prompts": sum(quality),
        "case_ids": [ids_key(case) for case in picked],
    })


def benchmark_winner(models, override):
    if override != "auto":
        return override, {"rule": "explicit --benchmark-model override"}
    scores = {}
    for tag, path in models.items():
        meta = path / "train_meta.json"
        if not meta.is_file():
            raise FileNotFoundError(f"{meta} is required for validation-based winner selection "
                                    "(or use explicit --benchmark-model)")
        validation = json.loads(meta.read_text(encoding="utf-8"))["best_validation"]
        if validation["n"] != VAL_SIZE:
            raise ValueError(f"{meta}: winner selection requires {VAL_SIZE} validation cases")
        scores[tag] = selection_key(validation)
    # dict order prefers Stage 1 on an exact tie, independently of held-out scores.
    return max(scores, key=scores.get), {
        "rule": "validation selection_score, then cumulative r01, then r0; exact tie favors SFT",
        "validation_keys": scores,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, nargs="+", default=TEST_FILES)
    p.add_argument("--val", type=Path, nargs="+", default=VAL_FILES)
    p.add_argument("--oracle", type=Path, default=TARGET / "data/v3_oracle_report.json")
    p.add_argument("--sft-model", type=Path, default=STAGE1_MERGED)
    p.add_argument("--grpo-model", type=Path, default=STAGE2_MERGED)
    p.add_argument("--out", type=Path, default=TARGET / "outputs/results")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=default_workers(), help="CPU processes for calculator grading")
    p.add_argument("--models", nargs="+", choices=("sft", "grpo"), default=["sft", "grpo"],
                   help="Models to evaluate now; a missing requested model is a failure")
    p.add_argument("--benchmark-model", choices=("auto", "sft", "grpo"), default="auto")
    p.add_argument("--speed", choices=("all", "prefix", "none"), default="all",
                   help="all = BF16 prefix off/on + online FP8; failures never affect the evaluation outputs")
    p.add_argument("--bench-cases", type=int, default=64)
    p.add_argument("--bench-repeats", type=int, default=5)
    p.add_argument("--worker", choices=("evaluate", "speed-off", "speed-on", "speed-fp8"), help=argparse.SUPPRESS)
    p.add_argument("--worker-model", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-tag", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 1 <= args.bench_cases <= VAL_SIZE or args.bench_repeats < 1:
        p.error(f"bench-cases must be 1..{VAL_SIZE} and bench-repeats must be positive")
    if args.worker:
        if args.worker == "evaluate":
            evaluate(args)
        else:
            benchmark(args)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    models = {"sft": args.sft_model, "grpo": args.grpo_model}
    child_env = {**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}

    def worker(kind, tag):
        # Each engine runs in its own process so GPU memory is fully released between runs.
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker", kind,
                   "--worker-model", str(models[tag]), "--worker-tag", f"qwen4b_v3_1_{tag}"]
        started = time.monotonic()
        code = subprocess.run(command, env=child_env).returncode
        return code, time.monotonic() - started

    failed, wall = [], {}
    for tag in models:
        if tag not in args.models:
            continue
        if not (models[tag] / "config.json").is_file():
            print(f"skip {tag}: no merged model at {models[tag]}", flush=True)
            failed.append(tag)
            continue
        code, wall[f"evaluate_{tag}"] = worker("evaluate", tag)
        if code:
            failed.append(tag)
    evaluations = {tag: json.loads(path.read_text(encoding="utf-8"))
                   for tag in models if (path := args.out / f"qwen4b_v3_1_{tag}_eval_summary.json").is_file()}

    speed = {"evaluation": evaluations, "evaluation_failures": failed, "wall_seconds": wall}
    modes = {"all": ("off", "on", "fp8"), "prefix": ("off", "on"), "none": ()}[args.speed]
    try:
        winner, rule = benchmark_winner({tag: models[tag] for tag in models if tag not in failed}, args.benchmark_model)
        speed.update(benchmark_model=winner, model_path=str(models[winner]), winner_selection=rule)
    except Exception as error:  # noqa: BLE001 - speed is optional; evaluation outputs are already saved
        modes, speed["benchmark_error"] = (), f"{type(error).__name__}: {error}"
    measurements, errors = {}, {}
    for mode in modes:
        path = args.out / f"_speed_v3_{mode}.json"
        try:
            code, wall[f"speed_{mode}"] = worker(f"speed-{mode}", winner)
            if code or not path.is_file():
                raise RuntimeError(f"speed worker exited with code {code}")
            measurements[mode] = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
        except Exception as error:  # noqa: BLE001 - isolate every speed configuration
            errors[mode] = f"{type(error).__name__}: {error}"[:500]
            print(f"speed {mode} failed: {errors[mode]}", flush=True)
    ids = {tuple(map(tuple, m["case_ids"])) for m in measurements.values()}
    if len(ids) > 1:
        errors["case_order"] = "speed configurations benchmarked different case orders"
    base = measurements.get("off")
    speed.update({
        "workload": "Same sampled validation prompts and order in each engine; first batch, then warm batch and "
                    "single-request medians; timing includes vLLM tokenization, excludes chat template rendering",
        "configurations": measurements, "speed_errors": errors,
        "speedup_vs_bf16_prefix_off": {
            mode: {"warm_batch": base["warm_median_seconds"] / m["warm_median_seconds"],
                   "warm_single": base["warm_single_median_seconds"] / m["warm_single_median_seconds"]}
            for mode, m in measurements.items() if base and mode != "off"},
    })
    write_json(args.out / "speed_v3.json", speed)
    print(f"Saved {args.out / 'speed_v3.json'}; evaluation failures={failed}; speed errors={sorted(errors)}", flush=True)
    if failed:
        raise SystemExit(f"evaluation failed for {failed}")


if __name__ == "__main__":
    main()
