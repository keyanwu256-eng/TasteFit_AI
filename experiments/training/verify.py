"""Verify training settings and saved retry outputs without loading a model."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def csv_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    runs = json.loads((RESULTS / "validation.json").read_text(encoding="utf-8"))
    initial, sft, grpo = (runs[k] for k in ("initial", "sft", "grpo"))
    manifest = json.loads((HERE / "initial/manifest.json").read_text(encoding="utf-8"))
    for name, ref in manifest["protocol"].items():
        raw = (HERE / "initial/protocol" / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == ref["sha256"], name)
    check(initial["train_rows"] == manifest["data"]["train_short_json.jsonl"]["rows"] == 15150,
          "initial SFT rows")
    check(initial["best_epoch"] == 2 and initial["lora_r"] == 16, "initial checkpoint")
    counts = Counter()
    for r in csv_rows("sections.csv"):
        counts[r["version"], r["stage"], r["section"]] += int(r["rows"])
    for stage, expected in (("sft", sft["train_rows"]), ("grpo", 1540)):
        n = sum(v for (version, kind, _), v in counts.items() if version == "v3.1" and kind == stage)
        check(n == expected, stage)
    check([counts[version, "sft", group] for version in ("v3", "v3.1")
           for group in ("two_turn_recovery", "two_turn_recovery_null")] == [750, 0, 500, 750],
          "SFT retry examples")
    print("도구 SFT 15,150행 · 재시도 포함 SFT 5,484행 · GRPO 문항 풀 1,540행")
    steps = csv_rows("rollouts.csv")
    check([int(r["step"]) for r in steps] == list(range(1, grpo["rollout_steps"] + 1)), "step IDs")
    for r in steps:
        active = int(r["active_completions"])
        check(active == (grpo["B"] - int(r["tied_groups"])) * grpo["G"], r["step"])
        check(bool(r["loss"]) == (active > 0) and math.isfinite(float(r["reward_mean"])), "training statistics")
    updates = sum(int(row["active_completions"]) > 0 for row in steps)
    check(updates == grpo["optimizer_updates"] == 76, "optimizer steps")
    scores = {}
    for r in grpo["history"]:
        val = r["validation"]
        score = val["r01_pass"] - 0.25 * val["unnecessary_replace_attempts"]
        check(val["n"] == 406 and score == val["selection_score"], "validation")
        scores[r["step"]] = (score, val["r01_pass"], val["r0_pass"])
    winner = max(scores, key=scores.get)
    check(winner == grpo["best_step"] == 40, "best step")
    print(f"GRPO {len(steps)}회 · 가중치 갱신 {updates}회 · 선택한 체크포인트 {winner}단계")
    retries = csv_rows("retries.csv")
    with (HERE.parent / "quantitative/requests.csv").open(encoding="utf-8-sig", newline="") as f:
        ids = {r["case"] for r in csv.DictReader(f)}
    check(len(ids) == 999, "evaluation cases")
    check({r["version"] for r in retries} == {"v3", "v3.1"}, "versions")
    for version, expected in (("v3", (170, 108, 43)), ("v3.1", (167, 21, 0))):
        sample = [r for r in retries if r["version"] == version]
        cases = {r["case"] for r in sample}
        check(len(cases) == len(sample) and cases <= ids, "unique retry IDs")
        invalid = [r for r in sample if r["error"] == "unknown_replace"]
        copied = [r for r in sample if "대체재료" in r["first_retry"]]
        check(all(r in invalid for r in copied), "placeholder classification")
        check((len(sample), len(invalid), len(copied)) == expected, version)
        print(f"{version} 첫 재시도 {len(sample)}건 · 허용 밖 교체 {len(invalid)}건 · 예시 문구 복사 {len(copied)}건")
    matched = csv_rows("ablation.csv")
    check(len(matched) == len(ids) and {r["case"] for r in matched} == ids, "ablation cases")
    with (HERE.parent / "quantitative/final_999.csv").open(encoding="utf-8-sig", newline="") as f:
        measured = {(r["case"], r["method"]): r["official"] for r in csv.DictReader(f)}
    for r in matched:
        check(r["grpo_r2"] == measured[r["case"], "sequential"] and
              r["grpo_bon8_r1"] == measured[r["case"], "best8"], "matched GRPO verdicts")
        for model in ("sft", "grpo"):
            values = [int(r[f"{model}_{k}"]) for k in ("r0", "r1", "r2", "bon8_r1")]
            check(set(values) <= {0, 1} and values[0] <= values[1] <= values[2], r["case"])
    for model, expected in (("sft", [823, 843, 853, 857]), ("grpo", [827, 842, 849, 863])):
        totals = [sum(int(r[f"{model}_{k}"]) for r in matched) for k in ("r0", "r1", "r2", "bon8_r1")]
        check(totals == expected, model)
        print(f"{model.upper()} · 순차 통과 {totals[2]}/999 · 후보 비교 통과 {totals[3]}/999")
    pepper = json.loads((HERE / "examples/pepper.json").read_text(encoding="utf-8"))
    for example in pepper["retries"]:
        key = (example["version"], example["case"])
        saved = next(r for r in retries if (r["version"], r["case"]) == key)
        check(saved["first_retry"] == example["text"], "pepper retry")


if __name__ == "__main__":
    verify()
