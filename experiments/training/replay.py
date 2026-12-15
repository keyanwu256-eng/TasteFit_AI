"""Run the saved examples through the same ToolFT code as the app. CPU only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
from v3_common import protocol_module
from train_v3_hard_grpo_h100 import reward_for_result


def replay():
    protocol = protocol_module()
    params = json.loads((HERE / "results/validation.json").read_text(encoding="utf-8"))["grpo"]
    for key in ("rice", "pepper"):
        row = json.loads((HERE / "examples" / (key + ".json")).read_text(encoding="utf-8"))
        case = row["case"]
        if key == "rice":
            answers = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
            labels = ["간장만", "가루도 추가"]
        else:
            answers = [r["text"] for r in row["retries"]]
            labels = ["기존 모델의 첫 재시도", "개선 모델의 첫 재시도"]
        results = []
        for label, answer in zip(labels, answers, strict=True):
            result = protocol.apply_call(case, answer)
            reward = reward_for_result(case, result, protocol.excess,
                                       params["unnecessary_penalty"], params["unknown_replace_reward"])
            results.append(result)
            if result.error:
                print(f"{label} | {result.error} | 보상 {reward:.3f}")
                continue
            weights = {r["name"]: r["grams"] for r in case["items"]}
            changes = ", ".join(f"{r['name']} {r['grams']:g} g" for r in result.items
                                if weights.get(r["name"], 0) != r["grams"])
            print(f"{label} | {changes} | 목표 축 {result.grade['d_req']:+.1%} | "
                  f"다른 맛 최대 변화 {result.grade['other_max']:.1%} | "
                  f"{'통과' if result.passed else '탈락'} | 보상 {reward:.3f}")
        first, second = results
        if first.passed or not second.passed:
            raise ValueError(f"{key} 판정 불일치")
        if key == "rice":
            values = [(round(r.grade["d_req"] * 100, 1),
                       round(r.grade["others"]["umami"] * 100, 1)) for r in results]
            if values != [(-11.3, -13.6), (-11.3, -0.1)]:
                raise ValueError(f"8장과 다른 계산 결과 {values}")
        else:
            after = {r["name"]: r["grams"] for r in second.items}
            if (first.error != "unknown_replace" or after["간장"] != 79.5 or after["소금"] != 4.1
                    or round(second.grade["d_req"] * 100, 1) != -29.7):
                raise ValueError("9장과 다른 재시도 결과")


if __name__ == "__main__":
    replay()
