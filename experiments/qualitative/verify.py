"""저장된 L/R 심사 점수에서 개별 판정, 모델별 표, 쌍별 합의를 다시 계산한다."""

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JUDGES = ("GPT", "Gemini", "Meta")
ORDERS = ("AB", "BA")
OUTCOMES = {"A 선호", "B 선호", "동점", "A만 위반", "B만 위반", "양쪽 위반"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def decide(row, pair):
    """L/R 순서로 기록한 두 점수와 필수 조건을 원래 A/B 순서로 복원한다."""
    order = row["제시 순서"]
    context = f'{row["번호"]} {row["심사"]} {order}'
    field = "설명" if row["번호"].startswith("E") else "변경표"
    gate, scores = {}, {}
    check(2 <= len(row["공개 사유"].strip()) <= 120, context + " 사유 길이")
    for side, label in zip("LR", order):
        source = pair[f"{label} {field}"]
        quoted = row[f"{side} 인용"]
        check(quoted.startswith("「") and quoted.endswith("」"), context + " 인용 형식")
        quote = quoted[1:-1]
        if not (2 <= len(quote.strip()) <= 45 and quote in source):
            return "인용 제외"
        gate[label] = row[f"{side} 조건"]
        check(gate[label] in {"ok", "fail", "unknown"}, context + " 조건")
        values = row[f"{side} 점수"].split()
        check(len(values) == 5 and set(values) <= {"0", "1", "2", "?"}, context + " 점수")
        scores[label] = [None if v == "?" else int(v) for v in values]
        if gate[label] == "ok":
            check(all(scores[label][i] != 0 for i in (0, 1, 4)), context + " 조건과 점수 모순")

    # 한쪽이 확인 불가라면 다른 쪽의 위반도 이 응답의 결론으로 채택하지 않는다.
    if "unknown" in gate.values():
        return "확인 불가"
    failed = [label for label in "AB" if gate[label] == "fail"]
    if failed:
        return "양쪽 위반" if len(failed) == 2 else failed[0] + "만 위반"

    a, b = scores["A"], scores["B"]
    common = [i for i in range(5) if a[i] is not None and b[i] is not None]
    if len(common) < 3 or not {0, 1}.issubset(common):
        return "근거 부족"
    # 공통 항목 합계를 10점으로 환산한다. 2점 경계는 반올림 없이 비교한다.
    delta = sum(a[i] - b[i] for i in common) * 5
    if abs(delta) < 2 * len(common):
        return "동점"
    return "A 선호" if delta > 0 else "B 선호"


def ballot(first, reverse):
    if "인용 제외" in (first, reverse):
        return "인용 제외"
    if first not in OUTCOMES or reverse not in OUTCOMES:
        return "근거 부족"
    return first if first == reverse else "순서 불일치"


def aggregate():
    pairs, decisions, results = {}, {}, {}
    for name, prefixes in (("adjustments.csv", "CW"), ("explanations.csv", "E")):
        for pair in read(name):
            key = pair["번호"]
            check(key not in pairs and key[0] in prefixes, f"{key} 번호 중복 또는 파일 오류")
            pairs[key] = pair
    expected = {f"{k}{i:02d}" for k, n in (("C", 50), ("W", 5), ("E", 50))
                for i in range(1, n + 1)}
    check(pairs.keys() == expected, "필요한 쌍 번호와 불일치")
    for row in read("ratings.csv"):
        key, judge, order = row["번호"], row["심사"], row["제시 순서"]
        uid = (key, judge, order)
        check(key in pairs and judge in JUDGES and order in ORDERS, f"{uid} 잘못된 심사")
        check(uid not in decisions, f"{uid} 중복 심사")
        decisions[uid] = decide(row, pairs[key])
        check(decisions[uid] == row["복원 판정"], f"{uid} 순서 복원 후 판정 불일치")
    check(len(decisions) == len(pairs) * len(JUDGES) * 2, "심사 누락")
    for key, pair in pairs.items():
        votes = Counter()
        for judge in JUDGES:
            vote = ballot(*(decisions[key, judge, order] for order in ORDERS))
            check(vote == pair[judge], f"{key} {judge} 심사표 불일치")
            if vote in OUTCOMES:
                votes[vote] += 1
        results[key] = next((v for v, n in votes.items() if n >= 2), "판단 유보")
        check(results[key] == pair["합의"], f"{key} 합의 불일치")
    print(f"{len(decisions)}건의 개별 판정과 {len(pairs) * len(JUDGES)}개 심사표, "
          f"{len(results)}쌍의 합의가 모두 일치합니다.")
    excluded = sorted(f"{k}/{j}/{o}" for (k, j, o), v in decisions.items() if v == "인용 제외")
    print("인용 제외", ", ".join(excluded))
    return pairs, results


def uses_new(changes):
    added = False
    for item in changes.split(", "):
        match = re.fullmatch(r".+ (\d+(?:\.\d+)?)g → (\d+(?:\.\d+)?)g", item)
        check(match, f"변경표 형식 오류 {item}")
        before, after = map(float, match.groups())
        if before == 0 and after > 0:
            added = True
    return added


def summarize(pairs, results):
    for prefix, title in (("C", "재료 조정"), ("W", "웹"), ("E", "조리 설명")):
        subset = {k: v for k, v in results.items() if k.startswith(prefix)}
        counts = Counter(subset.values())
        print(f"\n{title} {len(subset)}쌍", dict(counts))
        if prefix == "E":
            print("A 설명 위반", counts["A만 위반"] + counts["양쪽 위반"],
                  " / B 설명 위반", counts["B만 위반"] + counts["양쪽 위반"])
            continue
        one_side = Counter()
        for key, verdict in subset.items():
            a, b = (uses_new(pairs[key][s + " 변경표"]) for s in "AB")
            if a == b:
                continue
            if verdict in {"A 선호", "B 선호"}:
                winner_added = a if verdict == "A 선호" else b
                verdict = "새 재료 사용 선호" if winner_added else "기존 재료만 사용 선호"
            one_side[verdict] += 1
        print(f"한쪽만 새 재료를 쓴 {sum(one_side.values())}쌍", dict(one_side))
    for key in ("C24", "W02", "E16", "E24", "E42"):
        print(key, pairs[key]["요리"], results[key])


if __name__ == "__main__":
    summarize(*aggregate())
