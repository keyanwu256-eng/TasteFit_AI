"""저장된 요청별 측정값과 변경 분량으로 발표 6·7·13~15장을 검산한다."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(condition, label):
    if not condition:
        raise ValueError(f"검산 실패 — {label}")


def table(name, *columns):
    """행 순서에 의존하지 않도록 키를 만들고 중복·빈 키를 거부한다."""
    result = {}
    with (HERE / name).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(row[col] for col in columns)
            check(all(key) and key not in result and None not in row and None not in row.values(),
                  f"{name} {key}")
            result[key] = row
    return result


def flag(value):
    check(value in ("0", "1"), f"판정값 {value!r}")
    return value == "1"


def verify_requests():
    req = {q: row for (q,), row in table("requests.csv", "case").items()}
    train = {k: int(r["sft"]) + int(r["grpo"])
             for (k,), r in table("training_counts.csv", "alias").items()}
    expected = {f"{p}{i:03d}" for p, n in (("F", 249), ("R", 750)) for i in range(1, n + 1)}
    check(set(req) == expected, "출처별 요청 식별자")
    recipes = Counter(r["recipe"] for r in req.values())
    templates = {r["template"] for r in req.values()}
    check(len(recipes) == 333 and set(recipes.values()) == {3}, "레시피당 요청 수")
    check(all(train[k] == 0 for k in recipes), "학습 레시피 중복")
    check(len(templates) == 32 and all(train[t] > 0 for t in templates), "요청 표현")
    check(len({(r["recipe"], r["taste"], r["goal"]) for r in req.values()}) == len(req),
          "레시피·목표 맛·목표 변화율 중복")
    check(all(abs(float(r["goal"])) in (0.15, 0.30) for r in req.values()), "목표 변화율")
    for p, source in (("F", "식약처"), ("R", "만개의레시피")):
        subset = [r for q, r in req.items() if q.startswith(p)]
        count = len({r["recipe"] for r in subset})
        check(count * 3 == len(subset), source)
        print(f"{source} {count}종 · {len(subset)}건")
    tastes = Counter(r["taste"] for r in req.values())
    check(tastes == {"sweet": 316, "salty": 271, "umami": 263, "sour": 149}, "맛별 요청 수")
    print(f"평가 레시피 {len(recipes)}종 모두 학습 ID와 분리 · 학습에 등장한 요청 표현 {len(templates)}종")
    print("맛별 요청 수", dict(tastes))
    return req


def passed(error, other_max, new_taste, mass, changed):
    return (0 <= error <= 0.05 and 0 <= other_max <= 0.05 and new_taste == 0
            and 0 <= mass <= 0.10 and 0 <= changed <= 3)


def evaluate(req, early):
    """최종 선택된 답을 채점한다. 탈락한 후보로 교체하거나 추가 기회를 주지 않는다."""
    methods = ("direct", "tool_first", "tool_best8") if early else ("sequential", "best8")
    cases = {q for q in req if not early or q.startswith("F")}
    rows = table("early_249.csv" if early else "final_999.csv", "case", "method")
    check(set(rows) == {(q, m) for q in cases for m in methods}, "요청별 방법 누락·추가")
    wins = {m: set() for m in methods}
    initial = Counter()
    for (q, m), r in rows.items():
        valid = flag(r["valid"])
        if early:
            direction = flag(r["direction"])
            error = float(r["error"]) if valid else None
            guard = True
            count = "changed"
        else:
            check(0 <= int(r["retries"]) <= (2 if m == "sequential" else 1), f"{q} 재시도")
            check(r["selected"] == "" if m == "sequential" else 1 <= int(r["selected"]) <= 8,
                  f"{q} 선택 후보")
            goal = float(req[q]["goal"])
            delta = float(r["delta"]) if valid else None
            direction = valid and delta * goal > 0 and abs(delta) >= 0.02
            error = abs(delta - goal) if valid else None
            guard = valid and flag(r["guard"])
            count = "effective"
        accepted = (valid and direction and guard and
                    passed(error, float(r["other_max"]), int(r["new_taste"]),
                           float(r["mass"]), int(r[count])))
        check(accepted == flag(r["accepted"]), f"{q} {m} 기본 판정")
        if m == "direct" and valid and direction:
            initial["direction"] += 1
            if error <= 0.05:
                initial["target"] += 1
                initial["other_fail"] += float(r["other_max"]) > 0.05
        if accepted:
            initial[m] += 1
        official = accepted and 0 <= int(r["changed"]) <= 3
        if not early:
            check(official == flag(r["official"]), f"{q} {m} 공식 변경 수")
        if official:
            wins[m].add(q)
    totals = tuple(len(wins[m]) for m in methods)
    if early:
        a, b, c = (initial[k] for k in ("direction", "target", "other_fail"))
        print(f"6장 방향 일치 {a} → 목표 범위 {b} · 범위 밖 {a-b} · 다른 맛 초과 {c}")
        check((a, b, c) == (215, 87, 19), "직접 생성 단계별 통과")
        check(totals == (68, 188, 193), "7장")
    else:
        check(totals == (849, 863), "확장 평가")
        check((initial["sequential"], initial["best8"]) == (860, 872), "변경 수 재검사 전")
    for m in methods:
        n = len(wins[m])
        note = ""
        if not early:
            mfds = sum(q.startswith("F") for q in wins[m])
            check(mfds == {"sequential": 196, "best8": 198}[m], f"{m} 출처별 통과")
            note = f" · 식약처 {mfds}, 만개의레시피 {n-mfds} · 변경 수 재검사 전 {initial[m]}"
        print(f"{m} {n}/{len(cases)} ({n/len(cases):.1%}){note}")
    return rows, wins


def lettuce(req, results):
    data = table("lettuce.csv", "case", "candidate")
    q = "F071"
    check(set(data) == {(q, str(i)) for i in range(1, 9)}, "상추 겉절이 후보")
    goal = float(req[q]["goal"])
    check(req[q]["taste"] == "salty" and goal == -0.30, "상추 겉절이 목표")
    outcomes = Counter()
    for (_, i), r in data.items():
        salt, umami = float(r["salty"]), float(r["umami"])
        other = max(abs(umami), abs(float(r["sweet"])), abs(float(r["sour"])))
        ok = passed(abs(salt - goal), other, 0, float(r["mass"]), int(r["changed"]))
        check(ok == flag(r["official"]) == flag(r["selected"]), f"{q} 후보 {i}")
        if ok:
            best = results[q, "best8"]
            check(best["selected"] == i and best["delta"] == r["salty"] and best["retries"] == "0",
                  "상추 겉절이 최종 선택")
        portions = tuple(float(r[k]) for k in ("soy_before_g", "soy_after_g", "low_sodium_soy_g"))
        outcomes[portions, round(100 * salt, 1), round(100 * umami, 1), ok] += 1
    check(outcomes == {((2, 1.4, 0), -28.1, -26.3, False): 7,
                       ((2, 0.6, 1.3), -26.0, -4.3, True): 1}, "14장")
    for ((before, soy, low), salt, umami, ok), n in outcomes.items():
        print(f"상추 겉절이 {n}개 · 간장 {before:g}→{soy:g} g, 저염간장 {low:g} g · "
              f"짠맛 {salt:+.1f}%, 감칠맛 {umami:+.1f}% · {'통과' if ok else '탈락'}")


def compare(req, results, model):
    # D3에서 답을 찾은 요청만 수치가 있다. 실패 132건은 원래 판정과 대조한다.
    baseline = {q: r for (q,), r in table("d3_accepted.csv", "case").items()}
    d3 = set(baseline)
    check(d3 == {q for q, r in req.items() if flag(r["d3_pass"])}, "D3 통과 요청 대조")
    for q, r in baseline.items():
        error = abs(float(r["delta"]) - float(req[q]["goal"]))
        check(passed(error, float(r["other_max"]), int(r["new_taste"]),
                     float(r["mass"]), int(r["changed"])), f"{q} D3 통과 조건")
    mfds = sum(q.startswith("F") for q in d3)
    check(mfds == 206, "D3 출처별 통과")
    print(f"D3 식약처 {mfds}, 만개의레시피 {len(d3)-mfds}")
    both = model & d3
    neither = set(req) - (model | d3)
    print(f"D3 {len(d3)}/{len(req)} ({len(d3)/len(req):.1%}) · 동시 통과 {len(both)} · "
          f"D3만 {len(d3-model)} · 모델 조합만 {len(model-d3)} · 양쪽 탈락 {len(neither)}")
    check((len(both), len(d3-model), len(model-d3), len(neither)) == (841, 26, 22, 110), "교집합")

    changes = defaultdict(dict)
    for (q, item), r in table("changes.csv", "case", "item").items():
        grams = tuple(float(r[k]) for k in ("before_g", "d3_g", "model_g"))
        check(min(grams) >= 0 and max(grams) - min(grams) > 1e-7, f"{q} {item} 변경량")
        changes[q][item] = grams
    check(set(changes) == both == {q for q, r in req.items() if r["different"] != ""}, "변경표 범위")

    counts = Counter()
    for q, items in changes.items():
        r = req[q]
        different = any(abs(a - b) > 1e-7 for _, a, b in items.values())
        check(different == flag(r["different"]), f"{q} 재료표 일치 여부")
        for col, side in ((1, "d3"), (2, "model")):
            pairs = [(v[0], v[col]) for v in items.values()]
            visible = sum(abs(x-y) > 1e-7 for x, y in pairs)
            official = sum((x == 0 and y > 0) or abs(x-y) > max(0.1, x*0.02) for x, y in pairs)
            check(visible == int(r["visible_"+side]) and official == int(r["changed_"+side]) <= 3,
                  f"{q} {side} 변경 재료 수")
        check(r["changed_model"] == results[q, "best8"]["changed"], f"{q} 모델 변경 수")
        check(r["changed_d3"] == baseline[q]["changed"], f"{q} D3 변경 수")
        if different:
            a, b = int(r["visible_d3"]), int(r["visible_model"])
            counts["model" if b < a else "d3" if a < b else "tie"] += 1
    n = sum(counts.values())
    print(f"재료표 동일 {len(both)-n} · 다름 {n} · 모델 조합이 적음 {counts['model']} · "
          f"동수 {counts['tie']} · D3가 적음 {counts['d3']}")
    check(counts == {"model": 58, "tie": 119, "d3": 20}, "15장 변경 재료 수")

    jam = changes["R344"]
    check(jam == {"설탕": (300, 361, 361), "레몬즙": (30.44, 30.44, 32), "식초": (0, 1.3, 0)},
          "자두잼 변경표")
    check(req["R344"]["taste"] == "sweet" and float(req["R344"]["goal"]) == 0.15, "자두잼 목표")
    for side, row in (("D3", baseline["R344"]), ("모델 조합", results["R344", "best8"])):
        value = float(row["delta"])
        check(round(value * 100, 1) == 14.5, f"자두잼 {side} 단맛")
        print(f"자두잼 {side} 단맛 {value:+.1%}")
    for name, (before, a, b) in jam.items():
        print(f"자두잼 {name} · 원래 {before:g} g · D3 {a:g} g · 모델 조합 {b:g} g")


def main():
    req = verify_requests()
    evaluate(req, early=True)
    results, wins = evaluate(req, early=False)
    lettuce(req, results)
    compare(req, results, wins["best8"])
    print("검산 완료")


if __name__ == "__main__":
    main()
