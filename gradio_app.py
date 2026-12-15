"""TasteFit AI의 레시피 조정과 실험 평가를 한 화면에서 실행합니다.

레시피 조정
- 슬라이더: 실제 자료는 ToolFT 계산기, 모의 자료는 모의 레시피용 rebalance를 사용합니다.
- 자연어: 요청을 규칙으로 읽고, 맛 하나를 바꾸는 요청이면 미세조정한 모델이 ZeroGPU에서 바꿀 재료를 고르고
  계산기가 양을 정해 검사합니다(tastefit_toolft.py, tastefit_model.py). 모델이 못 맞추면 같은 검사를 쓰는 계산기 탐색을 하고,
  그래도 통과한 답이 없으면 레시피를 바꾸지 않습니다. 복합 요청은 슬라이더와 같은 계산기로 검증합니다.
데이터는 tastefit_bundle.json(식약처 레시피, 국가표준식품성분표)이 있으면 그것을, 없거나 TASTEFIT_DATA=demo면 모의 데이터를 씁니다.
"""

import os
import time
import traceback
from dataclasses import replace
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import tastefit_model as MODEL  # ZeroGPU: spaces를 torch보다 먼저 가져온다

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from adapters import read_json, to_json
from benchmark import CONDITIONS, FAIL_REASON, FIELDS, IMPROVEMENT, benchmark_cases, benchmark_summary
from contracts import Axis, IngredientAmount, RebalanceResult, TargetSpec, format_grams
from demo_data import ADDITIONS_BY_RECIPE, MASTER, RECIPES_BY_CUISINE, SUBSTITUTIONS
from demo_data import demo_change_summary, demo_contributions, demo_taste
from evaluation import AUDIT_FIELDS, DATA_LABELS, KEY_FIELDS, RATING_FIELDS, TASTING_FIELDS
from evaluation import blind_materials, blind_summary, csv_bytes, read_csv, sodium_audit, tasting_summary
from optimizer import NoFeasibleRecipe, SodiumDataUnavailable, rebalance
from radar import LABELS, REFERENCE_AXES, radar_chart, target_ratios
from sodium import meets_sodium_cap, sodium_cap_for_reduction, sodium_comparison
from sodium_test_data import TEST_RECIPE_ID, with_test_sodium
from verification import Status
from verification_import import RULE_LABELS, run_verification_import
from tastefit_bridge import KO, rule_parse


ROOT = Path(__file__).resolve().parent
DOWNLOADS = TemporaryDirectory(prefix="tastefit-gradio-")
BUNDLE = ROOT / "tastefit_bundle.json"
BRIDGE = TOOLFT = None
if os.environ.get("TASTEFIT_DATA", "").lower() != "demo" and BUNDLE.is_file():
    from tastefit_bridge import Bridge

    import tastefit_toolft as TOOLFT
    import tastefit_compare as COMPARE
    from tastefit_adjust import adjust, result_bridge

    BRIDGE = Bridge.load(str(BUNDLE), llm=False)
    MASTER = BRIDGE.master()
    RECIPES_BY_CUISINE = {"한식(밥)": BRIDGE.recipes(demo=True)}
    SUBSTITUTIONS = BRIDGE.substitutions
    DATA_NOTE = ("**실제 자료** · 식약처 조리식품 레시피 DB와 국가표준식품성분표로 계산한 맛 성분의 농도예요"
                 "(맛의 세기가 아니에요). 쓴맛은 계산하지 않아요.")
else:
    DATA_NOTE = "**테스트 데이터** · 예제 레시피와 맛 수치는 시연용입니다."
MODEL_TASTES = ("salty", "sweet", "umami", "sour")
RECIPES = {recipe.recipe_id: recipe for recipes in RECIPES_BY_CUISINE.values() for recipe in recipes}
COMPARE_RECIPES = dict(RECIPES)
if BRIDGE is not None:
    # 기존 시연용 밥 10종과 발표에 쓰는 식약처 레시피. 계산 결과나 생성 문장을 저장하지 않는다.
    COMPARE_RECIPES.update({r.recipe_id: r for r in BRIDGE.recipes(demo=False)
                            if r.recipe_id in {"mfds-818", "mfds-3071", "mfds-859"}})
NO_DATA = "<p>데이터 없음</p>"
INPUT_ERRORS = (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError)
CSS = """
.gradio-container {max-width: 1280px !important; margin-inline:auto !important;}
.tastefit-hero {background: #123d30; color: #effbf3; padding: 2rem; border-radius: 20px;}
.tastefit-hero h1, .tastefit-hero p {color: inherit; margin: .4rem 0;}
@media(max-width:640px) {
    .tastefit-hero {padding: 1rem 1.2rem; word-break:keep-all;}
    .tastefit-hero h1 {font-size: 21px;}
}
.tastefit-table {overflow-x: auto; margin: .6rem 0;}
.tastefit-table table {width: 100%; border-collapse: collapse;}
.tastefit-table th, .tastefit-table td {text-align: left; padding: .45rem; border-bottom: 1px solid #dce7e1;}
.tastefit-table th {background: #e8f4ed; color: #153f30;}
.tastefit-table mark {background: #ddf5e7; color: #123d30; padding: .1rem .3rem;}
"""
if BRIDGE is not None:
    CSS += COMPARE.CSS


def display(value):
    if value is None:
        return "데이터 없음"
    if isinstance(value, bool):
        return "예" if value else "아니요"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def table(rows, marked=()):
    if not rows:
        return NO_DATA
    fields = [field for field in rows[0] if field != "data_kind"]
    label = DATA_LABELS.get(rows[0].get("data_kind"))
    caption = f"<p><strong>{escape(label)}</strong></p>" if label else ""
    body = []
    for index, row in enumerate(rows):
        cells = []
        for field in fields:
            value = escape(display(row[field]))
            cells.append(f"<td>{'<mark>' + value + '</mark>' if index in marked else value}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    headers = "".join(f'<th scope="col">{escape(field)}</th>' for field in fields)
    return caption + '<div class="tastefit-table"><table><thead><tr>' + headers + (
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def export(files):
    directory = Path(mkdtemp(dir=DOWNLOADS.name))
    paths = []
    for filename, data in files.items():
        path = directory / filename
        path.write_bytes(data)
        paths.append(str(path))
    return paths


def csv_export(name, rows):
    return {name: csv_bytes(rows, tuple(rows[0]))} if rows else {}


def recipe_choices(cuisine):
    entries = RECIPES.values() if cuisine == "전체" else RECIPES_BY_CUISINE.get(cuisine, ())
    return [(recipe.name, recipe.recipe_id) for recipe in entries]


def recipe_view(recipe, counterpart=None):
    other = {item.name: format_grams(item.grams) for item in counterpart} if counterpart is not None else {}
    rows = [{"재료": item.name, "중량": format_grams(item.grams)} for item in recipe.ingredients]
    changed = [i for i, row in enumerate(rows) if counterpart is not None and other.get(row["재료"]) != row["중량"]]
    steps = "".join(f"<li>{escape(step)}</li>" for step in recipe.steps)
    return f"<h4>{escape(recipe.name)}</h4>" + table(rows, changed) + (f"<ol>{steps}</ol>" if steps else "")


def calculator_for(recipe_id, use_test):
    if BRIDGE is not None:
        return BRIDGE.taste_vector
    use_test = use_test and recipe_id == TEST_RECIPE_ID

    def calculator(recipe):
        taste = demo_taste(recipe)
        return with_test_sodium(recipe, taste) if use_test else taste

    return calculator


def solve_with_calculator(original, target, calculator):
    if BRIDGE is not None:
        return model_result(original, adjust(BRIDGE, original, target))
    return rebalance(original, target, MASTER, calculator, SUBSTITUTIONS,
                     ADDITIONS_BY_RECIPE.get(original.recipe_id, {}), demo_contributions)


def change_notes(original, result):
    if BRIDGE is not None:
        bridge = result_bridge(BRIDGE, original, result.substitutions)
        return list(bridge.write_dict(original, result)["reasons"])
    return list(demo_change_summary(original, result)) + list((result.substitution_reasons or {}).values())


def calculator_views(original, target, calculator):
    """슬라이더와 계산기 전용 자연어 요청은 같은 검증을 거쳐 같은 방식으로 표시한다."""
    cap = target.max_sodium_mg_per_100g
    try:
        result = solve_with_calculator(original, target, calculator)
    except (NoFeasibleRecipe, SodiumDataUnavailable) as error:
        if BRIDGE is None:
            return render(original, calculator, target, None, [], f"<p>{escape(str(error))}</p>", cap)
        unchanged = RebalanceResult(original.ingredients, (), {}, calculator(original), ())
        views = render(original, calculator, target, unchanged, [], "", cap)
        message = f"<p><strong>레시피를 바꾸지 않았어요.</strong> {escape(str(error))}</p>"
        return views[0], message, *views[2:]
    notes = change_notes(original, result)
    if BRIDGE is not None and not notes:
        notes.append("현재 분량이 조건을 만족해요. 재료를 그대로 두었어요.")
    return render(original, calculator, target, result, notes, "", cap)


def render(original, calculator, target, result, notes, status, cap):
    before = calculator(original).normalized()
    after = result.taste.normalized() if result else None
    adjusted_view = NO_DATA
    if result:
        adjusted = replace(original, ingredients=result.ingredients, steps=())
        adjusted_view = recipe_view(adjusted, original.ingredients)
        notes = list(notes)
        if result.unmet_axes:
            notes.append("목표에 미치지 못한 맛 " + ", ".join(LABELS[axis] for axis in result.unmet_axes))
        if result.unavailable_axes:
            notes.append("맛 자료가 없어 평가할 수 없는 항목 " + ", ".join(LABELS[axis] for axis in result.unavailable_axes))
        if notes:
            adjusted_view += "<h4>재료 변경 내역</h4><ul>" + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>"
    a, b, reduction, ratio, _ = sodium_comparison(before.sodium_mg_per_100g, after.sodium_mg_per_100g if after else None)
    sodium_rows = [{"기존 나트륨 (mg/100 g)": a, "조정 후 (mg/100 g)": b,
                    "감소량 (mg/100 g)": reduction, "감소율 (%)": ratio, "나트륨 상한 (mg/100 g)": cap}]
    if result and target and cap is not None and meets_sodium_cap(b, cap):
        status = "<p><strong>저나트륨 목표를 달성했어요.</strong></p>"
    goal_ratios = target_ratios(before, target) if target else {}
    taste_rows = [{
        "맛": label + (" · 참고" if axis in REFERENCE_AXES else ""),
        "기존": before.ratios[axis], "목표": goal_ratios.get(axis), "조정 결과": after.ratios[axis] if after else None,
    } for axis, label in LABELS.items()]
    mock = "" if BRIDGE is not None else "모의 "
    ancillary = [{"항목": f"{mock}염도 (%)", "기존": before.salinity_pct, "조정 결과": after.salinity_pct if after else None},
                 {"항목": f"{mock}당류 (g/100 g)", "기존": before.sugars_g_per_100g,
                  "조정 결과": after.sugars_g_per_100g if after else None}]
    summary = ("<h4>나트륨 비교</h4>" + status + table(sodium_rows) + "<h4>오미 수치</h4>"
               + table(taste_rows) + table(ancillary))
    return recipe_view(original, result.ingredients if result else None), adjusted_view, summary, radar_chart(before, target, after)


def recipe_result(recipe_id, sweet, salty, umami, sodium_goal, use_test, *, apply=True):
    if recipe_id not in RECIPES:
        return NO_DATA, NO_DATA, NO_DATA, None
    original = RECIPES[recipe_id]
    sodium_goal = sodium_goal or None  # 화면의 빈 칸은 0으로 넘어온다. 0%는 목표가 없는 것으로 본다
    calculator = calculator_for(recipe_id, use_test)
    before = calculator(original).normalized()
    changes = {axis: value / 100 for axis, value in (
        (Axis.SWEET, sweet), (Axis.SALTY, salty), (Axis.UMAMI, umami),
    ) if value}
    cap = sodium_cap_for_reduction(before.sodium_mg_per_100g, sodium_goal)
    target = TargetSpec(changes, max_sodium_mg_per_100g=cap) if apply else None
    if not apply:
        return render(original, calculator, None, None, [], "", None)
    if sodium_goal is not None and cap is None:
        message = "<p>신뢰할 수 있는 나트륨 데이터가 없어 목표를 확인할 수 없어요.</p>"
        return render(original, calculator, target, None, [], message, None)
    return calculator_views(original, target, calculator)


# ---------------------------------------------------------------- 자연어 요청
def parse_spec(original, request):
    if BRIDGE is not None:
        return BRIDGE.target_dict(request, original)
    names = [item.name for item in original.ingredients]
    swaps = [alt for name in names for alt in SUBSTITUTIONS.get(name, ())]
    spec = rule_parse(request, names, list(ADDITIONS_BY_RECIPE.get(original.recipe_id, {})), swaps)
    if spec is None:
        raise ValueError("요청에서 바꿀 맛을 찾지 못했어요. 예: '조금 덜 짜게', '감칠맛은 더'")
    return spec


def describe(spec):
    parts = [f"{KO[a]} {x:+.0%}" for a, x in spec["changes"].items() if x]
    parts += [f"{KO[a]} 그대로" for a, x in spec["changes"].items() if not x]
    if spec.get("fixed_ingredients"):
        parts.append("그대로 둘 재료 " + ", ".join(spec["fixed_ingredients"]))
    if spec.get("excluded_ingredients"):
        parts.append("뺄 재료 " + ", ".join(spec["excluded_ingredients"]))
    if spec.get("max_salinity_pct") is not None:
        parts.append(f"염도 {spec['max_salinity_pct']:g}% 이하")
    return ", ".join(parts) or "바꿀 맛 없음"


def read_html(state, done=False):
    if state.get("error"):
        return f"<p>{escape(state['error'])}</p>"
    line = f"<p><strong>읽은 목표</strong>: {escape(describe(state['spec']))}</p>"
    if state.get("case") and not done and not state.get("model_off"):
        return line + "<p>AI 모델이 바꿀 재료를 고르는 중이에요(ZeroGPU). 처음에는 GPU를 빌리느라 조금 걸릴 수 있어요.</p>"
    return line + (f"<p>{escape(state['note'])}</p>" if state.get("note") else "")


def nl_prepare(recipe_id, request):
    """요청을 읽고 어느 경로로 풀지 정한다(CPU)."""
    return _prepare(recipe_id, request, RECIPES)


def _prepare(recipe_id, request, recipes):
    request = (request or "").strip()
    state = {"recipe_id": recipe_id, "request": request, "spec": None, "case": None, "note": "", "error": ""}
    if recipe_id not in recipes:
        state["error"] = "레시피를 먼저 골라 주세요."
    elif not request:
        state["error"] = "원하는 맛을 적어 주세요. 예: 조금 덜 짜게 해 줘"
    else:
        original = recipes[recipe_id]
        try:
            spec = parse_spec(original, request)
        except ValueError as error:
            state["error"] = str(error)
        else:
            state["spec"] = spec
            asked = {a: x for a, x in spec["changes"].items() if x}
            single = (len(asked) == 1 and next(iter(asked)) in MODEL_TASTES and not spec["fixed_ingredients"]
                      and not spec["excluded_ingredients"] and spec["max_salinity_pct"] is None)
            if not asked:
                state["note"] = "바꿀 맛이 없어 재료 조건만 지켜 계산기가 확인해요."
            elif not single:
                state["note"] = ("여러 맛을 함께 바꾸거나 재료 조건이 있는 요청은 계산기가 바로 맞춰요. "
                                 "AI 모델은 맛 하나(짠맛·단맛·감칠맛·신맛)를 바꾸는 요청을 맡아요.")
            elif TOOLFT is None:
                state["note"] = "테스트 데이터에서는 계산기만 써요."
            else:
                (taste, goal), = asked.items()
                state["case"] = TOOLFT.build_case(
                    BRIDGE.per100, original.recipe_id, original.name,
                    [(item.name, item.grams) for item in original.ingredients], taste, goal, request)
                if not MODEL.ready():  # 모델 없이도 같은 검사를 쓰는 계산기 탐색으로 푼다
                    state["model_off"] = True
                    state["note"] = f"AI 모델을 쓸 수 없어 계산기 탐색만 써요. 모델 상태: {MODEL.STATUS}"
    return state, read_html(state), ""  # 새 요청을 받으면 지난 처리 기록을 지운다


def compare_lora(recipe_id, request):
    """도구를 고를 때는 ON으로 고정하고, 같은 조정안에 대한 설명만 비교한다."""
    if BRIDGE is None:
        return "<p>실제 레시피 자료를 사용하는 화면에서 비교할 수 있어요.</p>"
    if len(request or "") > 180:
        return "<p>맛 조절 요청을 180자 이내로 입력해 주세요.</p>"
    state, _, _ = _prepare(recipe_id, request, COMPARE_RECIPES)
    if state["error"]:
        return f"<p>{escape(state['error'])}</p>"
    if not state["case"]:
        return "<p>비교할 때는 재료 조건 없이 맛 한 가지만 요청해 주세요. 여러 조건은 레시피 조정 탭에서 계산할 수 있어요.</p>"
    try:
        return COMPARE.run(state["case"])
    except Exception:
        traceback.print_exc()
        return "<p>실시간 비교를 완료하지 못했어요. GPU 사용량과 모델 준비 상태를 확인한 뒤 다시 시도해 주세요.</p>"


@MODEL.gpu
def model_rounds_on_gpu(case):
    """ZeroGPU에서 GPU를 빌리는 부분. 모델이 바꿀 재료를 고르고 계산기가 검사한다(평가처럼 최대 세 번)."""
    start = time.perf_counter()
    attempts = TOOLFT.model_rounds(case, MODEL.generate)
    return attempts, round(time.perf_counter() - start, 1)


def nl_model_step(state):
    """모델이 필요할 때만 GPU를 빌린다. 계산기만 쓰는 요청은 GPU 사용량을 쓰지 않는다."""
    if not state or not state.get("case") or not MODEL.ready():
        return state
    try:
        attempts, seconds = model_rounds_on_gpu(state["case"])
    except Exception as error:  # 모델 오류나 ZeroGPU 거절(사용 한도 등)은 계산기 경로로 넘긴다
        return {**state, "model_error": f"{type(error).__name__}: {str(error)[:200]}"}
    return {**state, "attempts": attempts, "model_seconds": seconds}


def model_result(original, attempt):
    sources = {item.name: item.amount_source for item in original.ingredients}
    ingredients = tuple(
        IngredientAmount(item["name"], format_grams(float(item["grams"])), float(item["grams"]),
                         sources.get(item["name"], "계산기 결과"))
        for item in attempt["items"] if float(item["grams"]) > 0)
    swap = (attempt.get("call") or {}).get("replace")
    swaps = ()
    if swap and attempt.get("used_replace"):
        source = next((item.name for item in original.ingredients if TOOLFT.C.clean(item.name) == swap["from"]),
                      swap["from"])
        swaps = ((source, swap["to"]),)
    taste = result_bridge(BRIDGE, original, swaps).taste_vector(replace(original, ingredients=ingredients))
    return RebalanceResult(ingredients, swaps, {}, taste, ())


def trace_html(state, search, path):
    attempts = state.get("attempts") or []
    case = state.get("case")
    why = "AI 모델이 세 번 모두 검사를 통과하지 못해, " if attempts else ""
    labels = {"model": "AI 모델이 고른 재료로 계산기가 양을 정했어요.",
              "search": why + "계산기가 같은 방식의 조합을 차례로 시험해 처음 통과한 답을 썼어요.",
              "none": "AI 모델과 계산기 탐색 모두 검사를 통과한 답을 찾지 못해 레시피를 바꾸지 않았어요.",
              "calculator": "ToolFT 계산기(최적화기)가 바로 양을 정했어요." if BRIDGE is not None
                            else "모의 자료용 계산기를 사용했어요."}
    html = "<h4>처리 기록</h4>" + f"<p>{escape(labels.get(path, ''))}</p>"
    if attempts:
        rows = "".join(f"<li>{index}차: {escape(TOOLFT.call_text(a['call']) if a['call'] else '답 ' + a['text'][:80])}"
                       f" → {escape(TOOLFT.verdict(case, a))}</li>" for index, a in enumerate(attempts, 1))
        seconds = f" ({state['model_seconds']}초)" if state.get("model_seconds") is not None else ""
        html += f"<p><strong>AI 모델 호출</strong>{seconds}</p><ol>" + rows + "</ol>"
    if state.get("model_error"):
        html += f"<p>AI 모델 오류: {escape(state['model_error'])}</p>"
    elif case and "attempts" not in state and not state.get("model_off"):
        html += "<p>AI 모델을 부르지 못했어요(ZeroGPU 사용 한도나 대기 등). 계산기 탐색으로 이어서 처리했어요.</p>"
    if search:
        found = "통과한 조합을 찾았어요" if search["found"] else (
            "시간 안에 통과한 조합을 찾지 못했어요" if search["timed_out"] else "통과하는 조합이 없었어요")
        html += f"<p>계산기 탐색: {search['tried']}개 조합을 {search['seconds']}초 동안 시험해 {found}.</p>"
    return html


def no_answer_html(search):
    """검사를 통과한 답이 없을 때 조정 레시피 자리에 보이는 안내."""
    why = ("계산기 탐색이 제한 시간 안에 끝나지 않아 모든 조합을 보지는 못했어요." if search and search.get("timed_out")
           else "가능한 조합을 모두 시험했지만 통과한 답이 없었어요.")
    return ("<p><strong>레시피를 바꾸지 않았어요.</strong> 요청하지 않은 맛은 ±5% 안, 바꾸는 재료는 3개 이하, "
            "주재료는 0.7~1.3배, 총량 변화는 ±10% 안이라는 규칙을 모두 지키면서 목표에 닿는 답을 찾지 못했어요. "
            f"{why} 시도별 결과는 처리 기록에 있어요.</p>")


def nl_finish(state):
    """검사를 통과한 답만 내보낸다(CPU). 모델 답, 그다음 계산기 탐색이고, 둘 다 없으면 레시피를 바꾸지 않는다.

    여러 맛과 재료 조건은 슬라이더와 같은 계산기로 함께 검사한다.
    GPU 단계가 ZeroGPU에서 거절돼도(사용 한도 등) .failure로 이 단계가 돌고, 그때 상태에는 모델 결과가 없다.
    """
    if not state or state.get("recipe_id") not in RECIPES:
        return NO_DATA, NO_DATA, NO_DATA, None, "", (read_html(state, done=True) if state else "")
    original = RECIPES[state["recipe_id"]]
    calculator = calculator_for(state["recipe_id"], False)
    if state.get("error") or not state.get("spec"):
        views = render(original, calculator, None, None, [], "", None)
        return (*views, f"<p>{escape(state.get('error') or '')}</p>", read_html(state, done=True))
    spec = state["spec"]
    target = TargetSpec({Axis(a): x for a, x in spec["changes"].items()}, tuple(spec["fixed_ingredients"]),
                        tuple(spec["excluded_ingredients"]), spec["max_salinity_pct"])
    attempts = state.get("attempts") or []
    final = next((a for a in attempts if a["passed"]), None)
    search = None
    if final is None and state.get("case"):
        search = TOOLFT.search_first(state["case"])
        final = search["found"]
    result, notes, status = None, [], ""
    if final is not None:
        path = "search" if final["source"] == "search" else "model"
        result = model_result(original, final)
        written = TOOLFT.reasons(TOOLFT.facts(state["case"], final))
        notes = [r["reason"] for r in written["reasons"]] + [written["summary"]]
    elif state.get("case"):  # 바꾸지 않은 레시피를 결과로 두어 표에 '조정 결과 = 기존'으로 보이게 한다
        path = "none"
        result = RebalanceResult(original.ingredients, (), {}, calculator(original), ())
    else:
        views = calculator_views(original, target, calculator)
        return (*views, trace_html(state, None, "calculator"), read_html(state, done=True))
    views = render(original, calculator, target, result, notes, status, None)
    if path == "none":
        views = (views[0], no_answer_html(search), *views[2:])
    return (*views, trace_html(state, search, path), read_html(state, done=True))


def charts(groups):
    valid = [group for group in groups if any(any(value is not None for value in values) for _, values in group[2])]
    if not valid:
        return None
    figure = make_subplots(rows=len(valid), cols=1, subplot_titles=[title for title, _, _ in valid])
    for row, (_, labels, series) in enumerate(valid, 1):
        for name, values in series:
            figure.add_bar(x=labels, y=values, name=name, row=row, col=1)
    figure.update_layout(height=max(350, 300 * len(valid)), barmode="group")
    return figure


def numeric_charts(rows, category, fields):
    return [(field, [row[category] for row in rows], [(field, [row[field] for row in rows])]) for field in fields]


def standard_report(rows, filename, groups):
    files = csv_export(filename, rows)
    return table(rows), charts(groups), export(files) if files else None


def audit_report(data):
    if not data:
        return NO_DATA, None, None
    rows = sodium_audit(read_csv(data, AUDIT_FIELDS))
    labels = [row | {"비교": f'{row["조건"]} · {row["모델"]}'} for row in rows]
    return standard_report(rows, "sodium_summary.csv", numeric_charts(
        labels, "비교", ("나트륨 미감소율 (%)", "평균 절대 오차 (%p)"),
    ))


def blind_files(data, seed):
    if not data:
        return None
    materials, key, blanks = blind_materials(read_json(data.decode("utf-8-sig")), int(seed))
    return export({"blind_materials.md": materials.encode(), "blind_key.csv": csv_bytes(key, KEY_FIELDS),
                   "blind_ratings.csv": csv_bytes(blanks, RATING_FIELDS)})


def blind_report(ratings, key):
    if not ratings or not key:
        return NO_DATA, None, None
    rows = blind_summary(read_csv(ratings, RATING_FIELDS), read_csv(key, KEY_FIELDS))
    groups = [("블라인드 평가 평균", [row["평가 항목"] for row in rows],
               [(label, [row[label] for row in rows]) for label in ("TasteFit AI 평균", "일반 LLM 평균")])]
    return standard_report(rows, "blind_summary.csv", groups)


def tasting_report(data):
    if not data:
        return NO_DATA, None, None
    rows = tasting_summary(read_csv(data, TASTING_FIELDS))
    groups = [(row["측정 항목"], [row["측정 항목"]],
               [(label, [row[label]]) for label in ("기존 평균", "조정 평균")]) for row in rows]
    return standard_report(rows, "tasting_summary.csv", groups)


def benchmark_report(data):
    if not data:
        return NO_DATA, None, None, [], gr.update(choices=[], value=None), NO_DATA, None
    raw = read_csv(data, FIELDS)
    rows = benchmark_cases(raw)
    summary = benchmark_summary(rows)
    groups = []
    for suffix in ("(mg)", "(%)"):
        metrics = [row for row in summary if row["지표"].endswith(suffix) and row["비교 쌍 수"]]
        groups.append(("모델 평가 " + suffix, [row["지표"] for row in metrics],
                       [(label, [row[label] for row in metrics]) for label in CONDITIONS.values()]))
    files = csv_export("model_benchmark_summary.csv", summary) | csv_export("model_benchmark_cases.csv", rows)
    failures = [row for row in rows if row["실패 유형"]]
    choices = [(f'{row["레시피 ID"]} · {row["요청 ID"]} · {row["조건"]}', i) for i, row in enumerate(failures)]
    failure_files = csv_export("model_failure_cases.csv", failures)
    outputs = [{"조건": CONDITIONS[row["condition"]], "레시피 ID": row["recipe_id"],
                "요청 ID": row["request_id"], "모델 출력": row["recipe_draft_json"] or None} for row in raw]
    return (table(summary) + "<h4>요청별 모델 출력</h4>" + table(outputs) + table(rows), charts(groups),
            export(files) if files else None, failures, gr.update(choices=choices, value=None),
            table(failures), export(failure_files) if failure_files else None)


def failure_note(rows, index, reason, improvement):
    if index is None or not 0 <= index < len(rows):
        raise gr.Error("기록할 실패 사례를 선택해 주세요.")
    updated = [row.copy() for row in rows]
    updated[index][FAIL_REASON], updated[index][IMPROVEMENT] = reason, improvement
    return updated, table(updated), export(csv_export("model_failure_cases.csv", updated))


def verification_report(rules, outputs, evidence):
    if not rules or not outputs:
        return NO_DATA, None, None, NO_DATA, NO_DATA
    decode = lambda data: read_json(data.decode("utf-8-sig"))
    supplied_evidence = decode(evidence) if evidence else None
    if evidence and not isinstance(supplied_evidence, dict):
        raise ValueError("검토 근거 파일은 JSON 객체여야 합니다.")
    report, details = run_verification_import(decode(rules), decode(outputs), supplied_evidence)
    rows = []
    for condition, model in report["models"].items():
        scopes = [("전체 요청", model["all_requests"]), ("유효 비교 쌍", model["paired_requests"])]
        scopes.extend((RULE_LABELS[kind], rates) for kind, rates in model["by_rule_type"].items())
        for label, rates in scopes:
            rows.append({
                "data_kind": report["data_kind"], "자료 세트 ID": report["dataset_id"],
                "규칙 버전": report["rule_version"], "조건": CONDITIONS[condition],
                "항목": label, "충족": rates["passed"], "미충족": rates["failed"],
                "검증 불가": rates["unverifiable"], "평가 가능 수": rates["evaluated"],
                "지시 이행률 또는 규칙 통과율 (%)": rates["adherence_pct"], "검증 가능 비율 (%)": rates["coverage_pct"],
            })
    failures = [row for row in details if row["규칙 결과"] == Status.FAIL.value]
    unknown = [row for row in details if row["규칙 결과"] == Status.UNKNOWN.value and row["코드"] != "output_invalid"]
    files = {}
    for suffix, data in (("summary", rows), ("details", details), ("failures", failures), ("unverifiable", unknown)):
        files.update(csv_export(f"instruction_verification_{suffix}.csv", data))
    labels = list(dict.fromkeys(row["항목"] for row in rows))
    groups = []
    for field in ("지시 이행률 또는 규칙 통과율 (%)", "검증 가능 비율 (%)"):
        groups.append((field, labels, [(label, [row[field] for row in rows if row["조건"] == label])
                                      for label in CONDITIONS.values()]))
    counts = f'<p>제출된 비교 쌍 {report["submitted_pairs"]}개 · 유효 비교 쌍 {report["comparable_pairs"]}개</p>'
    return counts + table(rows) + "<h4>요청별 검증 결과</h4>" + table(details), charts(groups), export(files), table(failures), table(unknown)


def safe(callback, empty):
    def run(*args):
        try:
            return callback(*args)
        except INPUT_ERRORS as error:
            detail = str(error)
            gr.Warning(detail if any("가" <= letter <= "힣" for letter in detail)
                       else "파일을 읽을 수 없어요. JSON 또는 CSV 양식을 확인해 주세요.")
            return empty
    return run


def template(filename, fields):
    return export({filename: csv_bytes([], fields)})[0]


def upload(label, extension):
    return gr.File(label=label, file_types=[extension], type="binary")


def report_outputs():
    return gr.HTML(NO_DATA), gr.Plot(label="비교 그래프"), gr.File(label="결과 CSV", file_count="multiple")


def create_app():
    with gr.Blocks(title="TasteFit AI", analytics_enabled=False, delete_cache=(3600, 86400)) as site:
        gr.HTML('<div class="tastefit-hero"><p>TasteFit AI</p><h1>내 입맛에 맞추는 레시피</h1>'
                '<p>목표 맛에 맞게 재료를 조정하고 모델의 결과를 비교해 보세요.</p></div>')
        with gr.Tab("레시피 조정"):
            gr.Markdown(DATA_NOTE)
            with gr.Row():
                with gr.Column(scale=1):
                    cuisine = gr.Dropdown(["전체", *RECIPES_BY_CUISINE], value="전체", label="요리 종류")
                    recipe_id = gr.Dropdown(recipe_choices("전체"), value=next(iter(RECIPES)), label="기존 레시피")
                    mode = gr.Radio(["슬라이더", "자연어"], value="슬라이더", label="목표 입력 방식")
                    with gr.Group() as slider_controls:
                        sweet = gr.Slider(-50, 50, value=0, step=5, label="단맛 변화 (%)")
                        salty = gr.Slider(-50, 50, value=-20, step=5, label="짠맛 변화 (%)")
                        umami = gr.Slider(-50, 50, value=20, step=5, label="감칠맛 변화 (%)")
                        gr.Markdown("ToolFT 계산기로 조정해요. 신맛도 검증하며 쓴맛은 계산하지 않아요."
                                    if BRIDGE is not None else "신맛과 쓴맛은 레이더의 참고 지표입니다.")
                        sodium_goal = gr.Number(label="나트륨 감소 목표 (%)", minimum=0, maximum=100)
                        test_data = gr.Checkbox(label="나트륨 테스트 데이터 사용", value=False,
                                                info="새우볶음밥 전용 임의 수치입니다.")
                        apply = gr.Button("목표 맛 적용", variant="primary")
                    with gr.Group(visible=False) as natural_controls:
                        request = gr.Textbox(label="원하는 맛", placeholder="예: 조금 덜 짜게 해 줘")
                        gr.Examples([["조금 덜 짜게 해 줘"], ["훨씬 덜 달게 해 줘"], ["감칠맛을 조금 더 살려 줘"],
                                     ["덜 짜고 감칠맛은 더"]], inputs=[request], label="예시")
                        ask = gr.Button("요청 적용", variant="primary")
                        read_view = gr.HTML()
                        gr.Markdown(f"AI 모델: {MODEL.STATUS}" if BRIDGE is not None
                                    else "테스트 데이터에서는 자연어 요청을 계산기로만 맞춰요.")
                with gr.Column(scale=3):
                    with gr.Tab("레시피 비교"):
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("### 기존 레시피")
                                original_view = gr.HTML()
                            with gr.Column():
                                gr.Markdown("### 조정 레시피")
                                adjusted_view = gr.HTML(NO_DATA)
                        taste_view = gr.HTML()
                        trace_view = gr.HTML()
                    with gr.Tab("오미 레이더"):
                        radar = gr.Plot(label="기존·목표·조정 결과")
            inputs = [recipe_id, sweet, salty, umami, sodium_goal, test_data]
            outputs = [original_view, adjusted_view, taste_view, radar]

            def filter_recipes(category):
                choices = recipe_choices(category)
                return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None)

            def preview_recipe(identifier):
                views = recipe_result(identifier, 0, 0, 0, None, False, apply=False)
                return *views, gr.Checkbox(value=False, visible=identifier == TEST_RECIPE_ID), ""

            site.load(preview_recipe, recipe_id, [*outputs, test_data, trace_view], api_visibility="private")
            cuisine.change(filter_recipes, cuisine, recipe_id, api_visibility="private")
            recipe_id.change(preview_recipe, recipe_id, [*outputs, test_data, trace_view], api_visibility="private")
            mode.change(lambda value: (gr.Group(visible=value == "슬라이더"),
                                       gr.Group(visible=value == "자연어")),
                        mode, [slider_controls, natural_controls], api_visibility="private")
            apply.click(recipe_result, inputs, outputs, api_name="adjust_recipe").then(
                lambda: "", None, trace_view, api_visibility="private")
            nl_state = gr.State(None)
            for trigger in (ask.click, request.submit):
                gpu_step = trigger(nl_prepare, [recipe_id, request], [nl_state, read_view, trace_view],
                                   api_visibility="private").then(nl_model_step, nl_state, nl_state, api_visibility="private")
                # GPU 단계가 실패해도(ZeroGPU 사용 한도 등) 계산기로 마무리한다. gradio 6.33에서는 실패 뒤 .then이 돌지 않아
                # 성공과 실패에 각각 건다.
                for finish in (gpu_step.success, gpu_step.failure):
                    finish(nl_finish, nl_state, [*outputs, trace_view, read_view], api_visibility="private")

        if BRIDGE is not None:
            with gr.Tab("LoRA 설명 비교"):
                gr.Markdown("### 같은 레시피를 두 모델은 어떻게 설명할까요?\n"
                            "재료는 LoRA를 켜고 고릅니다. 계산기를 통과한 같은 분량을 주고, 설명할 때만 LoRA 적용 여부를 바꿔요.")
                with gr.Row(equal_height=True):
                    comparison_recipe = gr.Dropdown([(r.name, r.recipe_id) for r in COMPARE_RECIPES.values()],
                                                    value="mfds-818", label="비교할 레시피", scale=3, min_width=235)
                    comparison_prompt = gr.Textbox(value="나트륨을 크게 줄여 줘", label="한 가지 맛 조절 요청",
                                                   max_length=180, scale=4, min_width=245)
                    compare_button = gr.Button("두 설명 생성하기", variant="primary", scale=2)
                comparison_view = gr.HTML("" if MODEL.comparison_ready() else
                                          "<p>비교용 모델이 준비되지 않았어요. 레시피 조정은 계산기로 사용할 수 있어요.</p>")
                comparison_inputs = [comparison_recipe, comparison_prompt]
                compare_button.click(compare_lora, comparison_inputs, comparison_view, api_name="compare_lora",
                                     concurrency_limit=1)
                for field in comparison_inputs:
                    field.change(lambda: "", None, comparison_view, queue=False, api_visibility="private")
                gr.Examples([["mfds-818", "나트륨을 크게 줄여 줘"], ["mfds-445", "조금 덜 달게 해 줘"],
                             ["mfds-859", "나트륨을 크게 줄여 줘"], ["mfds-224", "조금 덜 짜게 해 줘"]],
                            inputs=comparison_inputs, label="다른 요청 예시", cache_examples=False)
                with gr.Accordion("비교 방법과 해석", open=False):
                    gr.Markdown("Qwen3.5-4B에 도구 선택 SFT, 재시도 SFT, GRPO를 순서대로 적용한 모델과 원본을 비교합니다. "
                                "두 답변에는 같은 요청, 최종 분량, 목표 맛의 변화, 각 재료를 따로 바꾼 효과를 줍니다. "
                                "두 답변 모두 지금 생성해요. 표현이 다르더라도 계산 결과는 하나입니다.\n\n"
                                "이전 실험의 블라인드 평가 35쌍에서 자연스러움은 ON 5쌍, OFF 4쌍, 유보 26쌍이었습니다. "
                                "예시 한 쌍만으로 어느 쪽이 더 자연스러운지는 판단하기 어렵습니다.")

        with gr.Tab("실험 평가"):
            with gr.Tab("일반 LLM 감사"):
                gr.DownloadButton("한국어 평가 요청 40개", value=str(ROOT / "examples/evaluation_requests.ko.json"))
                gr.DownloadButton("비교 실험 기록 양식", value=template("comparison_template.csv", AUDIT_FIELDS))
                audit = upload("비교 실험 CSV", ".csv")
                gr.Button("감사 결과 집계").click(safe(audit_report, (NO_DATA, None, None)), audit,
                                             report_outputs(), api_name="audit")
            with gr.Tab("블라인드 평가"):
                case = {"recipe_id": "", "request_id": "", "request": "",
                        "baseline_llm": {"recipe": None, "reasons": []}, "tastefit": {"recipe": None, "reasons": []}}
                blank = to_json({"data_kind": "", "pairs": [case] * 30}).encode()
                gr.DownloadButton("30쌍 입력 JSON 양식", value=export({"blind_pairs_template.json": blank})[0])
                pairs = upload("작성한 30쌍 JSON", ".json")
                seed = gr.Number(label="무작위 배정용 시드", value=42, precision=0)
                bundle = gr.File(label="익명 자료·평가 점수표·관리자용 대응표", file_count="multiple")
                gr.Markdown("평가자에게는 익명 자료와 점수표만 전달하세요. 점수표와 대응표의 배치 ID는 같아야 합니다.")
                gr.Button("블라인드 자료 생성").click(safe(blind_files, None), [pairs, seed], bundle,
                                                 api_name="blind_generate")
                ratings, key = upload("평가 점수 CSV", ".csv"), upload("A/B 대응표 CSV", ".csv")
                gr.Button("평가 점수 집계").click(safe(blind_report, (NO_DATA, None, None)), [ratings, key],
                                                 report_outputs(), api_name="blind_score")
            with gr.Tab("시식 기록"):
                gr.DownloadButton("시식 기록 양식", value=template("tasting_template.csv", TASTING_FIELDS))
                tasting = upload("시식 기록 CSV", ".csv")
                gr.Button("시식 기록 집계").click(safe(tasting_report, (NO_DATA, None, None)), tasting,
                                                 report_outputs(), api_name="tasting")
            with gr.Tab("모델 성능 비교 및 평가"):
                gr.DownloadButton("모델 평가 CSV 양식", value=template("model_benchmark_template.csv", FIELDS))
                benchmark = upload("모델 평가 기록 CSV", ".csv")
                compare = gr.Button("모델 성능 집계")
                benchmark_outputs = report_outputs()
                gr.Markdown("### 지시 이행 검증")
                gr.Markdown("알레르기 규칙 충족은 제공된 자료의 검증 결과이며 실제 섭취 안전을 보장하지 않습니다.")
                rules = upload("지시 규칙 JSON", ".json")
                model_outputs = upload("일반·파인튜닝 LLM 출력 JSON", ".json")
                evidence = upload("검토 근거 JSON (선택)", ".json")
                verify_click = gr.Button("지시 이행 검증 실행")
                instruction_outputs = report_outputs()
            with gr.Tab("실패 사례 분석"):
                gr.Markdown("### 모델 평가 실패")
                gr.Markdown("메모는 결과 CSV를 내려받아 보관하세요.")
                failed_cases = gr.State([])
                selection = gr.Dropdown(label="기록할 실패 사례", choices=[])
                reason = gr.Textbox(label=FAIL_REASON)
                direction = gr.Textbox(label=IMPROVEMENT)
                note = gr.Button("기록 적용")
                failure_view = gr.HTML(NO_DATA)
                failure_download = gr.File(label="실패 사례 CSV", file_count="multiple")
                gr.Markdown("### 지시 이행 위반")
                instruction_failure = gr.HTML(NO_DATA)
                gr.Markdown("### 지시 이행 검증 불가")
                instruction_unknown = gr.HTML(NO_DATA)
            compare.click(
                safe(benchmark_report, (NO_DATA, None, None, [], gr.update(choices=[], value=None), NO_DATA, None)),
                benchmark, [*benchmark_outputs, failed_cases, selection, failure_view, failure_download],
                api_name="benchmark",
            )
            selection.change(
                lambda rows, i: (rows[i][FAIL_REASON], rows[i][IMPROVEMENT]) if i is not None and 0 <= i < len(rows) else ("", ""),
                [failed_cases, selection], [reason, direction], api_visibility="private",
            )
            note.click(failure_note, [failed_cases, selection, reason, direction],
                       [failed_cases, failure_view, failure_download], api_visibility="private")
            verify_click.click(
                safe(verification_report, (NO_DATA, None, None, NO_DATA, NO_DATA)),
                [rules, model_outputs, evidence], [*instruction_outputs, instruction_failure, instruction_unknown],
                api_name="verify_instructions",
            )
        gr.Markdown("조리 참고용입니다. 질환으로 식단을 조절하는 경우 전문가와 상담하세요. "
                    "AI 모델: Qwen3.5-4B를 한식 맛 조절용으로 미세조정한 ToolFT v3.1(GRPO). "
                    "재료의 g과 맛 수치는 언제나 계산기 값입니다.")
    return site


if __name__ == "__main__":
    create_app().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"),
        css=CSS, footer_links=[], max_file_size="10mb", share=False,
        blocked_paths=[str(ROOT / name) for name in (".git", ".venv", ".env", "private_data", "TalkFile_FIVE_TASTE_PLAN.md")],
    )
