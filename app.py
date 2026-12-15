import os
from collections import Counter
from dataclasses import replace
from html import escape
from pathlib import Path

import streamlit as st

from contracts import Axis, RecipeDraft, TargetSpec, TasteVector, format_grams
from demo_data import ADDITIONS_BY_RECIPE, MASTER, RECIPES_BY_CUISINE, SUBSTITUTIONS
from demo_data import demo_change_summary, demo_contributions, demo_taste
from optimizer import NoFeasibleLowSodiumRecipe, NoFeasibleRecipe, SodiumDataUnavailable, rebalance
from radar import LABELS, REFERENCE_AXES, radar_chart, target_ratios
from sodium import meets_sodium_cap, sodium_cap_for_reduction, sodium_comparison
from sodium_test_data import TEST_RECIPE_ID, with_test_sodium

# 팀원 계산기 연결: tastefit_bridge.py와 tastefit_bundle.json이 이 폴더에 있으면 실제 자료를 쓰고, 없으면 모의 자료를 쓴다.
# 환경 변수 TASTEFIT_DATA=demo를 주면 파일이 있어도 모의 자료를 쓴다.
BUNDLE_PATH = Path(__file__).with_name("tastefit_bundle.json")
USE_BRIDGE = BUNDLE_PATH.exists() and os.environ.get("TASTEFIT_DATA") != "demo"
try:
    from tastefit_bridge import Bridge
    BRIDGE = Bridge.load(str(BUNDLE_PATH)) if USE_BRIDGE else None
except ImportError:
    BRIDGE = None
if BRIDGE:
    MASTER = BRIDGE.master()
    RECIPES_BY_CUISINE = {"한식(밥)": BRIDGE.recipes(demo=True)}
    SUBSTITUTIONS = BRIDGE.substitutions
    taste_of, contributions_of = BRIDGE.taste_vector, BRIDGE.contributions
    DATA_NOTE = "식약처 레시피와 국가표준식품성분표로 계산한 값이에요. 맛의 세기가 아니라 성분 농도예요."
else:
    taste_of, contributions_of = demo_taste, demo_contributions
    DATA_NOTE = "테스트 데이터 · 레시피, 맛 수치와 염도는 시연용이에요."


def additions_for(recipe: RecipeDraft, target: TargetSpec) -> dict[str, float]:
    return BRIDGE.additions_for(recipe, target) if BRIDGE else ADDITIONS_BY_RECIPE.get(recipe.recipe_id, {})


def apply_target(recipe: RecipeDraft, target: TargetSpec, calculator=None):
    """목표를 적용합니다. 연결 모듈이 있으면 LLM이 바꿀 재료를 고르고 최적화기가 양을 정합니다(LLM이 없으면 계산기만).
    연결 모듈이 없으면 최적화기 예외(NoFeasibleRecipe 등)를 그대로 올려 부르는 쪽이 안내 문구를 고르게 합니다."""
    if not BRIDGE:
        return rebalance(recipe, target, MASTER, calculator or taste_of, SUBSTITUTIONS,
                         additions_for(recipe, target), contributions_of)
    with st.spinner("LLM이 바꿀 재료를 고르고 계산기가 양을 정해 검사하는 중이에요…" if BRIDGE.llm else "계산하는 중이에요…"):
        result, info = BRIDGE.solve(recipe, target, rebalance)
        writeup = BRIDGE.write_recipe(recipe, result) if result else None
    issues = BRIDGE.check_recipe(writeup, result) if writeup else ()
    st.session_state.setdefault("recipe_notes", {})[recipe.recipe_id] = {"info": info, "writeup": writeup, "issues": issues}
    return result


def saved_note(recipe: RecipeDraft, result) -> dict | None:
    """apply_target이 저장한 글과 설명. 없으면(이전 실행의 결과 등) 지금 만듭니다."""
    if not BRIDGE or result is None:
        return None
    note = st.session_state.setdefault("recipe_notes", {}).get(recipe.recipe_id)
    if note is None or note["writeup"] is None:
        writeup = BRIDGE.write_recipe(recipe, result)
        note = {"info": None, "writeup": writeup, "issues": BRIDGE.check_recipe(writeup, result)}
        st.session_state["recipe_notes"][recipe.recipe_id] = note
    return note


def change_summary(recipe: RecipeDraft, result) -> tuple[str, ...]:
    note = saved_note(recipe, result)
    if not note:
        return demo_change_summary(recipe, result)
    return note["writeup"].reasons + tuple(f"확인 필요: {issue}" for issue in note["issues"])


def llm_note(recipe: RecipeDraft, result) -> str | None:
    """LLM이 고른 재료와 이유, 또는 계산기 답으로 바꾼 까닭을 한 줄로 알려 줍니다."""
    note = saved_note(recipe, result)
    info = note["info"] if note else None
    if not info or not info["llm"]:
        return None
    if not info["picked"]:
        return "LLM이 재료를 고르지 못해 계산기만으로 양을 정했어요."
    picked = ", ".join(info["picked"])
    tries = len(info.get("tries") or [])
    if info["path"] == "llm":
        note = f"LLM이 고른 재료: {picked}" + (f" · {info['reason']}" if info["reason"] else "")
        return note + (f" (계산기 결과를 받아 {tries}번 골랐고, 그중 검사에서 가장 나은 답이에요)" if tries > 1 else "")
    return f"LLM이 {tries}번 골랐지만({picked}) 검사에서 더 어긋나서, 마지막 수단으로 계산기만으로 정한 답을 썼어요."


CUISINE_OPTIONS = ("전체", *RECIPES_BY_CUISINE) if BRIDGE else ("전체", "한식", "중식", "일식", "동남아식", "양식")


def recipe_card(recipe: RecipeDraft, other: RecipeDraft | None, heading: str) -> None:
    st.caption(heading)
    st.html(f"<h4>{escape(recipe.name)}</h4>")
    other_amounts = {item.name: format_grams(item.grams) for item in other.ingredients} if other else {}
    rows = []
    for item in recipe.ingredients:
        amount = format_grams(item.grams)
        changed = other is not None and other_amounts.get(item.name) != amount
        name, amount = escape(item.name), escape(amount)
        if changed:
            name = f"<mark>{name}</mark>"
        rows.append(f'<div class="ingredient"><span>{name}</span><span>{amount}</span></div>')
    st.html("".join(rows))
    if recipe.steps:
        with st.expander("조리 순서"):
            for index, step in enumerate(recipe.steps, start=1):
                st.write(f"{index}. {step}")


def format_taste(value: float | None, digits: int = 2, unit: str = "") -> str:
    return "데이터 없음" if value is None else f"{value:.{digits}f}{unit}"


def show_sodium(original, adjusted, goal, cap, error, using_test_data):
    before, after, reduction, ratio, _ = sodium_comparison(
        original.sodium_mg_per_100g, adjusted.sodium_mg_per_100g if adjusted else None,
    )
    st.markdown("#### 나트륨 비교")
    st.caption("100 g당 나트륨을 비교합니다. 짠맛 점수와 나트륨은 별도 지표입니다.")
    if using_test_data:
        st.info("테스트 데이터 · 아래 나트륨 수치는 기능 검증용이며 실제 영양 정보가 아니에요.")
    columns = st.columns(2)
    for index, (label, value, unit) in enumerate((
        ("기존 나트륨", before, " mg"), ("조정 후 나트륨", after, " mg"),
        ("나트륨 감소량", reduction, " mg"), ("나트륨 감소율", ratio, "%"),
    )):
        columns[index % 2].metric(label, format_taste(value, 1, unit))
    if goal is not None:
        st.write(f"나트륨 {goal:g}% 감소 목표")
        if cap is not None:
            st.caption(f"적용한 나트륨 상한: {cap:.2f} mg/100 g")
        if error:
            st.warning(error)
        elif cap is not None and meets_sodium_cap(after, cap):
            st.success("저나트륨 목표를 달성했어요.")


def calculate_taste(recipe: RecipeDraft, using_test_data: bool) -> TasteVector:
    taste = taste_of(recipe)
    return with_test_sodium(recipe, taste) if using_test_data else taste


def show_substitutions(original, result):
    if not result.substitutions:
        return
    before = {item.name: item.grams for item in original.ingredients}
    after = {item.name: item.grams for item in result.ingredients}
    st.markdown("##### 재료 대체 근거")
    for old, new in result.substitutions:
        st.text(f"{old} ({format_grams(before[old])}) → {new} ({format_grams(after[new])})")
        reason = (result.substitution_reasons or {}).get(old)
        st.text(reason or "대체 이유 데이터 없음 · 목표 맛 오차와 중량 제약으로 후보를 비교했어요.")


def show_comparison(original: TasteVector, target: TargetSpec | None, adjusted: TasteVector | None) -> None:
    original = original.normalized()
    adjusted = adjusted.normalized() if adjusted else None
    chart_column, values_column = st.columns([1.55, 1], vertical_alignment="center")
    with chart_column:
        st.plotly_chart(
            radar_chart(original, target, adjusted),
            width="stretch", config={"displayModeBar": False},
        )
    with values_column:
        st.markdown("#### 맛 수치")
        ratios = target_ratios(original, target) if target else {}
        rows = []
        for axis, label in LABELS.items():
            cells = (
                f"{label} · 참고" if axis in REFERENCE_AXES else label,
                format_taste(original.ratios[axis]),
                format_taste(ratios[axis]) if axis in ratios else "—",
                format_taste(adjusted.ratios[axis]) if adjusted else "—",
            )
            rows.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
        st.html(
            '<table class="taste-values"><thead><tr><th scope="col">맛</th>'
            '<th scope="col">기존</th><th scope="col">목표</th><th scope="col">조정 결과</th>'
            '</tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
        )
        prefix = "" if BRIDGE else "모의 "
        st.caption(f"{prefix}기준선 1.0" + (" = 시연 레시피 10개의 중앙값" if BRIDGE else "")
                   + " · 같은 레시피의 조정 전후를 비교해요. 신맛과 쓴맛은 참고 지표예요.")
        if adjusted:
            st.caption(
                f"{prefix}염도 {format_taste(original.salinity_pct, unit='%')} → "
                f"{format_taste(adjusted.salinity_pct, unit='%')} · "
                f"{prefix}당류 {format_taste(original.sugars_g_per_100g, 1, ' g/100 g')} → "
                f"{format_taste(adjusted.sugars_g_per_100g, 1, ' g/100 g')}"
            )


st.set_page_config(page_title="TasteFit AI | 레시피 조정", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width: 1280px; padding-top: 4rem;}
.hero {background: #123D30; color: #ECFBF1; border-radius: 24px;
       padding: clamp(1.35rem, 4vw, 3rem); margin-bottom: 1rem;}
.hero p {color: #D0E8DC; margin: 0;}
.hero .brand {color: #A6E3C3; font-weight: 700;}
.hero h1 {color: #FFFFFF; font-size: clamp(1.7rem, 4vw, 2.8rem); padding: .4rem 0 .7rem;}
.ingredient {display: flex; justify-content: space-between; gap: 1rem;
             padding: .55rem .1rem; border-bottom: 1px solid #DFEAE4;}
.ingredient mark {background: #DBF2E3; color: #07563E; padding: .15rem .35rem;
                  border-radius: .35rem; font-weight: 650;}
.taste-values {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
.taste-values th, .taste-values td {text-align: left; padding: .45rem .3rem;
                                   border-bottom: 1px solid #DFEAE4;}
.taste-values th {background: #EDF4F0; color: #152B25;}
</style>
<section class="hero">
  <p class="brand">TasteFit AI</p>
  <h1>내 입맛에 맞추는 레시피</h1>
  <p>원하는 맛의 변화를 설정하고 재료와 다섯 가지 맛을 비교해 보세요.</p>
</section>
""")
st.info(DATA_NOTE)

settings, results = st.columns([1, 2.25], gap="large")
with settings, st.container(border=True):
    st.subheader("레시피와 목표 설정")
    cuisine = st.selectbox("요리 스타일", CUISINE_OPTIONS)
    entries = [
        recipe
        for category, category_recipes in RECIPES_BY_CUISINE.items()
        if cuisine == "전체" or category == cuisine
        for recipe in category_recipes
    ]
    if not entries:
        st.info("이 요리 스타일에 등록된 레시피가 없어요.")
        st.stop()
    recipes = {recipe.recipe_id: recipe for recipe in entries}
    if "" in recipes or len(recipes) != len(entries):
        st.error("레시피 ID가 비어 있거나 중복되어 목록을 표시할 수 없어요.")
        st.stop()
    name_counts = Counter(recipe.name for recipe in entries)
    recipe_labels = {
        identifier: f"{recipe.name} ({identifier})" if name_counts[recipe.name] > 1 else recipe.name
        for identifier, recipe in recipes.items()
    }
    original = recipes[st.selectbox("기존 레시피", list(recipes), format_func=recipe_labels.__getitem__)]
    saved = st.session_state.setdefault("recipe_results", {})
    sodium_goals = st.session_state.setdefault("sodium_goals", {})
    sodium_context = st.session_state.setdefault("sodium_context", {})
    using_test_data, sodium_error = sodium_context.get(original.recipe_id, (False, None))
    applied_target, applied_result = saved.get(original.recipe_id, (None, None))
    mode = st.radio("목표 입력 방식", ["슬라이더", "자연어"], horizontal=True)
    if mode == "슬라이더":
        with st.form("target"):
            st.caption("기존 레시피를 0%로 두고 맛의 변화량을 설정해요.")
            changes = {}
            for axis, label in LABELS.items():
                reference = axis in REFERENCE_AXES
                if applied_target is None:
                    default = {Axis.SALTY: -20, Axis.UMAMI: 20}.get(axis, 0)
                else:
                    default = round(applied_target.changes.get(axis, 0) * 100)
                percent = st.slider(
                    f"{label} · 참고" if reference else label,
                    -50, 50, default, step=5, format="%d%%", disabled=reference,
                    key=f"axis_{axis.value}_{original.recipe_id}",
                )
                if not reference and percent:
                    changes[axis] = percent / 100
            sodium_goal = st.number_input(
                "나트륨 감소 목표 (%)", min_value=0.0, max_value=100.0,
                value=sodium_goals.get(original.recipe_id),
                step=1.0, key=f"sodium_{original.recipe_id}", placeholder="선택 입력",
                help="기존 레시피의 나트륨을 기준으로 상한을 계산하고, 상한을 지킨 후보끼리 맛을 비교합니다.",
            )
            test_selected = original.recipe_id == TEST_RECIPE_ID and st.checkbox(
                "나트륨 테스트 데이터 사용", value=using_test_data, key="shrimp_sodium_test_data",
                help="새우볶음밥의 기능 검증용 임의 수치입니다.",
            )
            if st.form_submit_button("목표 맛 적용", type="primary", width="stretch"):
                sodium_goals[original.recipe_id] = sodium_goal
                using_test_data, sodium_error = test_selected, None
                def calculator(recipe):
                    return calculate_taste(recipe, using_test_data)

                before = calculator(original).normalized().sodium_mg_per_100g
                cap = sodium_cap_for_reduction(before, sodium_goal)
                applied_target = TargetSpec(changes, max_sodium_mg_per_100g=cap)
                try:
                    if sodium_goal is not None and cap is None:
                        raise SodiumDataUnavailable("기존 레시피에 신뢰할 수 있는 나트륨 데이터가 없어 목표를 확인할 수 없어요.")
                    applied_result = apply_target(original, applied_target, calculator)
                except (SodiumDataUnavailable, NoFeasibleLowSodiumRecipe) as error:
                    sodium_error = str(error)
                    applied_result = None
                except NoFeasibleRecipe:
                    applied_result = None
                if applied_result is None and sodium_goal is not None and not sodium_error:
                    sodium_error = "현재 재료 제약에서 저나트륨 조건을 만족하는 조합을 찾지 못했어요."
                saved[original.recipe_id] = (applied_target, applied_result)
                sodium_context[original.recipe_id] = (using_test_data, sodium_error)
        if applied_target is not None and applied_result is None and not sodium_error:
            st.warning("현재 제약을 만족하는 재료 조합을 찾지 못했어요.")
    elif BRIDGE:
        with st.form("request"):
            request = st.text_area("원하는 맛", placeholder="예: 조금 덜 짜고 감칠맛이 풍부하게", max_chars=500)
            if st.form_submit_button("목표 맛 적용", type="primary", width="stretch"):
                try:
                    applied_target = BRIDGE.parse_request(request, original)
                except ValueError as error:
                    st.warning(str(error))
                else:
                    applied_result = apply_target(original, applied_target)
                    saved[original.recipe_id] = (applied_target, applied_result)
        if applied_target is not None:
            st.caption("읽은 목표: " + (", ".join(f"{LABELS[axis]} {change:+.0%}" for axis, change in applied_target.changes.items())
                                        or "바꿀 맛 없음"))
        if applied_target is not None and applied_result is None:
            st.warning("현재 제약을 만족하는 재료 조합을 찾지 못했어요.")
    else:
        st.text_area("원하는 맛", placeholder="예: 조금 덜 짜고 감칠맛이 풍부하게", max_chars=500)
        st.caption("자연어 입력은 LLM 연결 후 목표 맛으로 변환돼요.")

target, adjusted = (applied_target, applied_result) if mode == "슬라이더" or BRIDGE else (None, None)
adjusted_recipe = (saved_note(original, adjusted)["writeup"].recipe if BRIDGE else
                   replace(original, ingredients=adjusted.ingredients, steps=())) if adjusted else None
original_taste = calculate_taste(original, using_test_data if target is not None else False)

with results:
    original_tab, comparison_tab = st.tabs(["레시피 비교", "오미 레이더"])
    with original_tab:
        if adjusted:
            st.caption("강조 표시된 재료는 기존 레시피와 달라진 항목이에요.")
        before, after = st.columns(2)
        with before, st.container(border=True):
            recipe_card(original, adjusted_recipe, "기존 레시피")
        with after, st.container(border=True):
            if adjusted_recipe:
                recipe_card(adjusted_recipe, original, "조정 레시피 · 계산" if BRIDGE else "조정 레시피 · 모의 계산")
            else:
                st.write("목표 맛을 적용하면 조정한 재료와 양이 표시돼요.")
        if adjusted:
            with st.container(border=True):
                st.markdown("#### 재료 변경 내역")
                if note_line := llm_note(original, adjusted):
                    st.caption(note_line)
                for description in change_summary(original, adjusted) or ("변경된 재료가 없어요.",):
                    st.write(description)
                show_substitutions(original, adjusted)
                if adjusted.unmet_axes:
                    labels = ", ".join(LABELS[axis] for axis in adjusted.unmet_axes)
                    st.warning(f"목표에 미치지 못한 맛: {labels}")
                if adjusted.unavailable_axes:
                    labels = ", ".join(LABELS[axis] for axis in adjusted.unavailable_axes)
                    st.warning(f"맛 자료가 없어 평가할 수 없는 항목: {labels}")
        with st.container(border=True):
            show_sodium(original_taste, adjusted.taste if adjusted else None,
                        sodium_goals.get(original.recipe_id) if target is not None else None,
                        target.max_sodium_mg_per_100g if target is not None else None,
                        sodium_error, using_test_data if target is not None else False)
    with comparison_tab, st.container(border=True):
        st.markdown("#### 다섯 가지 맛 비교")
        show_comparison(original_taste, target, adjusted.taste if adjusted else None)

st.caption("조리 참고용입니다. 질환으로 식단을 조절하는 경우 전문가와 상담하세요.")
