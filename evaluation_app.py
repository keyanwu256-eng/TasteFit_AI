"""레시피 조정 화면과 별도로 실행하는 비교 실험 도구입니다."""

from hashlib import sha256
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from adapters import read_json, to_json
from benchmark import CONDITIONS, FAIL_REASON, FIELDS, IMPROVEMENT, benchmark_cases, benchmark_summary
from evaluation import AUDIT_FIELDS, DATA_LABELS, KEY_FIELDS, RATING_FIELDS, TASTING_FIELDS
from evaluation import blind_materials, blind_summary, csv_bytes, data_kind, read_csv
from evaluation import sodium_audit, tasting_summary
from verification import Status
from verification_import import RULE_LABELS, run_verification_import


REQUEST_FILE = Path(__file__).parent / "examples" / "evaluation_requests.ko.json"


def download_csv(label, filename, fields, rows=()):
    st.download_button(label, csv_bytes(rows, fields), filename, mime="text/csv")


def show_rows(rows, filename):
    if not rows:
        st.info("데이터 없음 · 집계할 수 있는 기록이 아직 없어요.")
        return
    st.info(DATA_LABELS[data_kind(rows)])
    fields = tuple(rows[0])
    headings = "".join(f'<th scope="col">{escape(field)}</th>' for field in fields if field != "data_kind")
    data = []
    for row in rows:
        values = []
        for field in fields:
            if field == "data_kind":
                continue
            value = row[field]
            if isinstance(value, bool):
                display = "예" if value else "아니요"
            else:
                display = "데이터 없음" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)
            values.append(f"<td>{escape(display)}</td>")
        data.append("<tr>" + "".join(values) + "</tr>")
    st.html('<div style="overflow-x:auto"><table><thead><tr>' + headings
            + "</tr></thead><tbody>" + "".join(data) + "</tbody></table></div>")
    download_csv("집계 CSV 다운로드", filename, fields, rows)


def plot_summary(rows, category, traces, y_title=None):
    chart = go.Figure()
    for label in traces:
        chart.add_bar(name=label, x=[row[category] for row in rows], y=[row[label] for row in rows])
    chart.update_layout(barmode="group", yaxis_title=y_title)
    st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})


def show_verification_report(report, details):
    st.caption(
        f'두 모델 기록이 제출된 쌍: {report["submitted_pairs"]}개 · '
        f'유효 비교 쌍: {report["comparable_pairs"]}개'
    )
    rows, charts = [], {}
    for condition, model in report["models"].items():
        scopes = [
            ("전체 요청", "지시 이행", model["all_requests"]),
            ("유효 비교 쌍", "지시 이행", model["paired_requests"]),
            *(("규칙 유형", RULE_LABELS[kind], rates) for kind, rates in model["by_rule_type"].items()),
        ]
        for scope, label, rates in scopes:
            rows.append({
                "data_kind": report["data_kind"], "자료 세트 ID": report["dataset_id"],
                "규칙 버전": report["rule_version"], "평가 범위": scope, "항목": label,
                "조건": CONDITIONS[condition], "충족": rates["passed"], "미충족": rates["failed"],
                "검증 불가": rates["unverifiable"], "평가 가능 수": rates["evaluated"],
                "전체 수": rates["total"], "지시 이행률 또는 규칙 통과율 (%)": rates["adherence_pct"],
                "검증 가능 비율 (%)": rates["coverage_pct"],
            })
            chart_label = label if scope == "규칙 유형" else f"{scope} 이행률"
            charts.setdefault(chart_label, {})[CONDITIONS[condition]] = rates["adherence_pct"]
            if scope == "전체 요청":
                charts.setdefault("전체 요청 검증 가능 비율", {})[CONDITIONS[condition]] = rates["coverage_pct"]
    show_rows(rows, "instruction_verification_summary.csv")
    plotted = [
        {"지표": label, **values} for label, values in charts.items()
        if any(value is not None for value in values.values())
    ]
    if plotted:
        plot_summary(plotted, "지표", tuple(CONDITIONS.values()), "%")
    with st.expander("요청별 검증 결과"):
        show_rows(details, "instruction_verification_details.csv")


def blind_template():
    return {
        "data_kind": "",
        "notice": "빈 입력 양식입니다. 30쌍의 레시피와 설명을 입력하고 자료 유형을 지정하세요.",
        "pairs": [
            {"recipe_id": "", "request_id": "", "request": "",
             "baseline_llm": {"recipe": None, "reasons": []}, "tastefit": {"recipe": None, "reasons": []}}
            for _ in range(30)
        ],
    }


st.set_page_config(page_title="TasteFit AI | 비교 실험", layout="wide")
st.title("TasteFit AI 비교 실험")
st.caption("결과를 입력하면 기술 통계를 집계합니다. 모의 자료와 실제 기록은 파일별로 구분해 주세요.")

audit_tab, blind_tab, tasting_tab, benchmark_tab, failure_tab = st.tabs([
    "일반 LLM 감사", "블라인드 평가", "시식 기록", "모델 성능 비교 및 평가", "실패 사례 분석",
])

with audit_tab:
    st.subheader("평가 요청과 나트륨 기록")
    st.caption("두 조건의 나트륨은 같은 계산기와 같은 1인분 기준으로 입력해 주세요.")
    st.download_button("한국어 평가 요청 40개", REQUEST_FILE.read_bytes(), REQUEST_FILE.name, mime="application/json")
    download_csv("비교 실험 기록 양식", "comparison_template.csv", AUDIT_FIELDS)
    audit_file = st.file_uploader("비교 실험 CSV", type="csv", key="audit_csv")
    if audit_file:
        try:
            rows = sodium_audit(read_csv(audit_file.getvalue(), AUDIT_FIELDS))
            show_rows(rows, "sodium_summary.csv")
            if rows:
                rows = [dict(row, 항목=f'{row["조건"]} · {row["모델"]}') for row in rows]
                plot_summary(rows, "항목", ("나트륨 미감소율 (%)",), "%")
                plot_summary(rows, "항목", ("평균 절대 오차 (%p)",), "%p")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            st.error(f"기록을 읽을 수 없어요. {error}")

with blind_tab:
    st.subheader("30쌍 익명 평가 자료")
    st.caption("평가자에게는 익명 자료와 점수표만 제공하고, A/B 대응표는 별도로 보관하세요.")
    st.download_button("30쌍 입력 JSON 양식", to_json(blind_template()), "blind_pairs_template.json",
                       mime="application/json")
    pair_file = st.file_uploader("작성한 30쌍 JSON", type="json", key="pair_json")
    seed = st.number_input("무작위 배정용 시드", value=42, step=1, format="%d")
    if pair_file:
        try:
            content = pair_file.getvalue()
            signature = (sha256(content).hexdigest(), seed)
            batch = st.session_state.get("blind_generation")
            if batch is None or batch[0] != signature:
                batch = (signature, blind_materials(read_json(content.decode("utf-8-sig")), seed))
                st.session_state.blind_generation = batch
            materials, key, blank_ratings = batch[1]
            st.info(DATA_LABELS[data_kind(key)])
            st.caption(f'블라인드 배치 ID: {key[0]["blind_batch_id"]}')
            st.download_button("익명 평가 자료 다운로드", materials, "blind_materials.md", mime="text/markdown")
            download_csv("평가 점수표 다운로드", "blind_ratings.csv", RATING_FIELDS, blank_ratings)
            download_csv("관리자용 A/B 대응표 다운로드", "blind_key.csv", KEY_FIELDS, key)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            st.session_state.pop("blind_generation", None)
            st.error(f"평가 자료를 만들 수 없어요. {error}")
    else:
        st.session_state.pop("blind_generation", None)

    st.subheader("평가 점수 집계")
    st.caption("같은 배치에서 내려받은 점수표와 대응표를 사용하세요. 항목별로 A와 B 점수가 모두 있는 기록만 집계합니다.")
    rating_file = st.file_uploader("평가 점수 CSV", type="csv", key="ratings_csv")
    key_file = st.file_uploader("A/B 대응표 CSV", type="csv", key="key_csv")
    if rating_file and key_file:
        try:
            rows = blind_summary(read_csv(rating_file.getvalue(), RATING_FIELDS), read_csv(key_file.getvalue(), KEY_FIELDS))
            show_rows(rows, "blind_summary.csv")
            if rows:
                plot_summary(rows, "평가 항목", ("TasteFit AI 평균", "일반 LLM 평균"), "평균 점수")
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            st.error(f"평가 기록을 집계할 수 없어요. {error}")

with tasting_tab:
    st.subheader("시식 및 측정 기록")
    download_csv("시식 기록 양식", "tasting_template.csv", TASTING_FIELDS)
    tasting_file = st.file_uploader("시식 기록 CSV", type="csv", key="tasting_csv")
    if tasting_file:
        try:
            rows = tasting_summary(read_csv(tasting_file.getvalue(), TASTING_FIELDS))
            show_rows(rows, "tasting_summary.csv")
            for row in rows:
                plot_summary([row], "측정 항목", ("기존 평균", "조정 평균"), row["측정 항목"])
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            st.error(f"시식 기록을 집계할 수 없어요. {error}")

benchmark_rows, cases, file_id = [], [], ""
verification_details = []
with benchmark_tab:
    st.subheader("모델 성능 비교 및 평가")
    st.caption("같은 레시피와 요청에서 일반 LLM과 파인튜닝 LLM을 비교합니다. 참조 나트륨은 동일한 계산기와 1인분 기준으로 입력해 주세요.")
    download_csv("모델 평가 CSV 양식", "model_benchmark_template.csv", FIELDS)
    benchmark_file = st.file_uploader("모델 평가 기록 CSV", type="csv", key="benchmark_csv")
    if benchmark_file is not None:
        try:
            content = benchmark_file.getvalue()
            file_id = sha256(content).hexdigest()
            benchmark_rows = read_csv(content, FIELDS)
            cases = benchmark_cases(benchmark_rows)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            st.error(f"모델 평가 기록을 읽을 수 없어요. {error}")
    summary = benchmark_summary(cases)
    show_rows(summary, "model_benchmark_summary.csv")
    if summary:
        st.caption("지표별로 두 모델 모두 평가할 수 있는 쌍만 집계합니다. 합의된 기준과 평가 기록이 없으면 수치를 표시하지 않아요.")
        conditions = tuple(CONDITIONS.values())
        for unit, title in (("(mg)", "mg/인분"), ("(%)", "%")):
            available = [row for row in summary if row["지표"].endswith(unit) and row["비교 쌍 수"]]
            if available:
                plot_summary(available, "지표", conditions, title)
    if cases:
        with st.expander("요청별 결과와 모델 출력"):
            show_rows(cases, "model_benchmark_cases.csv")
            pairs = list(dict.fromkeys((case["레시피 ID"], case["요청 ID"]) for case in cases))
            selected_pair = st.selectbox("비교할 레시피와 요청", pairs,
                                         format_func=lambda pair: f"{pair[0]} · {pair[1]}")
            for column, (condition, label) in zip(st.columns(2), CONDITIONS.items()):
                with column:
                    st.markdown(f"##### {label}")
                    record = next((row for row in benchmark_rows
                                   if (row["recipe_id"].strip(), row["request_id"].strip(), row["condition"])
                                   == (*selected_pair, condition)), None)
                    raw = record["recipe_draft_json"].strip() if record else ""
                    if raw:
                        st.code(raw, language="json")
                    else:
                        st.info("모델 출력 데이터 없음")

    st.subheader("지시 이행 검증")
    st.caption("기존 모델 평가 CSV와 별도로 같은 레시피·요청·규칙 버전의 지시와 최종 레시피를 연결합니다.")
    st.caption("알레르기 규칙의 충족은 제공된 자료에 대한 검증 결과이며 실제 섭취 안전을 보장하지 않습니다.")
    rule_file = st.file_uploader("지시 규칙 JSON", type="json", key="verification_rules")
    output_file = st.file_uploader("일반·파인튜닝 LLM 출력 JSON", type="json", key="verification_outputs")
    evidence_file = st.file_uploader("검토 근거 JSON (선택)", type="json", key="verification_evidence")
    if rule_file is None or output_file is None:
        st.info("데이터 없음 · 지시 규칙과 두 조건의 모델 출력 기록을 올려 주세요.")
    else:
        try:
            rules = read_json(rule_file.getvalue().decode("utf-8-sig"))
            outputs = read_json(output_file.getvalue().decode("utf-8-sig"))
            evidence = read_json(evidence_file.getvalue().decode("utf-8-sig")) if evidence_file else None
            if evidence_file is not None and not isinstance(evidence, dict):
                raise ValueError("검토 근거 파일은 JSON 객체여야 합니다.")
            report, verification_details = run_verification_import(rules, outputs, evidence)
            if evidence_file is None:
                st.info("검토 근거 데이터 없음 · 근거가 필요한 항목은 검증 불가로 표시합니다.")
            show_verification_report(report, verification_details)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
            st.error(f"지시 이행 검증 기록을 읽을 수 없어요. {error}")

with failure_tab:
    st.subheader("실패 사례 분석")
    st.caption("모델 성능 비교 탭에 올린 기록을 사용합니다. 평가에 필요한 데이터가 빠진 경우 실패로 집계하지 않아요.")
    failures = [case for case in cases if case["실패 유형"]]
    if not cases:
        st.info("데이터 없음 · 모델 평가 기록을 올리면 실패 사례를 볼 수 있어요.")
    elif not failures:
        st.info("입력된 평가 기준에서 확인된 실패 사례가 없어요.")
    else:
        st.info(DATA_LABELS[data_kind(failures)])
        annotations = st.session_state.setdefault("failure_notes", {})
        row_index = st.selectbox(
            "기록할 실패 사례", range(len(failures)), key=f"failure_case_{file_id}",
            format_func=lambda i: (f'{failures[i]["레시피 ID"]} · {failures[i]["요청 ID"]} · '
                                   f'{failures[i]["조건"]} · {failures[i]["실패 유형"]}'),
        )
        selected = failures[row_index]
        with st.form(f"failure_note_{file_id}_{row_index}"):
            previous_reason, previous_direction = annotations.get(
                (file_id, row_index), (selected[FAIL_REASON], selected[IMPROVEMENT]),
            )
            reason = st.text_area(FAIL_REASON, value=previous_reason)
            direction = st.text_area(IMPROVEMENT, value=previous_direction)
            if st.form_submit_button("기록 적용"):
                annotations[file_id, row_index] = (reason, direction)
        for i, case in enumerate(failures):
            if (file_id, i) in annotations:
                case[FAIL_REASON], case[IMPROVEMENT] = annotations[file_id, i]
        show_rows(failures, "model_failure_cases.csv")
        st.caption("기록은 이 세션에 유지됩니다. 보관하려면 집계 CSV를 내려받으세요.")
    if verification_details:
        st.subheader("지시 이행 위반")
        show_rows([row for row in verification_details if row["규칙 결과"] == Status.FAIL.value],
                  "instruction_verification_failures.csv")
        st.subheader("지시 이행 검증 불가")
        st.caption("근거가 부족한 항목은 위반 건수에 포함하지 않습니다.")
        show_rows([row for row in verification_details
                   if row["규칙 결과"] == Status.UNKNOWN.value and row["코드"] != "output_invalid"],
                  "instruction_verification_unverifiable.csv")
