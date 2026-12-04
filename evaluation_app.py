"""레시피 조정 화면과 별도로 실행하는 비교 실험 도구입니다."""

from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from adapters import read_json, to_json
from evaluation import AUDIT_FIELDS, DATA_LABELS, KEY_FIELDS, RATING_FIELDS, TASTING_FIELDS
from evaluation import blind_materials, blind_summary, csv_bytes, data_kind, read_csv
from evaluation import sodium_audit, tasting_summary


REQUEST_FILE = Path(__file__).parent / "examples" / "evaluation_requests.ko.json"


def download_csv(label, filename, fields, rows=()):
    st.download_button(label, csv_bytes(rows, fields), filename, mime="text/csv")


def show_rows(rows, filename):
    if not rows:
        st.info("집계할 수 있는 기록이 아직 없습니다.")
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
            display = "—" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)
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

audit_tab, blind_tab, tasting_tab = st.tabs(["일반 LLM 감사", "블라인드 평가", "시식 기록"])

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
            materials, key, blank_ratings = blind_materials(read_json(pair_file.getvalue().decode("utf-8-sig")), seed)
            st.info(DATA_LABELS[data_kind(key)])
            st.download_button("익명 평가 자료 다운로드", materials, "blind_materials.md", mime="text/markdown")
            download_csv("평가 점수표 다운로드", "blind_ratings.csv", RATING_FIELDS, blank_ratings)
            download_csv("관리자용 A/B 대응표 다운로드", "blind_key.csv", KEY_FIELDS, key)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            st.error(f"평가 자료를 만들 수 없어요. {error}")

    st.subheader("평가 점수 집계")
    st.caption("평가 항목마다 A와 B 점수가 모두 있는 기록만 집계합니다. 점수 범위는 1에서 5입니다.")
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
