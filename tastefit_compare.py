"""실험 07의 동일 입력 비교. 모델이 쓴 문장과 계산기가 확정한 값은 분리한다."""
from html import escape
from math import isfinite
import time

import tastefit_model as model
import tastefit_toolft as tool
from contracts import format_grams

SYSTEM = ("한국어로 대화하는 요리 도우미입니다. 사용자의 요청에 1~3문장으로 자연스럽고 구체적으로 답하세요. "
          "표, JSON, 코드, 내부 도구 호출은 출력하지 마세요. 주어진 레시피와 조건을 지키세요. "
          "정보가 꼭 필요한 경우에는 확인 질문을 하고, 조건이 충돌하면 그 이유와 완화할 조건을 설명하세요. "
          "측정하지 않은 맛이나 안전성은 단정하지 마세요.\n"
          "재료별 최종 분량은 이미 계산기로 검증되어 화면에 표시됩니다. 변경한 재료를 빠짐없이 언급하고 "
          "어떤 목적으로 바꾸는지 설명하세요. 숫자를 쓴다면 주어진 사실 그대로 쓰세요. "
          "계산 결과와 사용자 말을 넘어선 내용은 지어내지 마세요.")


def explain_prompt(case, facts):
    """실험 07과 같은 메시지. 도구 선택과 채점은 한 번만 하고 설명할 때의 가중치만 바꾼다."""
    changes = [f"{x['name']} {x['g0']:.2f}g → {x['g1']:.2f}g" for x in facts["changes"]]
    lines = [case["title"], "사용자 요청 " + case["request"], "바뀐 분량 " + ", ".join(changes),
             f"계산상 {tool.KO[case['taste']]} 변화 {facts['grade']['d_req']:+.1%}"]
    for unit in facts["singles"]:
        effects = [f"{tool.KO[t]} {d:+.1%}" for t, d in unit["effect"].items() if d is not None and abs(d) >= .005]
        lines.append(" / ".join(unit["names"]) + " 변경만 따로 적용한 효과 " + (", ".join(effects) or "미미함"))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


@model.comparison_gpu
def _generate(case, verified=None):
    """일반적으로 GPU 할당 한 번. 도구 선택이 실패하면 CPU 탐색 후 설명만 다시 요청한다."""
    attempts = [] if verified else tool.model_rounds(case, model.generate)
    answer = verified or attempts[-1]
    if not answer["passed"]:
        return attempts, None
    facts = tool.facts(case, answer)
    return attempts, model.compare_explanations(explain_prompt(case, facts))


def _result(case, facts, answers, path, seconds):
    taste = case["taste"]
    changes = "　·　".join(f"{escape(row['name'])} {format_grams(row['g0'])} → {format_grams(row['g1'])}"
                          for row in facts["changes"])
    delta = tool.C.change(facts["v0"], facts["v1"])
    others = "　·　".join(f"{tool.KO[t]} {v:+.1%}" for t, v in delta.items() if t != taste and isfinite(v))
    cards = []
    for key, title in (("on", "설명에도 LoRA 적용"), ("off", "설명은 원본 모델로")):
        answer = answers[key]
        warning = "<small>출력 길이 제한에 도달했어요.</small>" if answer["cut"] else ""
        cards.append(f'<article><h3><b>{key.upper()}</b> {title}</h3>'
                     f'<p>{escape(answer["text"])}</p>{warning}</article>')
    return (f'<section class="tf-pair"><div class="tf-facts">'
            f'<div class="tf-top"><strong>{escape(case["title"])}</strong>'
            f'<span>“{escape(case["request"])}”</span></div>'
            f'<div class="tf-numbers"><strong>{tool.KO[taste]} {delta[taste]:+.1%}</strong>'
            f'<span>목표 {case["goal"]:+.0%}</span><span>{others}</span></div>'
            f'<div>{changes}</div></div><div class="tf-answers">{"".join(cards)}</div>'
            f'<footer>Qwen3.5-4B　·　{path}　·　두 설명 실시간 생성　·　전체 {seconds:.1f}초</footer>'
            '<small>위쪽 수치는 성분표로 계산한 최종 변화예요. 아래 두 설명은 모델 원문이라 수치나 이유를 잘못 말할 수 있어요.</small>'
            '</section>')


def run(case):
    """검증한 단일 요청만 넘겨받는다. 실패 시 예시 답변으로 대신하지 않는다."""
    if not model.comparison_ready():
        return "<p>실시간 비교 모델이 준비되지 않았어요. 레시피 조정 탭에서 계산기를 사용할 수 있어요.</p>"
    start = time.monotonic()
    attempts, answers = _generate(case)
    final = attempts[-1]
    path = f"LoRA ON으로 재료 선택 {len(attempts)}회 만에 통과"
    if not final["passed"]:
        search = tool.search_first(case)
        final = search["found"]
        if not final:
            return "<p>검사를 통과한 변경안이 없어 두 설명을 생성하지 않았어요. 다른 맛이나 목표로 시도해 보세요.</p>"
        _, answers = _generate(case, final)
        path = f"LoRA ON {len(attempts)}회 미통과 후 계산기 탐색으로 통과"
    return _result(case, tool.facts(case, final), answers, path, time.monotonic() - start)


CSS = """
.tf-pair {color:#19372d; font-size:16px; line-height:1.6; word-break:keep-all;}
.tf-pair .tf-facts {background:#133e33; color:#f4fff8; padding:20px 25px; border-radius:16px;}
.tf-pair .tf-facts div,.tf-pair .tf-facts span,.tf-pair .tf-top strong {color:#f4fff8;}
.tf-pair .tf-top,.tf-pair .tf-numbers {display:flex;align-items:baseline;gap:8px 20px;flex-wrap:wrap;}
.tf-pair .tf-top strong {font-size:21px;}
.tf-pair .tf-numbers {margin:6px 0 10px;}
.tf-pair .tf-numbers strong {color:#bcf8b9;font-size:28px;font-weight:750;}
.tf-pair .tf-answers {display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:14px 0;}
.tf-pair article {border:1px solid #d3e3da;border-radius:16px;background:#fbfefa;padding:20px 24px;}
.tf-pair article h3 {display:flex;align-items:center;gap:10px;color:#153c31;font-weight:700;font-size:18px;margin:0 0 12px;}
.tf-pair article b {display:inline-block;color:#f6fffb;background:#176244;border-radius:7px;font-size:15px;padding:2px 10px;}
.tf-pair article+article b {background:#425b78;}
.tf-pair article+article {background:#f8faff;border-color:#d1dfe9;}
.tf-pair article p {white-space:pre-wrap;font-size:17px;line-height:1.65;margin:0;color:#233933;}
.tf-pair footer, .tf-pair small {display:block;font-size:14px;color:var(--body-text-color);margin-top:6px;opacity:.84;}
.tf-pair article small {color:#84431b;}
@media(max-width:720px){.tf-pair .tf-answers{grid-template-columns:1fr}.tf-pair .tf-facts,.tf-pair article{padding:15px}.tf-pair article p{font-size:16px}}
"""
