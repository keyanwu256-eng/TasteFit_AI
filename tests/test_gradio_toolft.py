"""실제 자료(tastefit_bundle.json) 모드의 Gradio 앱과 미세조정 모델 연결(tastefit_toolft.py)을 GPU 없이 확인합니다.

- 모델 대신 평가 때 저장된 모델 답(tests/fixtures/toolft_cases.json)을 돌려주는 가짜 생성기를 씁니다.
- 앱은 다른 이름(gradio_app_bundle)으로 읽어 모의 자료 모드 테스트(test_gradio_spaces.py)와 섞이지 않게 합니다.
"""
import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import tastefit_model
import tastefit_toolft as T
from tastefit_bridge import Bridge, _sig

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "fixtures" / "toolft_cases.json").read_text(encoding="utf-8"))["cases"]
BRIDGE = Bridge.load(str(ROOT / "tastefit_bundle.json"), llm=False)
RECIPES = {r["recipe_id"]: r for r in BRIDGE.bundle["recipes"]}


def load_bundle_app():
    saved = {key: os.environ.pop(key) for key in ("TASTEFIT_DATA", "TASTEFIT_MODEL") if key in os.environ}
    try:
        spec = importlib.util.spec_from_file_location("gradio_app_bundle", ROOT / "gradio_app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.environ.update(saved)
    return module


APP = load_bundle_app()


def case_for(fixture):
    recipe = RECIPES[fixture["recipe_id"]]
    items = [(i["name"], float(i["grams"])) for i in recipe["ingredients"]]
    return T.build_case(BRIDGE.per100, fixture["recipe_id"].removeprefix("mfds-"), recipe["name"], items,
                        fixture["taste"], fixture["goal"], fixture["request"])


def stored_answers(texts):
    answers = iter(texts)
    return lambda messages: next(answers)


class ConnectorTests(unittest.TestCase):
    def test_prompt_matches_evaluation(self):
        for fixture in CASES:
            with self.subTest(recipe=fixture["recipe_id"], taste=fixture["taste"]):
                self.assertEqual(T.first_messages(case_for(fixture)), fixture["messages"])

    def test_replaying_stored_answers_gives_stored_verdicts_and_feedback(self):
        for fixture in CASES:
            with self.subTest(kind=fixture["kind"], recipe=fixture["recipe_id"]):
                seen = []
                answers = stored_answers(fixture["texts"])
                attempts = T.model_rounds(case_for(fixture), lambda messages: seen.append(messages) or answers(messages))
                self.assertEqual([a["passed"] for a in attempts], fixture["passed"])
                self.assertEqual([a["items"] for a in attempts], fixture["items"])
                for index, messages in enumerate(seen[1:]):
                    self.assertEqual(messages[-1]["content"], fixture["feedback"][index])

    def test_search_finds_an_answer_when_the_model_fails(self):
        fixture = next(f for f in CASES if f["kind"] == "retry_pass")
        search = T.search_first(case_for(fixture), seconds=20)
        self.assertTrue(search["found"] and search["found"]["passed"])
        self.assertEqual(search["found"]["source"], "search")

    def test_reasons_are_plain_numbers(self):
        fixture = next(f for f in CASES if f["kind"] == "demo" and f["taste"] == "sweet")
        case = case_for(fixture)
        attempt = T.model_rounds(case, stored_answers(fixture["texts"]))[0]
        written = T.reasons(T.facts(case, attempt))
        text = " ".join([r["reason"] for r in written["reasons"]] + [written["summary"]])
        self.assertIn("설탕", text)
        self.assertNotRegex(text, r"\de[+-]\d")
        self.assertEqual(T.verdict(case, attempt), "통과")

    def test_bridge_numbers_and_swap_reason(self):
        self.assertEqual([_sig(x) for x in (1063.4, 162.42, 0.5, 0.0123)], ["1,063", "162", "0.5", "0.0123"])
        self.assertIn("나트륨 4,783 mg → 3,348 mg", BRIDGE._swap_note("간장", "저염간장"))
        self.assertNotIn("나트륨이 적은 제품", BRIDGE._swap_note("간장", "저염간장"))


class BundleAppTests(unittest.TestCase):
    def test_real_recipes_and_no_stray_dropdown(self):
        self.assertIsNotNone(APP.BRIDGE)
        self.assertEqual(len(APP.recipe_choices("전체")), 10)
        config = APP.create_app().get_config_file()
        dropdowns = [c["props"] for c in config["components"] if c.get("type") == "dropdown"]
        self.assertTrue(all(props.get("label") for props in dropdowns), dropdowns)

    def test_slider_with_empty_or_zero_sodium_goal_means_no_goal(self):
        for goal in (None, 0):
            with self.subTest(goal=goal):
                before, after, summary, chart = APP.recipe_result("mfds-445", 0, -20, 20, goal, False)
                self.assertIn("재료 변경 내역", after)
                self.assertNotIn("데이터가 없어", summary)
                self.assertNotIn("달성", summary)
                self.assertNotRegex(after, r"\de[+-]\d")
                self.assertEqual(len(chart.data), 4)
        summary = APP.recipe_result("mfds-445", 0, -20, 0, 10, False)[2]
        self.assertIn("저나트륨 목표를 달성했어요", summary)

    def test_natural_language_uses_the_model_first(self):
        fixture = next(f for f in CASES if f["kind"] == "demo" and f["taste"] == "sweet")
        with patch.object(tastefit_model, "ready", return_value=True), \
                patch.object(tastefit_model, "generate", stored_answers(fixture["texts"])):
            state, read, _ = APP.nl_prepare("mfds-445", fixture["request"])
            self.assertIn("단맛 -15%", read)
            self.assertEqual(state["case"]["goal"], fixture["goal"])
            state = APP.nl_model_step(state)
        self.assertEqual([a["passed"] for a in state["attempts"]], [True])
        original, adjusted, summary, chart, trace, read = APP.nl_finish(state)
        self.assertIn("AI 모델이 고른 재료로 계산기가 양을 정했어요", trace)
        self.assertIn("단맛 -15%", read)
        self.assertNotIn("고르는 중", read)
        self.assertIn("1차: 조정 설탕", trace)
        self.assertIn("통과", trace)
        self.assertIn("설탕", adjusted)
        self.assertIn("재료 변경 내역", adjusted)
        self.assertEqual(len(chart.data), 4)

    def test_failed_model_falls_back_to_calculator_search(self):
        with patch.object(tastefit_model, "ready", return_value=True), \
                patch.object(tastefit_model, "generate", lambda messages: "잘 모르겠어요"):
            state, _, _ = APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")
            state = APP.nl_model_step(state)
        self.assertEqual([a["passed"] for a in state["attempts"]], [False, False, False])
        trace = APP.nl_finish(state)[4]
        self.assertIn("계산기가 같은 방식의 조합을 차례로 시험해", trace)
        self.assertIn("통과한 조합을 찾았어요", trace)

    def test_rejected_gpu_step_still_finishes_with_the_calculator_search(self):
        """ZeroGPU가 GPU 단계를 거절하면(사용 한도 등) 상태에 모델 결과가 없이 마지막 단계로 온다."""
        with patch.object(tastefit_model, "ready", return_value=True):
            state, _, _ = APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")
        self.assertIsNotNone(state["case"])
        trace = APP.nl_finish(state)[4]
        self.assertIn("AI 모델을 부르지 못했어요", trace)
        self.assertIn("계산기 탐색으로 이어서", trace)
        self.assertNotIn("세 번 모두", trace)
        self.assertIn("통과한 조합을 찾았어요", trace)

    def test_no_passing_answer_keeps_the_recipe_without_the_optimizer(self):
        """모델과 탐색이 모두 실패하면 검사를 거치지 않는 최적화기 결과를 내보내지 않고 레시피를 그대로 둔다."""
        with patch.object(tastefit_model, "ready", return_value=True), \
                patch.object(tastefit_model, "generate", lambda messages: "잘 모르겠어요"):
            state = APP.nl_model_step(APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")[0])
        for timed_out, why in ((False, "가능한 조합을 모두 시험했지만"), (True, "제한 시간 안에 끝나지 않아")):
            nothing = {"found": None, "tried": 7, "seconds": 0.1, "timed_out": timed_out}
            with patch.object(T, "search_first", return_value=nothing), \
                    patch.object(APP, "solve_with_calculator", side_effect=AssertionError("최적화기를 부르면 안 돼요")) as optimizer:
                original, adjusted, summary, chart, trace, read = APP.nl_finish(state)
            optimizer.assert_not_called()
            self.assertIn("레시피를 바꾸지 않았어요", adjusted)
            self.assertIn(why, adjusted)
            self.assertNotIn("재료 변경 내역", adjusted)
            self.assertIn("검사를 통과한 답을 찾지 못해 레시피를 바꾸지 않았어요", trace)
            self.assertIn("1차:", trace)
            self.assertIn("오미 수치", summary)
            # 바꾸지 않았으니 요청한 짠맛의 조정 결과 칸은 기존 값과 같다('데이터 없음'이 아님)
            self.assertRegex(summary, r"<td>짠맛</td><td>([\d.]+)</td><td>[\d.]+</td><td>\1</td>")

    def test_gpu_is_borrowed_only_when_the_model_is_needed(self):
        with patch.object(APP, "model_rounds_on_gpu") as gpu_call, \
                patch.object(tastefit_model, "ready", return_value=True):
            APP.nl_model_step(APP.nl_prepare("mfds-445", "덜 짜고 감칠맛은 더")[0])  # 여러 맛 → 계산기
            APP.nl_model_step(APP.nl_prepare("mfds-445", "맛있게 해 줘")[0])  # 못 읽는 요청
        with patch.object(APP, "model_rounds_on_gpu") as gpu_off:
            APP.nl_model_step(APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")[0])  # 모델이 꺼져 있음
        gpu_call.assert_not_called()
        gpu_off.assert_not_called()

    def test_model_errors_and_other_requests_use_the_calculator(self):
        def broken(messages):
            raise RuntimeError("GPU 없음")

        with patch.object(tastefit_model, "ready", return_value=True), patch.object(tastefit_model, "generate", broken):
            state = APP.nl_model_step(APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")[0])
        self.assertIn("GPU 없음", state["model_error"])
        self.assertIn("AI 모델 오류", APP.nl_finish(state)[4])

        state, read, _ = APP.nl_prepare("mfds-445", "덜 짜고 감칠맛은 더")
        self.assertIsNone(state["case"])
        self.assertIn("계산기가 바로 맞춰요", read)
        self.assertIn("계산기(최적화기)가 바로 양을 정했어요", APP.nl_finish(APP.nl_model_step(state))[4])

        state, read, _ = APP.nl_prepare("mfds-445", "조금 덜 짜게 해 줘")  # 모델이 꺼져 있으면 같은 검사의 계산기 탐색만
        self.assertIsNotNone(state["case"])
        self.assertIn("AI 모델을 쓸 수 없어 계산기 탐색만", read)
        self.assertNotIn("고르는 중", read)
        trace = APP.nl_finish(APP.nl_model_step(state))[4]
        self.assertIn("계산기가 같은 방식의 조합을 차례로 시험해", trace)
        self.assertNotIn("ZeroGPU", trace)

        state, read, _ = APP.nl_prepare("mfds-445", "맛있게 해 줘")
        self.assertIn("바꿀 맛을 찾지 못했어요", read)
        self.assertIn("바꿀 맛을 찾지 못했어요", APP.nl_finish(state)[4])


if __name__ == "__main__":
    unittest.main()
