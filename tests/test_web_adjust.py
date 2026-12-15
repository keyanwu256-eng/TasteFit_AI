"""실제 Gradio 연결과 표시값을 검증한다. GPU가 필요한 생성만 테스트 더블로 바꾼다."""
import json
import unittest
from unittest.mock import patch

from contracts import Axis, TargetSpec
from test_gradio_toolft import APP, CASES, stored_answers
import tastefit_compare as comparison
import tastefit_model as model
import tastefit_toolft as T


class WebAdjustmentTests(unittest.TestCase):
    def setUp(self):
        mock = patch.object(APP, "rebalance", side_effect=AssertionError("실제 자료에서 모의 최적화기 호출"))
        mock.start()
        self.addCleanup(mock.stop)

    def test_single_flavor_uses_the_same_search_and_protects_other_flavors(self):
        for key in ["mfds-215", "mfds-227"]:
            with self.subTest(recipe=key), patch.object(T, "search_first", wraps=T.search_first) as search:
                _, adjusted, _, radar = APP.recipe_result(key, -20, 0, 0, None, False)
                search.assert_called_once()
                self.assertIn("재료 변경 내역", adjusted)
                old, new = radar.data[1].r, radar.data[2].r
                self.assertLessEqual(abs(new[0] / old[0] - .8), .05)
                for i in (1, 2, 4):
                    if old[i]:
                        self.assertLessEqual(abs(new[i] / old[i] - 1), .05)

    def test_multiple_goals_share_one_solver_for_both_modes(self):
        _, adjusted, _, radar = APP.recipe_result("mfds-224", 0, -20, 20, None, False)
        self.assertIn("표고버섯가루", adjusted)
        state, *_ = APP.nl_prepare("mfds-224", "덜 짜고 감칠맛은 더")
        self.assertIsNone(state["case"])
        self.assertEqual(APP.nl_finish(state)[1], adjusted)
        old, new = radar.data[1].r, radar.data[2].r
        self.assertAlmostEqual(new[1] / old[1], .8, delta=.05)
        self.assertAlmostEqual(new[4] / old[4], 1.2, delta=.05)
        self.assertAlmostEqual(new[0] / old[0], 1., delta=.05)

    def test_sodium_cap_without_salty_slider(self):
        r = APP.RECIPES["mfds-224"]
        calc = APP.BRIDGE.taste_vector
        cap = calc(r).sodium_mg_per_100g * .80
        result = APP.solve_with_calculator(r, TargetSpec({}, max_sodium_mg_per_100g=cap), calc)
        self.assertLessEqual(result.taste.sodium_mg_per_100g, cap + 1e-8)
        _, adjusted, summary, _ = APP.recipe_result("mfds-224", 0, 20, 0, 20, False)
        self.assertIn("상한", adjusted)
        self.assertNotIn("달성", summary)

    def test_timeout_and_impossible_requests_leave_the_original(self):
        nothing = {"found": None, "timed_out": True}
        with patch.object(T, "search_first", return_value=nothing):
            for args in [(0, -20, 0, None), (0, 0, 0, 100)]:
                _, adjusted, summary, chart = APP.recipe_result("mfds-445", *args, False)
                self.assertIn("레시피를 바꾸지 않았어요", adjusted)
                self.assertNotIn("달성", summary)
                self.assertEqual(chart.data[1].r, chart.data[2].r)

    def test_fixed_and_banned_ingredients_and_salinity(self):
        recipe = APP.RECIPES["mfds-445"]
        calc = APP.BRIDGE.taste_vector
        cap = calc(recipe).salinity_pct * .9
        target = TargetSpec({Axis.SALTY: -.2}, ("저염간장",), ("표고버섯가루",), max_salinity_pct=cap)
        result = APP.solve_with_calculator(recipe, target, calc)
        weights = {i.name: i.grams for i in result.ingredients}
        self.assertEqual(weights["저염간장"], 20.)
        self.assertNotIn("표고버섯가루", weights)
        self.assertLessEqual(result.taste.salinity_pct, cap + 1e-8)

    def test_substitution_uses_the_scorer_table_without_changing_shared_data(self):
        r = APP.COMPARE_RECIPES["mfds-818"]
        before = APP.BRIDGE.taste_vector(r)
        original = dict(APP.BRIDGE.per100["저염간장"])
        state, *_ = APP._prepare(r.recipe_id, "나트륨을 크게 줄여 줘", APP.COMPARE_RECIPES)
        case = state["case"]
        text = json.dumps({"adjust": [], "add": None, "replace": {"from": "간장", "to": "저염간장"}})
        attempt, _ = T.grade(case, text)
        self.assertTrue(attempt["passed"])
        result = APP.model_result(r, attempt)
        ratio = result.taste.sodium_mg_per_100g / before.sodium_mg_per_100g - 1
        self.assertAlmostEqual(ratio, attempt["grade"]["d_req"], places=10)
        self.assertAlmostEqual(ratio, -.26019, places=4)
        self.assertIn("3,160", " ".join(APP.change_notes(r, result)))
        self.assertEqual(APP.BRIDGE.per100["저염간장"], original)


class LiveComparisonTests(unittest.TestCase):
    def test_only_valid_single_request_can_trigger_gpu(self):
        with patch.object(comparison, "_generate") as generate, patch.object(model, "comparison_ready", return_value=False):
            for text in ("", "맛있게", "덜 짜고 감칠맛은 더", "단맛을 조금 덜 달게"):
                self.assertNotIn("tf-answers", APP.compare_lora("mfds-445", text))
            generate.assert_not_called()

    def test_verify_once_then_send_one_prompt_for_both_explanations(self):
        saved = next(f for f in CASES if f["kind"] == "demo" and f["taste"] == "sweet")
        pair = {"on": {"text": "설명 <a>", "cut": False}, "off": {"text": "두 번째 설명", "cut": True}}
        with patch.object(model, "comparison_ready", return_value=True), \
                patch.object(model, "generate", stored_answers(saved["texts"])), \
                patch.object(model, "compare_explanations", return_value=pair) as compare:
            html = APP.compare_lora("mfds-445", saved["request"])
        compare.assert_called_once()
        self.assertIn("바뀐 분량", compare.call_args.args[0][1]["content"])
        self.assertIn("설명 &lt;a&gt;", html)
        self.assertIn("두 번째 설명", html)
        self.assertIn("길이 제한", html)
        self.assertIn("통과", html)

    def test_no_answer_means_no_generated_explanation(self):
        with patch.object(model, "comparison_ready", return_value=True), \
                patch.object(model, "generate", return_value="잘 모르겠어요"), \
                patch.object(T, "search_first", return_value={"found": None}), \
                patch.object(model, "compare_explanations") as compare:
            html = APP.compare_lora("mfds-445", "조금 덜 짜게 해 줘")
        compare.assert_not_called()
        self.assertIn("설명을 생성하지 않았어요", html)
