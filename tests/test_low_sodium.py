import math
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from adapters import target_from_dict
from contracts import Axis, TargetSpec
from demo_data import ADDITIONS_BY_RECIPE, MASTER, ORIGINAL, SUBSTITUTIONS, demo_contributions, demo_taste
from optimizer import NoFeasibleLowSodiumRecipe, SodiumDataUnavailable, rebalance
from sodium import sodium_cap_for_reduction
from sodium_test_data import with_test_sodium


ROOT = Path(__file__).resolve().parents[1]


def calculator(recipe):
    return with_test_sodium(recipe, demo_taste(recipe))


def solve(target, taste=calculator, substitutions=SUBSTITUTIONS):
    return rebalance(ORIGINAL, target, MASTER, taste, substitutions,
                     ADDITIONS_BY_RECIPE[ORIGINAL.recipe_id], demo_contributions)


# 이 파일의 화면 테스트는 모의 자료(새우볶음밥 나트륨 테스트 데이터)를 전제로 합니다.
# tastefit_bundle.json(계산기 연결)이 있어도 모의 자료로 돌도록 TASTEFIT_DATA=demo를 줍니다.
_DEMO_DATA = patch.dict("os.environ", {"TASTEFIT_DATA": "demo"})


def setUpModule():
    _DEMO_DATA.start()


def tearDownModule():
    _DEMO_DATA.stop()


class LowSodiumTests(unittest.TestCase):
    def test_legacy_target_and_conversion(self):
        self.assertEqual(target_from_dict({"changes": {}}), TargetSpec({}))
        self.assertEqual(TargetSpec({}, (), (), .5).max_salinity_pct, .5)
        self.assertEqual(target_from_dict({"changes": {}, "max_sodium_mg_per_100g": 300}).max_sodium_mg_per_100g, 300)
        self.assertEqual(sodium_cap_for_reduction(400, 25), 300)
        self.assertEqual(sodium_cap_for_reduction(400, 100), 0)
        self.assertIsNone(sodium_cap_for_reduction(math.nan, 25))
        with self.assertRaises(ValueError):
            solve(TargetSpec({}, max_sodium_mg_per_100g=-1))

    def test_cap_overrides_conflicting_taste_goal_and_respects_salinity(self):
        preferences = {Axis.SALTY: .5, Axis.UMAMI: .25}
        unrestricted = solve(TargetSpec(preferences))
        self.assertGreater(unrestricted.taste.sodium_mg_per_100g, 250)
        result = solve(TargetSpec(preferences, max_salinity_pct=.55, max_sodium_mg_per_100g=250))
        self.assertLessEqual(result.taste.sodium_mg_per_100g, 250.00000001)
        self.assertLessEqual(result.taste.salinity_pct, .5500001)
        self.assertIn(Axis.SALTY, result.unmet_axes)
        recomputed = calculator(replace(ORIGINAL, ingredients=result.ingredients))
        self.assertEqual(recomputed.sodium_mg_per_100g, result.taste.sodium_mg_per_100g)

    def test_taste_distinguishes_results_with_same_sodium_cap(self):
        low = solve(TargetSpec({Axis.UMAMI: -.2}, max_sodium_mg_per_100g=230))
        high = solve(TargetSpec({Axis.UMAMI: .45}, max_sodium_mg_per_100g=230))
        self.assertLessEqual(max(low.taste.sodium_mg_per_100g, high.taste.sodium_mg_per_100g), 230.00000001)
        self.assertGreater(high.taste.ratios[Axis.UMAMI], low.taste.ratios[Axis.UMAMI])

    def test_unknown_sodium_is_never_accepted_and_distinguished_from_infeasible(self):
        def missing_adjusted(recipe):
            taste = calculator(recipe)
            return taste if recipe.steps else replace(taste, sodium_mg_per_100g=math.inf)

        with self.assertRaises(SodiumDataUnavailable):
            solve(TargetSpec({}, max_sodium_mg_per_100g=250), taste=missing_adjusted)
        with self.assertRaises(NoFeasibleLowSodiumRecipe):
            solve(TargetSpec({}, max_sodium_mg_per_100g=0))

    def test_main_page_all_three_outcomes_and_no_fallback(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.number_input[0].set_value(25.0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("데이터가 없어" in element.value for element in app.warning))
        self.assertIsNone(app.session_state.recipe_results[ORIGINAL.recipe_id][1])

        app.checkbox[0].check()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("저나트륨 목표를 달성" in element.value for element in app.success))
        self.assertTrue(any("기능 검증용" in element.value for element in app.info))
        target, result = app.session_state.recipe_results[ORIGINAL.recipe_id]
        self.assertEqual(target.max_sodium_mg_per_100g, 300)
        self.assertLessEqual(result.taste.sodium_mg_per_100g, 300.00000001)

        app.number_input[0].set_value(100.0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("조합을 찾지 못했어요" in element.value for element in app.warning))
        self.assertIsNone(app.session_state.recipe_results[ORIGINAL.recipe_id][1])
