import math
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from contracts import Axis, RecipeDraft, TargetSpec, TasteVector, format_grams
from demo_data import ADDITIONS_BY_RECIPE, MASTER, ORIGINAL, RECIPES_BY_CUISINE, SUBSTITUTIONS
from demo_data import demo_contributions, demo_taste
from optimizer import NoFeasibleRecipe, rebalance
from radar import radar_chart


def solve(recipe, target, **overrides):
    options = dict(
        master=MASTER, taste_vector=demo_taste, substitutions=SUBSTITUTIONS,
        additions=ADDITIONS_BY_RECIPE.get(recipe.recipe_id, {}), contributions=demo_contributions,
    )
    return rebalance(recipe, target, **(options | overrides))


class OptimizerTests(unittest.TestCase):
    def test_unavailable_is_not_unmet(self):
        def calculator(recipe):
            taste = demo_taste(recipe)
            return replace(taste, ratios={**taste.ratios, Axis.SALTY: math.nan, Axis.SOUR: None,
                                         Axis.BITTER: math.inf}, salinity_pct=math.inf)

        result = solve(ORIGINAL, TargetSpec({Axis.SALTY: -.3, Axis.SOUR: .2, Axis.UMAMI: 100}),
                       taste_vector=calculator)
        self.assertEqual(result.unavailable_axes, (Axis.SALTY, Axis.SOUR))
        self.assertEqual(result.unmet_axes, (Axis.UMAMI,))
        self.assertIsNone(result.taste.salinity_pct)
        self.assertIsNone(result.taste.ratios[Axis.BITTER])
        with self.assertRaises(NoFeasibleRecipe):
            solve(ORIGINAL, TargetSpec({}, max_salinity_pct=.5), taste_vector=calculator)

    def test_zero_weight_seed_is_recovered(self):
        sauce = ORIGINAL.ingredients[-2]
        recipe = RecipeDraft("테스트", (sauce,), (), "test-zero-seed")
        powder = next(iter(ADDITIONS_BY_RECIPE[ORIGINAL.recipe_id]))
        result = solve(recipe, TargetSpec({}, excluded_ingredients=(sauce.name,)),
                       substitutions={}, additions={powder: 20})
        self.assertEqual([item.name for item in result.ingredients], [powder])
        self.assertGreaterEqual(result.ingredients[0].grams, sauce.grams * .9 - 1e-7)

    def test_unsuccessful_solvers_are_rejected(self):
        failed = SimpleNamespace(success=False)
        with patch("optimizer.least_squares", return_value=failed), patch("optimizer.minimize", return_value=failed):
            with self.assertRaises(NoFeasibleRecipe):
                solve(ORIGINAL, TargetSpec({Axis.SALTY: -.3}))

    def test_success_status_does_not_override_bounds(self):
        def outside_bounds(_, initial, **kwargs):
            return SimpleNamespace(success=True, x=initial * 0 - 1)

        with patch("optimizer.least_squares", side_effect=outside_bounds), patch(
            "optimizer.minimize", side_effect=outside_bounds
        ):
            with self.assertRaises(NoFeasibleRecipe):
                solve(ORIGINAL, TargetSpec({Axis.SALTY: -.3}))

    def test_tight_mass_and_salinity_constraints(self):
        original_mass = sum(item.grams for item in ORIGINAL.ingredients)
        result = solve(
            ORIGINAL, TargetSpec({Axis.SALTY: -.3, Axis.UMAMI: .25}, max_salinity_pct=.55),
            mass_tolerance=.005,
        )
        self.assertLessEqual(result.taste.salinity_pct, .5500001)
        adjusted_mass = sum(item.grams for item in result.ingredients)
        self.assertLessEqual(abs(adjusted_mass - original_mass), original_mass * .005 + 1e-7)

    def test_selected_substitution_has_optimizer_reason(self):
        sauce = ORIGINAL.ingredients[-2]
        result = solve(ORIGINAL, TargetSpec({Axis.SALTY: -.3}, excluded_ingredients=(sauce.name,)),
                       mass_tolerance=0, additions={})
        self.assertEqual(result.substitutions, ((sauce.name, SUBSTITUTIONS[sauce.name][0]),))
        self.assertTrue(result.substitution_reasons[sauce.name])

    def test_all_demo_recipes_and_chart_values(self):
        for recipes in RECIPES_BY_CUISINE.values():
            for recipe in recipes:
                with self.subTest(recipe=recipe.recipe_id):
                    original = demo_taste(recipe)
                    target = TargetSpec({Axis.SALTY: -.3})
                    result = solve(recipe, target)
                    self.assertLess(result.taste.ratios[Axis.SALTY], original.ratios[Axis.SALTY])
                    original_mass = sum(item.grams for item in recipe.ingredients)
                    result_mass = sum(item.grams for item in result.ingredients)
                    self.assertLessEqual(abs(result_mass - original_mass), original_mass * .1 + 1e-7)
                    chart = radar_chart(original, target, result.taste)
                    self.assertEqual(len(chart.data), 4)
                    self.assertAlmostEqual(chart.data[-1].r[1], original.ratios[Axis.SALTY] * .7)
                    self.assertEqual(chart.data[-1].fill, "none")

    def test_grams_display_does_not_turn_small_positive_weights_into_zero(self):
        self.assertEqual(format_grams(12.345), "12.35 g")
        self.assertEqual(format_grams(.002), "< 0.01 g")


class AppTests(unittest.TestCase):
    def test_missing_values_and_duplicate_names(self):
        same_name = replace(ORIGINAL, recipe_id="test-same-name")
        mock_taste = TasteVector({Axis.SALTY: math.inf, Axis.SWEET: math.nan, Axis.UMAMI: None}, {})
        with patch.dict(RECIPES_BY_CUISINE, {"한식": (ORIGINAL, same_name)}, clear=True), patch(
            "demo_data.demo_taste", return_value=mock_taste
        ), patch.dict("os.environ", {"TASTEFIT_DATA": "demo"}):  # 모의 자료로 확인하는 테스트
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(set(app.selectbox[1].options)), 2)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            app.selectbox[1].set_value(same_name.recipe_id).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(set(app.session_state.recipe_results), {ORIGINAL.recipe_id, same_name.recipe_id})
            self.assertTrue(any("평가할 수 없는" in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main()
