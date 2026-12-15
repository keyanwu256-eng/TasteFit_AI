import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from adapters import taste_from_dict, to_json
from benchmark import FIELDS, benchmark_cases, benchmark_summary
from demo_data import ORIGINAL, demo_taste
from evaluation import csv_bytes
from sodium import sodium_comparison


ROOT = Path(__file__).resolve().parents[1]


def test_records():
    common = dict.fromkeys(FIELDS, "") | {
        "data_kind": "simulated", "recipe_id": "test-recipe", "request_id": "R01",
        "original_sodium_mg_per_serving": "100", "target_reduction_pct": "20",
        "sodium_error_tolerance_mg": "5", "rubric_id": "test-rubric",
        "recipe_draft_json": to_json(asdict(ORIGINAL)),
    }
    return [
        common | {"condition": "baseline_llm", "model": "테스트 일반 모델",
                  "reference_sodium_mg_per_serving": "90", "predicted_sodium_mg_per_serving": "70",
                  "substitution_reasonable": "no", "taste_preference_met": "no"},
        common | {"condition": "fine_tuned_llm", "model": "테스트 파인튜닝 모델",
                  "reference_sodium_mg_per_serving": "75", "predicted_sodium_mg_per_serving": "73",
                  "substitution_reasonable": "yes", "taste_preference_met": "yes"},
    ]


# 이 파일의 화면 테스트는 모의 자료(새우볶음밥 나트륨 테스트 데이터)를 전제로 합니다.
# tastefit_bundle.json(계산기 연결)이 있어도 모의 자료로 돌도록 TASTEFIT_DATA=demo를 줍니다.
_DEMO_DATA = patch.dict("os.environ", {"TASTEFIT_DATA": "demo"})


def setUpModule():
    _DEMO_DATA.start()


def tearDownModule():
    _DEMO_DATA.stop()


class BenchmarkTests(unittest.TestCase):
    def test_sodium_missing_zero_increase_and_threshold(self):
        self.assertEqual(sodium_comparison(None, 0, 10), (None, 0, None, None, None))
        self.assertEqual(sodium_comparison(0, 2, 10), (0, 2, -2, None, None))
        self.assertEqual(sodium_comparison(100, 110, 5), (100, 110, -10, -10, False))
        self.assertEqual(sodium_comparison(100, 80, 20), (100, 80, 20, 20, True))
        self.assertEqual(taste_from_dict({"ratios": {}, "sodium_mg_per_100g": 42}).sodium_mg_per_100g, 42)
        self.assertIsNone(taste_from_dict({"ratios": {}}).sodium_mg_per_100g)

    def test_metrics_for_matched_rows_and_unscored_rubrics(self):
        rows = test_records()
        unmatched = rows[0] | {"request_id": "R02"}
        cases = benchmark_cases(rows + [unmatched])
        self.assertEqual(len(cases[0]["실패 유형"].split(" · ")), 4)
        self.assertFalse(cases[1]["실패 유형"])
        summary = benchmark_summary(cases)
        self.assertEqual(summary[0]["일반 LLM"], 20)
        self.assertEqual(summary[0]["파인튜닝 LLM"], 2)
        self.assertEqual(summary[1]["일반 LLM"], 0)
        self.assertEqual(summary[1]["파인튜닝 LLM"], 100)
        self.assertTrue(all(metric["비교 쌍 수"] == 1 for metric in summary))
        rows[1]["substitution_reasonable"] = ""
        self.assertIsNone(benchmark_summary(benchmark_cases(rows))[2]["일반 LLM"])

    def test_format_failure_and_mismatched_pair(self):
        rows = test_records()
        invalid = rows[1] | {"recipe_draft_json": "not JSON"}
        result = benchmark_cases([rows[0], invalid])
        self.assertEqual(result[1]["실패 유형"], "모델 출력 형식 오류")
        self.assertIsNone(result[1]["나트륨 오차 (mg)"])
        self.assertEqual(benchmark_summary(result)[-1]["파인튜닝 LLM"], 0)
        with self.assertRaises(ValueError):
            benchmark_cases([rows[0], rows[1] | {"target_reduction_pct": "25"}])
        with self.assertRaises(ValueError):
            benchmark_cases([rows[0] | {"rubric_id": ""}])

    def test_model_page_empty_and_failure_notes_export_flow(self):
        app_path = str(ROOT / "evaluation_app.py")
        empty = AppTest.from_file(app_path).run()
        self.assertFalse(empty.exception)
        self.assertTrue(any("데이터 없음" in entry.value for entry in empty.info))
        content = csv_bytes(test_records(), FIELDS)

        def uploader(*args, key, **kwargs):
            return SimpleNamespace(getvalue=lambda: content) if key == "benchmark_csv" else None

        with patch("streamlit.file_uploader", side_effect=uploader):
            app = AppTest.from_file(app_path).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertTrue(any("재료 대체" in widget.value for widget in app.html))
            app.text_area[0].set_value("테스트 실패 원인")
            app.text_area[1].set_value("테스트 개선 방향")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn(("테스트 실패 원인", "테스트 개선 방향"), app.session_state.failure_notes.values())
            self.assertTrue(any("테스트 개선 방향" in widget.value for widget in app.html))

    def test_main_page_sodium_result_without_affecting_radar(self):
        app_path = str(ROOT / "app.py")
        app = AppTest.from_file(app_path).run()
        self.assertTrue(all(metric.value == "데이터 없음" for metric in app.metric))

        def calculator(recipe):
            salt = next((item.grams for item in recipe.ingredients if item.name == "굴소스"), 0)
            return replace(demo_taste(recipe), sodium_mg_per_100g=200 + salt * 20)

        with patch("demo_data.demo_taste", side_effect=calculator):
            app = AppTest.from_file(app_path).run()
            app.number_input[0].set_value(10.0)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertNotEqual(app.metric[1].value, "데이터 없음")
            self.assertEqual(len(app.get("plotly_chart")), 1)
