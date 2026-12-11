import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr

from evaluation import KEY_FIELDS, RATING_FIELDS, read_csv
from sodium_test_data import TEST_RECIPE_ID

# 이 파일은 모의 레시피 10개(새우볶음밥 테스트 나트륨 등)를 전제로 한다. 자료는 앱을 읽을 때 정해진다.
with patch.dict("os.environ", {"TASTEFIT_DATA": "demo"}):
    from gradio_app import audit_report, benchmark_report, blind_files, blind_report, create_app
    from gradio_app import failure_note, recipe_choices, recipe_result, tasting_report, verification_report


ROOT = Path(__file__).resolve().parents[1]


def fixture(name):
    return (ROOT / "mock_test_data" / name).read_bytes()


class GradioSpacesTests(unittest.TestCase):
    def test_spaces_config_points_to_the_unified_app(self):
        frontmatter = (ROOT / "README.md").read_text(encoding="utf-8").split("---", 2)[1]
        self.assertIn("sdk: gradio", frontmatter)
        self.assertIn("app_file: gradio_app.py", frontmatter)
        self.assertIn(f"sdk_version: {gr.__version__}", frontmatter)
        self.assertIn(f"gradio=={gr.__version__}", (ROOT / "requirements.txt").read_text())
        config = create_app().get_config_file()
        labels = {component["props"].get("label") for component in config["components"]}
        self.assertTrue({"레시피 조정", "실험 평가", "오미 레이더", "실패 사례 분석"} <= labels)

    def test_recipe_has_radar_and_all_sodium_outcomes(self):
        self.assertEqual(len(recipe_choices("전체")), 10)
        self.assertEqual(len(recipe_choices("일식")), 1)
        before, after, summary, chart = recipe_result(TEST_RECIPE_ID, 0, -30, 25, 25, True)
        self.assertIn("새우볶음밥", before)
        self.assertIn("재료 변경 내역", after)
        self.assertIn("저나트륨 목표를 달성", summary)
        self.assertIn("300.00", summary)
        self.assertEqual(len(chart.data), 4)
        self.assertIn("데이터가 없어", recipe_result(TEST_RECIPE_ID, 0, -30, 25, 25, False)[2])
        self.assertIn("찾지 못했어요", recipe_result(TEST_RECIPE_ID, 0, -30, 25, 100, True)[2])

    def test_audit_and_tasting_use_existing_csv(self):
        for result in (
            audit_report(fixture("MOCK_ordinary_llm_comparison.csv")),
            tasting_report(fixture("MOCK_tasting_records.csv")),
        ):
            html, chart, downloads = result
            self.assertIn("테스트 데이터", html)
            self.assertTrue(chart.data)
            self.assertTrue(Path(downloads[0]).read_bytes())

    def test_blind_batch_creation_and_validation(self):
        files = {Path(path).name: Path(path).read_bytes()
                 for path in blind_files(fixture("MOCK_blind_pairs_30_seed42.json"), 42)}
        keys = read_csv(files["blind_key.csv"], KEY_FIELDS)
        ratings = read_csv(files["blind_ratings.csv"], RATING_FIELDS)
        self.assertEqual(len(keys), 30)
        self.assertEqual({r["blind_batch_id"] for r in keys}, {r["blind_batch_id"] for r in ratings})
        html, chart, files = blind_report(fixture("MOCK_blind_ratings_seed42.csv"), fixture("MOCK_blind_key_seed42.csv"))
        self.assertIn("60", html)
        self.assertTrue(chart.data and files)
        with self.assertRaisesRegex(ValueError, "배치 ID"):
            blind_report(fixture("MOCK_blind_ratings_seed42.csv"), fixture("TEST_blind_key_seed43_wrong_batch.csv"))

    def test_model_results_failure_notes_and_verification_exports(self):
        html, chart, files, failures, _, _, _ = benchmark_report(fixture("MOCK_model_performance_mixed_failures_missing.csv"))
        self.assertIn("파인튜닝 LLM", html)
        self.assertTrue(chart.data and files)
        self.assertEqual(len(failures), 3)
        _, _, notes = failure_note(failures, 0, "테스트 원인", "테스트 개선")
        self.assertIn("테스트 개선", Path(notes[0]).read_text(encoding="utf-8-sig"))
        rules, outputs, evidence = (fixture(f"MOCK_verification_{name}.json")
                                    for name in ("rules", "outputs", "evidence"))
        html, chart, files, failed, unknown = verification_report(rules, outputs, evidence)
        self.assertIn("유효 비교 쌍 2개", html)
        self.assertTrue(chart.data)
        self.assertEqual(len(files), 4)
        self.assertIn("output_invalid", failed)
        self.assertNotIn("output_invalid", unknown)
        self.assertIn("output_missing", unknown)
        self.assertIn("유효 비교 쌍 0개", verification_report(rules, outputs, None)[0])
