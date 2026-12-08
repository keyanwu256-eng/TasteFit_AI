import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from adapters import read_json, to_json
from verification_import import run_verification_import


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {
    "verification_rules": "MOCK_verification_rules.json",
    "verification_outputs": "MOCK_verification_outputs.json",
    "verification_evidence": "MOCK_verification_evidence.json",
}


def file_contents():
    return {key: (ROOT / "mock_test_data" / name).read_bytes() for key, name in FIXTURES.items()}


def test_uploads(files, capture=None):
    def uploader(*args, key, **kwargs):
        return SimpleNamespace(getvalue=lambda: files[key]) if key in files else None

    download = st.download_button

    def download_button(label, data, file_name=None, **kwargs):
        if capture is not None:
            capture[file_name] = data
        return download(label, data, file_name, **kwargs)

    with patch("streamlit.file_uploader", side_effect=uploader), patch(
        "streamlit.download_button", side_effect=download_button
    ):
        return AppTest.from_file(str(ROOT / "evaluation_app.py")).run()


class VerificationImportTests(unittest.TestCase):
    def setUp(self):
        self.rules, self.outputs, self.evidence = [read_json(content.decode()) for content in file_contents().values()]

    def test_mock_three_files_rates_and_rule_types(self):
        report, detail = run_verification_import(self.rules, self.outputs, self.evidence)
        self.assertEqual(report["submitted_pairs"], 4)
        self.assertEqual(report["comparable_pairs"], 2)
        baseline = report["models"]["baseline_llm"]
        self.assertEqual(baseline["all_requests"]["coverage_pct"], 75)
        self.assertAlmostEqual(baseline["all_requests"]["adherence_pct"], 100 / 3)
        self.assertEqual(baseline["paired_requests"]["adherence_pct"], 50)
        self.assertEqual(report["models"]["fine_tuned_llm"]["paired_requests"]["adherence_pct"], 100)
        failures = [row for row in detail if row["규칙 결과"] == "미충족"]
        self.assertEqual(len(failures), 6)
        self.assertEqual(len({row["검증 항목"] for row in failures}), 6)
        self.assertTrue(all(row["이유"] and row["근거"] for row in failures))
        self.assertTrue(any("mock-sauce → mock-seed" in row["근거"] for row in failures))

    def test_reports_no_verified_claims_without_evidence(self):
        report, detail = run_verification_import(self.rules, self.outputs)
        self.assertEqual(report["comparable_pairs"], 0)
        self.assertFalse(any(row["규칙 결과"] == "충족" for row in detail))
        self.assertEqual([row["코드"] for row in detail if row["규칙 결과"] == "미충족"], ["output_invalid"])

    def test_cannot_reuse_evidence_for_a_changed_recipe(self):
        outputs = copy.deepcopy(self.outputs)
        outputs["records"][0]["output"]["ingredients"][0]["grams"] = 999
        _, detail = run_verification_import(self.rules, outputs, self.evidence)
        changed = [row for row in detail if row["요청 ID"] == "MOCK-V1" and row["조건"] == "일반 LLM"]
        self.assertTrue(any(row["코드"] == "sodium_evidence_missing" for row in changed))
        self.assertFalse(any(row["규칙 결과"] == "충족" for row in changed))

    def test_missing_record_becomes_unknown_and_is_not_a_submitted_pair(self):
        outputs = self.outputs | {"records": self.outputs["records"][1:]}
        report, detail = run_verification_import(self.rules, outputs, self.evidence)
        self.assertEqual(report["submitted_pairs"], 3)
        self.assertEqual(report["comparable_pairs"], 1)
        self.assertTrue(any(row["요청 ID"] == "MOCK-V1" and row["코드"] == "output_missing" for row in detail))

    def test_rejects_mismatched_or_duplicate_uploads(self):
        bad_records = [
            (self.outputs | {"rule_version": "other"}, "규칙 버전"),
            (self.outputs | {"data_kind": "observed"}, "자료 유형"),
            (self.outputs | {"dataset_id": "other"}, "자료 세트"),
            (self.outputs | {"records": self.outputs["records"] + self.outputs["records"][:1]}, "중복"),
            (self.outputs | {"records": [self.outputs["records"][0] | {"request_id": "wrong"}]}, "규칙이 없습니다"),
            (self.outputs | {"records": [self.outputs["records"][0] | {"rule_version": "wrong"}]}, "규칙 버전"),
            (self.outputs | {"records": {}}, "배열"),
        ]
        for outputs, expected in bad_records:
            with self.subTest(expected), self.assertRaisesRegex(ValueError, expected):
                run_verification_import(self.rules, outputs, self.evidence)
        with self.assertRaisesRegex(ValueError, "중복"):
            run_verification_import(self.rules, self.outputs, self.evidence | {
                "recipe_evidence": self.evidence["recipe_evidence"] * 2,
            })

    def test_page_shows_charts_and_separate_downloads(self):
        downloads = {}
        app = test_uploads(file_contents(), downloads)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        self.assertTrue(any("유효 비교 쌍: 2개" in item.value for item in app.caption))
        for name in ("summary", "details", "failures", "unverifiable"):
            self.assertIn(f"instruction_verification_{name}.csv", downloads)
        failures = downloads["instruction_verification_failures.csv"].decode("utf-8-sig")
        unknown = downloads["instruction_verification_unverifiable.csv"].decode("utf-8-sig")
        self.assertIn("output_invalid", failures)
        self.assertNotIn("output_missing", failures)
        self.assertIn("output_missing", unknown)
        self.assertNotIn("output_invalid", unknown)

    def test_page_handles_empty_and_malformed_json(self):
        empty = test_uploads({})
        self.assertFalse(empty.exception)
        self.assertTrue(any("지시 규칙과" in item.value for item in empty.info))
        uploads = file_contents()
        del uploads["verification_evidence"]
        no_evidence = test_uploads(uploads)
        self.assertFalse(no_evidence.exception)
        self.assertTrue(any("검토 근거 데이터 없음" in item.value for item in no_evidence.info))
        self.assertTrue(any("유효 비교 쌍: 0개" in item.value for item in no_evidence.caption))
        for content in (b"{", to_json(self.outputs | {"rule_version": "wrong"}).encode()):
            bad = test_uploads(uploads | {"verification_outputs": content})
            self.assertFalse(bad.exception)
            self.assertTrue(bad.error)
            self.assertFalse(bad.get("plotly_chart"))
