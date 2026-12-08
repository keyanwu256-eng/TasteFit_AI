import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from adapters import JsonTeammateAdapter, master_from_dict, read_json, recipe_from_dict, result_from_dict
from adapters import result_to_dict, taste_from_dict, target_from_dict, to_json
from contracts import Axis
from evaluation import AUDIT_FIELDS, KEY_FIELDS, RATING_FIELDS, TASTING_FIELDS
from evaluation import blind_materials, blind_summary, csv_bytes, read_csv, sodium_audit, tasting_summary


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def example(filename):
    return read_json((EXAMPLES / filename).read_text(encoding="utf-8"))


def audit_records():
    common = dict.fromkeys(AUDIT_FIELDS, "") | {
        "data_kind": "simulated", "recipe_id": "demo-id", "condition": "baseline_llm",
        "model": "모의 모델", "original_sodium_mg_per_serving": "100", "lower_sodium_request": "yes",
    }
    return [
        common | {"request_id": "R01", "adjusted_sodium_mg_per_serving": "100", "claimed_change_pct": "-20"},
        common | {"request_id": "R02", "adjusted_sodium_mg_per_serving": "80", "claimed_change_pct": "-10"},
        common | {"request_id": "R03"},
    ]


def simulated_blind_input():
    draft = example("integration.demo.json")["recipe_draft"]
    candidate = {"recipe": draft, "reasons": ["테스트용 모의 설명"]}
    return {
        "data_kind": "simulated",
        "pairs": [
            {"recipe_id": draft["recipe_id"], "request_id": f"R{i:02d}", "request": "테스트용 모의 요청",
             "tastefit": candidate, "baseline_llm": candidate}
            for i in range(1, 31)
        ],
    }


def simulated_ratings(key):
    result = []
    for record in key:
        row = {"data_kind": "simulated", "blind_batch_id": record["blind_batch_id"],
               "pair_id": record["pair_id"], "rater_id": "demo-rater"}
        for field in RATING_FIELDS[4:]:
            row[field] = "5" if field[-1].upper() == record["system_side"] else "3"
        result.append(row)
    return result


class AdapterTests(unittest.TestCase):
    def test_example_and_service_calls(self):
        data = example("integration.demo.json")
        self.assertEqual(data["data_kind"], "simulated")
        master = master_from_dict(data["ingredient_master"])
        recipe = recipe_from_dict(data["recipe_draft"])
        self.assertEqual(len(master), 2)
        self.assertTrue(recipe.recipe_id)
        self.assertIsNone(taste_from_dict(data["taste_vector"]).ratios[Axis.SOUR])
        self.assertEqual(target_from_dict(data["target_spec"]).changes[Axis.SALTY], -.2)
        result = result_from_dict(data["rebalance_result"])
        self.assertEqual(result_from_dict(read_json(to_json(result_to_dict(result)))), result)
        routes = {
            "parse_recipe": data["recipe_draft"],
            "taste_vector": data["taste_vector"],
            "parse_request": data["target_spec"],
            "write_recipe": {"recipe": asdict(recipe), "reasons": ["모의 설명"]},
            "check_recipe": {"issues": []},
        }
        seen = []

        def call(method, payload):
            seen.append(method)
            self.assertIsInstance(read_json(to_json(payload)), dict)
            return routes[method]

        adapter = JsonTeammateAdapter(call)
        self.assertEqual(adapter.parse_recipe("모의 입력"), recipe)
        self.assertEqual(adapter.taste_vector(recipe).salinity_pct, .5)
        self.assertEqual(adapter.parse_request("덜 짜게", recipe).changes[Axis.SALTY], -.2)
        self.assertFalse(adapter.check_recipe(adapter.write_recipe(recipe, result), result))
        self.assertEqual(seen, list(routes))

    def test_rejects_invalid_json_weights_and_steps(self):
        with self.assertRaises(ValueError):
            read_json('{"value": NaN}')
        recipe = example("integration.demo.json")["recipe_draft"]
        with self.assertRaises(ValueError):
            recipe_from_dict(recipe | {"steps": "조리 단계"})
        recipe["ingredients"][0]["grams"] = -1
        with self.assertRaises(ValueError):
            recipe_from_dict(recipe)


class EvaluationTests(unittest.TestCase):
    def test_request_bank(self):
        requests = example("evaluation_requests.ko.json")["requests"]
        self.assertEqual(len(requests), 40)
        self.assertEqual(len({item["request_id"] for item in requests}), 40)
        self.assertEqual(len({item["prompt"] for item in requests}), 40)
        self.assertTrue(all(any("가" <= char <= "힣" for char in item["prompt"]) for item in requests))
        self.assertEqual(sum(item["lower_sodium_request"] for item in requests), 18)

    def test_audit_denominators_and_claim_errors(self):
        records = read_csv(csv_bytes(audit_records(), AUDIT_FIELDS), AUDIT_FIELDS)
        summary, = sodium_audit(records)
        self.assertEqual(summary["계산 가능 수"], 2)
        self.assertEqual(summary["나트륨 미감소율 (%)"], 50)
        self.assertAlmostEqual(summary["평균 절대 오차 (%p)"], 15)
        with self.assertRaises(ValueError):
            sodium_audit(records + [records[0]])
        with self.assertRaises(ValueError):
            sodium_audit([records[0], records[1] | {"data_kind": "observed"}])
        self.assertIn(b"'=SUM", csv_bytes([{"notes": "=SUM(1)"}], ("notes",)))
        self.assertEqual(read_csv(csv_bytes([{"notes": "-20"}], ("notes",)), ("notes",))[0]["notes"], "-20")

    def test_anonymization_and_decode(self):
        source = simulated_blind_input()
        materials, key, blanks = blind_materials(source, 42)
        _, repeated_key, _ = blind_materials(source, 42)
        self.assertNotEqual(key[0]["blind_batch_id"], repeated_key[0]["blind_batch_id"])
        self.assertEqual([row["system_side"] for row in repeated_key], [row["system_side"] for row in key])
        self.assertIn(key[0]["blind_batch_id"], materials)
        self.assertTrue(all(row["blind_batch_id"] == key[0]["blind_batch_id"] for row in blanks))
        self.assertEqual(sum(row["system_side"] == "A" for row in key), 15)
        self.assertEqual(len(blanks), 30)
        for identifier in ("demo-integration-001", "baseline_llm", "tastefit"):
            self.assertNotIn(identifier, materials)
        self.assertIn("모의 데이터", materials)
        summary = blind_summary(simulated_ratings(key), key)
        self.assertEqual(len(summary), 3)
        self.assertTrue(all(row["TasteFit AI 평균"] == 5 and row["일반 LLM 평균"] == 3 for row in summary))
        with self.assertRaises(ValueError):
            blind_materials(source | {"pairs": source["pairs"][:29]}, 42)

    def test_tasting_and_experiment_ui(self):
        _, key, _ = blind_materials(simulated_blind_input(), 42)
        tasting = dict.fromkeys(TASTING_FIELDS, "") | {
            "data_kind": "simulated", "pair_id": "B01", "taster_id": "demo",
            "original_cooked_g": "300", "adjusted_cooked_g": "280",
        }
        self.assertEqual(tasting_summary([tasting])[0]["평균 변화"], -20)
        uploads = {
            "audit_csv": csv_bytes(audit_records(), AUDIT_FIELDS),
            "pair_json": to_json(simulated_blind_input()).encode(),
            "ratings_csv": csv_bytes(simulated_ratings(key), RATING_FIELDS),
            "key_csv": csv_bytes(key, KEY_FIELDS),
            "tasting_csv": csv_bytes([tasting], TASTING_FIELDS),
        }

        def uploader(*args, key, **kwargs):
            return SimpleNamespace(getvalue=lambda: uploads[key]) if key in uploads else None

        with patch("streamlit.file_uploader", side_effect=uploader):
            app = AppTest.from_file(str(ROOT / "evaluation_app.py")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertGreaterEqual(len(app.get("download_button")), 10)

    def test_blind_batch_mismatch_same_or_different_seed(self):
        source = simulated_blind_input()
        _, key, _ = blind_materials(source, 42)
        scores = simulated_ratings(key)
        self.assertEqual(blind_summary(scores, key), blind_summary(scores, list(reversed(key))))
        for seed in (42, 43):
            with self.subTest(seed=seed):
                _, other_key, _ = blind_materials(source, seed)
                with self.assertRaisesRegex(ValueError, "배치 ID가 일치하지 않습니다"):
                    blind_summary(scores, other_key)

    def test_blind_batch_missing_id_and_invalid_pair(self):
        _, key, _ = blind_materials(simulated_blind_input(), 42)
        scores = simulated_ratings(key)
        with self.assertRaisesRegex(ValueError, "배치 ID가 없는"):
            blind_summary([scores[0] | {"blind_batch_id": ""}], key)
        with self.assertRaisesRegex(ValueError, "배치 ID 열이 없습니다"):
            read_csv(csv_bytes(scores, tuple(f for f in RATING_FIELDS if f != "blind_batch_id")), RATING_FIELDS)
        with self.assertRaisesRegex(ValueError, "쌍 ID"):
            blind_summary([scores[0] | {"pair_id": "B31"}], key)
        with self.assertRaisesRegex(ValueError, "중복"):
            blind_summary([scores[0], scores[0]], key)

    def test_blind_key_tampering_keeps_batch_but_is_rejected(self):
        _, key, _ = blind_materials(simulated_blind_input(), 42)
        _, other_key, _ = blind_materials(simulated_blind_input(), 43)
        stale = [row | {"blind_batch_id": key[0]["blind_batch_id"]} for row in other_key]
        with self.assertRaisesRegex(ValueError, "생성 당시의 배치"):
            blind_summary(simulated_ratings(key), stale)

    def test_bad_batch_upload_shows_korean_error_without_results(self):
        source = simulated_blind_input()
        _, key, _ = blind_materials(source, 42)
        _, other_key, _ = blind_materials(source, 43)
        uploads = {"ratings_csv": csv_bytes(simulated_ratings(key), RATING_FIELDS),
                   "key_csv": csv_bytes(other_key, KEY_FIELDS)}

        def uploader(*args, key, **kwargs):
            return SimpleNamespace(getvalue=lambda: uploads[key]) if key in uploads else None

        with patch("streamlit.file_uploader", side_effect=uploader):
            app = AppTest.from_file(str(ROOT / "evaluation_app.py")).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("배치 ID가 일치하지 않습니다" in item.value for item in app.error))
        self.assertFalse(app.get("plotly_chart"))

    def test_blind_generation_keeps_batch_on_rerun(self):
        upload = to_json(simulated_blind_input()).encode()

        def uploader(*args, key, **kwargs):
            return SimpleNamespace(getvalue=lambda: upload) if key == "pair_json" else None

        with patch("streamlit.file_uploader", side_effect=uploader):
            app = AppTest.from_file(str(ROOT / "evaluation_app.py")).run()
            batch_id = app.session_state.blind_generation[1][1][0]["blind_batch_id"]
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.blind_generation[1][1][0]["blind_batch_id"], batch_id)
            app.number_input[0].set_value(43).run()
            self.assertNotEqual(app.session_state.blind_generation[1][1][0]["blind_batch_id"], batch_id)
