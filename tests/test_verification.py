import unittest
from dataclasses import asdict, replace
from pathlib import Path

from adapters import read_json, recipe_from_dict, to_json
from verification import IngredientEvidence, ModelCase, Rule, SodiumEvidence, Status
from verification import compare_models, instructions_from_dict, verify


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "verification.demo.json"
SOURCE = "테스트 데이터"


def ingredient(ingredient_id, **overrides):
    fields = {
        "components": (), "categories": frozenset(), "allergens_complete": True,
        "cross_contact": frozenset(),
    } | overrides
    return IngredientEvidence(ingredient_id, SOURCE, **fields)


CATALOG = {
    "mock-meat": ingredient("mock-meat"),
    "mock-sugar": ingredient("mock-sugar"),
    "mock-sweetener": ingredient("mock-sweetener"),
    "mock-tofu": ingredient("mock-tofu", categories=frozenset({"mock-plant-protein"})),
    "mock-tofu-alias": ingredient("mock-tofu", categories=frozenset({"mock-plant-protein"})),
    "mock-sauce": ingredient("mock-sauce", components=("mock-mix",)),
    "mock-mix": ingredient("mock-mix", components=("mock-sugar", "mock-seed")),
    "mock-seed": ingredient("mock-seed", allergens=frozenset({"mock-allergen"})),
    "mock-unknown-sauce": ingredient("mock-unknown-sauce", components=None),
    "mock-contact": ingredient("mock-contact", cross_contact=frozenset({"mock-allergen"})),
    "mock-unknown-contact": ingredient("mock-unknown-contact", cross_contact=None),
}


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.data = read_json(EXAMPLE.read_text(encoding="utf-8"))
        self.original = recipe_from_dict(self.data["original"])
        self.spec = instructions_from_dict(self.data["instructions"])
        self.assertEqual(self.data["data_kind"], "simulated")

    def calculate(self, recipe):
        side = "original" if recipe == self.original else "adjusted"
        return SodiumEvidence(**self.data["sodium_evidence"][side])

    def adjusted(self, *names, steps=()):
        return self.data["adjusted"] | {
            "ingredients": [
                {"name": name, "amount": "10 g", "grams": 10, "amount_source": SOURCE} for name in names
            ],
            "steps": steps,
        }

    def verify(self, output, indexes=None, **overrides):
        spec = self.spec if indexes is None else replace(self.spec, rules=tuple(self.spec.rules[i] for i in indexes))
        options = {"lookup": CATALOG.get, "calculate_sodium": self.calculate} | overrides
        return verify(self.original, output, spec, **options)

    def test_reuses_contract_and_all_rules_pass(self):
        result = self.verify(to_json(self.data["adjusted"]))
        self.assertIs(result.status, Status.PASS)
        self.assertEqual(len(result.rules), 6)
        self.assertTrue(all(rule.evidence and rule.reason for rule in result.rules))
        self.assertIn("보장하지 않습니다", result.rules[1].reason)

    def test_forbidden_direct_component_and_unknown(self):
        for name, expected in (("mock-sugar", Status.FAIL), ("mock-sauce", Status.FAIL),
                               ("mock-unknown-sauce", Status.UNKNOWN), ("not-in-catalog", Status.UNKNOWN),
                               ("mock-tofu", Status.PASS)):
            with self.subTest(name):
                result = self.verify(self.adjusted(name), (0,))
                self.assertIs(result.status, expected)
                if name == "mock-sauce":
                    self.assertIn("mock-sauce → mock-mix → mock-sugar", result.rules[0].evidence[0])

    def test_allergen_nested_contact_and_unknown(self):
        for name, status in (("mock-sauce", Status.FAIL), ("mock-contact", Status.FAIL),
                             ("mock-unknown-contact", Status.UNKNOWN), ("mock-unknown-sauce", Status.UNKNOWN)):
            with self.subTest(name):
                self.assertIs(self.verify(self.adjusted(name), (1,)).status, status)
        composition_only = replace(self.spec, rules=(replace(self.spec.rules[1], check_cross_contact=False),))
        self.assertIs(verify(self.original, self.adjusted("mock-unknown-contact"), composition_only,
                             lookup=CATALOG.get).status, Status.PASS)

    def test_unreviewed_steps_cannot_confirm_absence(self):
        draft = self.adjusted("mock-tofu", steps=("모의 조리 단계",))
        self.assertIs(self.verify(draft, (0,)).status, Status.UNKNOWN)
        self.assertIs(self.verify(draft, (0,), output_reviewed_steps=("mock-sugar",)).status, Status.FAIL)
        self.assertIs(self.verify(draft, (0,), output_reviewed_steps=()).status, Status.PASS)

    def test_replacement_exact_and_category(self):
        self.assertIs(self.verify(self.adjusted("mock-sweetener", "mock-tofu-alias"), (2, 3)).status, Status.PASS)
        for names, indexes in ((("mock-sugar", "mock-sweetener"), (2,)),
                               (("mock-tofu",), (2,)), (("mock-sweetener",), (3,))):
            self.assertIs(self.verify(self.adjusted(*names), indexes).status, Status.FAIL)
        self.assertIs(self.verify(self.adjusted("mock-unknown-sauce", "mock-sweetener"), (2,)).status, Status.UNKNOWN)

    def test_existing_substitute_needs_an_increase(self):
        original = recipe_from_dict(self.adjusted("mock-meat", "mock-tofu"))
        spec = replace(self.spec, rules=(self.spec.rules[3],))
        output = self.adjusted("mock-tofu-alias")
        self.assertIs(verify(original, output, spec, lookup=CATALOG.get).status, Status.FAIL)
        output["ingredients"][0]["grams"] = 11
        self.assertIs(verify(original, output, spec, lookup=CATALOG.get).status, Status.PASS)

    def test_sodium_missing_unreliable_over_limit_and_basis(self):
        for compute, status, code in (
            (lambda _: None, Status.UNKNOWN, "sodium_evidence_missing"),
            (lambda _: SodiumEvidence(100, "mg/100g", "MOCK-COOKED", ""), Status.UNKNOWN, "sodium_evidence_missing"),
            (lambda _: SodiumEvidence(100, "mg/serving", "MOCK-COOKED", SOURCE), Status.UNKNOWN, "sodium_basis_mismatch"),
            (lambda _: SodiumEvidence(100, "mg/100g", "MOCK-RAW", SOURCE), Status.UNKNOWN, "sodium_basis_mismatch"),
            (lambda _: SodiumEvidence(350, "mg/100g", "MOCK-COOKED", SOURCE), Status.FAIL, "sodium_over_limit"),
        ):
            with self.subTest(code):
                result = self.verify(self.data["adjusted"], (4, 5), calculate_sodium=compute)
                self.assertIs(result.status, status)
                self.assertEqual({rule.code for rule in result.rules}, {code})
        result = self.verify(self.data["adjusted"] | {"sodium_mg_per_100g": 0}, (4,), calculate_sodium=lambda _: None)
        self.assertIs(result.status, Status.UNKNOWN)

    def test_conflicting_rules_and_precedence(self):
        replacement = self.spec.rules[2]
        conflict = Rule("forbid-substitute", "forbid_ingredient", subject_id=replacement.replacement_id)
        data_gap = self.spec.rules[4]
        result = verify(self.original, self.adjusted("mock-sweetener"),
                        replace(self.spec, rules=(replacement, conflict, data_gap)), lookup=CATALOG.get)
        self.assertIs(result.status, Status.FAIL)
        self.assertEqual([rule.status for rule in result.rules], [Status.PASS, Status.FAIL, Status.UNKNOWN])

    def test_invalid_output_is_a_model_failure_missing_output_is_unknown(self):
        for output in ("", "{malformed", {"recipe_id": "MOCK-RECIPE-001"}, self.adjusted()):
            result = self.verify(output)
            self.assertEqual((result.status, result.output_status), (Status.FAIL, "invalid"))
            self.assertTrue(all(rule.status is Status.UNKNOWN for rule in result.rules))
        self.assertEqual(self.verify(None).output_status, "missing")
        self.assertIs(self.verify(None).status, Status.UNKNOWN)
        with self.assertRaises(ValueError):
            verify(replace(self.original, recipe_id="wrong"), self.data["adjusted"], self.spec)

    def test_comparison_rates_and_matched_denominators(self):
        rows = []
        for label, baseline, tuned in (
            ("both-known", self.adjusted("mock-sugar"), self.adjusted("mock-tofu")),
            ("one-unknown", None, self.adjusted("mock-tofu")),
            ("invalid-output", "{broken", self.adjusted("mock-tofu")),
            ("unpaired", self.adjusted("mock-tofu"), None),
        ):
            spec = replace(self.spec, request_id=label, rules=(self.spec.rules[0],))
            rows.append(ModelCase("baseline_llm", "simulated", verify(self.original, baseline, spec, lookup=CATALOG.get)))
            if label != "unpaired":
                rows.append(ModelCase("fine_tuned_llm", "simulated", verify(self.original, tuned, spec, lookup=CATALOG.get)))
        report = compare_models(rows)
        self.assertEqual((report["matched_pairs"], report["comparable_pairs"]), (3, 2))
        baseline = report["models"]["baseline_llm"]
        self.assertEqual(baseline["all_requests"]["coverage_pct"], 75)
        self.assertAlmostEqual(baseline["all_requests"]["adherence_pct"], 100 / 3)
        self.assertEqual(baseline["paired_requests"]["adherence_pct"], 0)
        self.assertEqual(baseline["by_rule_type"]["forbid_ingredient"]["adherence_pct"], 50)
        self.assertEqual(report["models"]["fine_tuned_llm"]["paired_requests"]["adherence_pct"], 100)

    def test_comparison_rejects_different_rules_units_versions_and_provenance(self):
        result = self.verify(self.data["adjusted"], (4,))
        baseline = ModelCase("baseline_llm", "simulated", result)
        for altered, kind in (
            (replace(result.instructions, rule_version="v2"), "simulated"),
            (replace(result.instructions, rules=(replace(result.instructions.rules[0], unit="mg/serving"),)), "simulated"),
            (result.instructions, "observed"),
        ):
            other = ModelCase("fine_tuned_llm", kind, replace(result, instructions=altered))
            with self.assertRaises(ValueError):
                compare_models([baseline, other])
        with self.assertRaises(ValueError):
            compare_models([baseline, baseline])

    def test_rule_validation(self):
        for rule in (
            {"rule_id": "unknown", "kind": "unknown"},
            asdict(self.spec.rules[0]) | {"subject_id": ""},
            asdict(self.spec.rules[1]) | {"check_cross_contact": "false"},
            asdict(self.spec.rules[5]) | {"limit": 101},
            asdict(self.spec.rules[4]) | {"unit": "g"},
        ):
            with self.subTest(rule), self.assertRaises(ValueError):
                instructions_from_dict(self.data["instructions"] | {"rules": [rule]})
