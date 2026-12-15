"""CPU tests for ToolFT v3 reward, grouped rollouts and evaluation selection."""

import importlib.util
import json
import math
import multiprocessing
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

from eval_v3_vllm import attach_d2_flags, best_candidate, require_difficulty_flags
from train_v3_hard_grpo_h100 import (
    GROUP, WORKERS, Score, normalized_advantages, reward_for_result, rollout_items, score_job, update_policy,
)
from train_v3_sft_h100 import encode_turns
from v3_common import Grader, grade_call, greedy_retries, passed, protocol_module, unnecessary, validation_metrics


def result(*, ok=True, shape=0.20, error=None, culinary=True, dilution=False, concentration=False,
           replace=False, needed=True, reported=None, call=None, feedback="새로운 호출을 생성하세요."):
    return SimpleNamespace(
        grade={"pass": ok, "shape": shape}, passed=ok if reported is None else reported,
        error=error, culinary_ok=culinary, dilution=dilution, concentration=concentration,
        used_replace=replace, replace_needed=needed, call=call, feedback=feedback,
    )


class RewardTests(unittest.TestCase):
    def reward(self, scored, d2=True, excess=0.0):
        return reward_for_result({"is_d2_solvable": d2}, scored, lambda _: excess)

    def test_shape_and_replacement_penalty(self):
        self.assertAlmostEqual(self.reward(result(replace=True)), 0.72)
        self.assertAlmostEqual(self.reward(result(replace=True), d2=False), 0.97)
        self.assertAlmostEqual(self.reward(result(shape=2.0)), 0.85)

    def test_unneeded_swap_is_penalized_even_on_hard_cases(self):
        self.assertTrue(unnecessary({"is_d2_solvable": False}, result(replace=True, needed=False)))
        self.assertFalse(unnecessary({"is_d2_solvable": False}, result(replace=True, needed=True)))
        self.assertAlmostEqual(self.reward(result(replace=True, needed=False), d2=False), 0.72)

    def test_dilution_gets_no_positive_reward(self):
        # A diluting numeric pass must not out-score an honest near miss (<= 0.15).
        diluted = result(replace=True, dilution=True)
        self.assertFalse(passed(diluted))
        self.assertEqual(self.reward(diluted), 0.0)
        self.assertEqual(self.reward(result(dilution=True), d2=False), 0.0)

    def test_concentration_gets_no_positive_reward(self):
        concentrated = result(concentration=True)
        self.assertFalse(passed(concentrated))
        self.assertEqual(self.reward(concentrated), 0.0)

    def test_valid_failure_shape_is_bounded(self):
        self.assertAlmostEqual(self.reward(result(ok=False), excess=0.4), 0.09)
        self.assertEqual(self.reward(result(ok=False), excess=1.25), 0.0)
        self.assertEqual(self.reward(result(ok=False), excess=math.inf), 0.0)
        self.assertEqual(self.reward(result(ok=False, dilution=True)), 0.0)

    def test_culinary_reject_gets_no_failed_shaping(self):
        self.assertEqual(self.reward(result(ok=False, culinary=False)), 0.0)
        flagged_numeric_pass = result(ok=True, culinary=False, replace=True)
        self.assertFalse(passed(flagged_numeric_pass))
        self.assertAlmostEqual(self.reward(flagged_numeric_pass), 0.12)
        self.assertEqual(self.reward(result(ok=False, culinary=False, error="culinary_context",
                                            shape=None)), -0.60)

    def test_invalid_call_cannot_claim_pass(self):
        for error in ("json", "schema", "unknown_adjust"):
            with self.subTest(error=error):
                scored = result(error=error, reported=True, ok=True)
                self.assertFalse(passed(scored))
                self.assertEqual(self.reward(scored), -0.30)
        self.assertEqual(self.reward(result(ok=False, shape=None, error="no_solution")), 0.0)

    def test_invented_swap_gets_the_strongest_invalid_penalty(self):
        # v3.1: a pair outside the shown candidates (the v3 retry hallucination) scores below
        # other invalid calls (-0.30) and calculator misses (0.0).
        scored = result(error="unknown_replace", reported=True, ok=True)
        self.assertFalse(passed(scored))
        self.assertEqual(self.reward(scored), -0.50)

    def test_reward_uses_protocol_pass_signal(self):
        self.assertAlmostEqual(self.reward(result(ok=False, reported=True)), 0.97)
        self.assertFalse(passed(result(ok=True, reported=False)))
        self.assertAlmostEqual(self.reward(result(ok=True, reported=False)), 0.15)


class RolloutTests(unittest.TestCase):
    def test_group_population_std_and_ties(self):
        self.assertIsNone(normalized_advantages([0.2] * GROUP))
        expected = 0.5 / (0.5 + 1e-6)
        self.assertEqual(normalized_advantages([0.0, 1.0] * (GROUP // 2)),
                         [-expected, expected] * (GROUP // 2))

    def test_rollout_keeps_hf_group_order_and_masks_prefix(self):
        answers = [[20 + i, 1] for i in range(2 * GROUP)]
        rewards = [Score(0.2, False, False, False, False)] * GROUP + [
            Score(float(i % 2), bool(i % 2), bool(i % 2), False, False) for i in range(GROUP)
        ]
        active, tied = rollout_items(
            [{}, {}], ["x"] * (2 * GROUP), [[3, 4], [5]], answers, rewards,
        )
        self.assertEqual(tied, 1)
        self.assertEqual(len(active), GROUP)
        self.assertEqual(active[0], (([5, 20 + GROUP, 1], [-100, 20 + GROUP, 1]), 2, -0.5 / (0.5 + 1e-6)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "native PPO test uses pre-existing CPU PyTorch")
class PPOTests(unittest.TestCase):
    def test_second_ppo_pass_uses_frozen_old_policy_and_reference(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Parameter(torch.tensor(0.0))
                self.lm_head = torch.nn.Linear(2, 4, bias=False)
                self.lm_head.weight.requires_grad_(False)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.tensor([[0., 0.], [1., 0.], [-1., 0.], [0., 0.]]))
                self.enabled = True
                self.forward_modes = []

            def get_base_model(self):
                return self

            def model(self, input_ids, **kwargs):
                self.forward_modes.append((self.training, self.enabled, self.adapter.item()))
                hidden = torch.zeros((*input_ids.shape, 2))
                if self.enabled:
                    hidden[:, :, 0] += self.adapter
                return SimpleNamespace(last_hidden_state=hidden)

            @contextmanager
            def disable_adapter(self):
                self.enabled = False
                try:
                    yield
                finally:
                    self.enabled = True

        model = Model()
        optimizer = torch.optim.SGD([model.adapter], lr=0.5)
        active = [(([3, 1], [-100, 1]), 1, 1.0), (([3, 2], [-100, 2]), 1, -1.0)]
        stats = update_policy(model, optimizer, active, microbatch=2, pad_id=0, passes=2)
        self.assertEqual(model.forward_modes[:3], [(False, True, 0.0), (False, False, 0.0), (True, True, 0.0)])
        self.assertEqual(model.forward_modes[3][:2], (True, True))
        self.assertGreater(model.forward_modes[3][2], 0.0)
        self.assertEqual(stats["clip_fraction"], 1.0)
        self.assertGreater(stats["kl"], 0.0)

        single = Model()
        stats = update_policy(single, torch.optim.SGD([single.adapter], lr=0.5), active, microbatch=2, pad_id=0)
        # One pass: reference snapshot only, then a single train forward with ratio 1.
        self.assertEqual(single.forward_modes, [(False, False, 0.0), (True, True, 0.0)])
        self.assertEqual(stats["clip_fraction"], 0.0)
        self.assertEqual(stats["skipped_nonfinite"], 0)

    def test_nonfinite_update_is_skipped(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Parameter(torch.tensor(0.0))
                self.lm_head = torch.nn.Linear(2, 4, bias=False)

            def get_base_model(self):
                return self

            def model(self, input_ids, **kwargs):
                hidden = torch.zeros((*input_ids.shape, 2)) + self.adapter * float("nan")
                return SimpleNamespace(last_hidden_state=hidden)

            @contextmanager
            def disable_adapter(self):
                yield

        model = Model()
        stats = update_policy(model, torch.optim.SGD([model.adapter], lr=0.5),
                              [(([3, 1], [-100, 1]), 1, 1.0), (([3, 2], [-100, 2]), 1, -1.0)], microbatch=2, pad_id=0)
        self.assertEqual(stats["skipped_nonfinite"], 1)
        self.assertEqual(model.adapter.item(), 0.0)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "request"}]

    def test_sft_masks_failed_assistant_and_labels_final_turn_only(self):
        class Tokenizer:
            eos_token_id = 1

            def apply_chat_template(self, messages, **kwargs):
                assert kwargs["enable_thinking"] is False
                assert messages[-1]["role"] == "user"
                return " ".join(m["content"] for m in messages)

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[ord(word[0]) for word in text.split()] for text in texts]}

        messages = [*self.messages, {"role": "assistant", "content": "A"},
                    {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "B"}]
        targets = encode_turns(Tokenizer(), [{"recipe_id": 1, "messages": messages}])
        self.assertEqual(targets, [([115, 114, 65, 102, 66, 1], [-100, -100, -100, -100, 66, 1])])

    def test_retry_and_validation_replacement_penalty(self):
        cases = [
            {"recipe_id": 1, "messages": self.messages, "is_d2_solvable": True},
            {"recipe_id": 2, "messages": self.messages, "is_d2_solvable": False},
        ]
        replies = iter([["replace", "failed"], ["pass"]])

        def generate(messages):
            if len(messages) == 1:
                self.assertEqual(messages[0][-2:], [
                    {"role": "assistant", "content": "failed"},
                    {"role": "user", "content": "새로운 호출을 생성하세요."},
                ])
            return next(replies)

        def grade(case, text, **kwargs):
            self.assertEqual(kwargs, {"precision": "v3", "enforce_context": True})
            return result(ok=text != "failed", replace=text in {"replace", "failed"})

        cases[1]["is_d2_solvable"] = True
        attempts = greedy_retries(cases, generate, SimpleNamespace(apply_call=grade), retries=1)
        self.assertEqual(validation_metrics(cases, attempts), {
            "n": 2, "r0_pass": 1, "r01_pass": 2, "unnecessary_replace_passes": 1,
            "r0_numeric_pass": 1, "r01_numeric_pass": 2, "dilution_attempts": 0,
            "concentration_attempts": 0,
            "unnecessary_replace_attempts": 2, "unknown_replace_attempts": 0, "retry_attempts": 1,
            "selection_score": 1.50,
        })

    def test_numeric_concentration_pass_retries_without_claiming_acceptance(self):
        case = {"recipe_id": 1, "messages": self.messages}
        replies = iter([["concentrated"], ["adjusted"]])

        def generate(messages):
            if len(messages[0]) > 2:
                self.assertIn("농축", messages[0][-1]["content"])
                # v3.1: the retry line restates the candidates read from this conversation.
                self.assertTrue(messages[0][-1]["content"].endswith("다음 호출[후보:request]"))
            return next(replies)

        def grade(_case, text, **kwargs):
            return result(concentration=text == "concentrated", feedback="")

        protocol = SimpleNamespace(apply_call=grade, next_call_line=lambda shown: f"다음 호출[{shown}]",
                                   candidates_from_messages=lambda messages, default=None: f"후보:{messages[1]['content']}")
        attempts = greedy_retries([case], generate, protocol, retries=1)
        metrics = validation_metrics([case], attempts)
        self.assertEqual((metrics["r0_pass"], metrics["r0_numeric_pass"], metrics["r01_pass"],
                          metrics["concentration_attempts"]), (0, 1, 1, 1))

    def test_bon_prioritizes_accepted_call_then_avoids_unnecessary_replace(self):
        candidates = [
            ("near", result(ok=False, culinary=False, call="near")),
            ("replace", result(replace=True, shape=0.01, call="replace")),
            ("adjust", result(shape=0.3, call="adjust")),
            ("duplicate", result(shape=0.3, call="adjust")),
        ]
        protocol = SimpleNamespace(call_key=lambda call: call, excess=lambda _: 0.0)
        self.assertEqual(best_candidate({"is_d2_solvable": True}, candidates, protocol), 2)
        self.assertEqual(best_candidate({"is_d2_solvable": False}, candidates, protocol), 1)

    def test_oracle_d2_flags_join_by_request_and_keep_explicit_test_flags(self):
        recipe = {"recipe_id": 10, "taste": "salty"}
        reduction = recipe | {"goal": -0.2}
        increase = recipe | {"goal": 0.2}
        explicit = {**reduction, "is_d2_solvable": False}
        attach_d2_flags([reduction, increase, explicit], {"test_mfds": [
            reduction | {"recipe_id": "10", "d2_pass": True},
            increase | {"recipe_id": "10", "d2_pass": False},
        ]})
        self.assertIs(reduction["is_d2_solvable"], True)
        self.assertIs(increase["is_d2_solvable"], False)
        self.assertIs(explicit["is_d2_solvable"], False)

    def test_eval_refuses_cases_without_difficulty_flags(self):
        # v3.1: v3_1_audit D2/Hard counters would silently read 0 without oracle flags.
        flagged = {"recipe_id": 1, "taste": "salty", "goal": -0.3, "is_d2_solvable": True, "is_d3_solvable": True}
        require_difficulty_flags([flagged], "oracle.json")
        with self.assertRaises(ValueError):
            require_difficulty_flags([flagged, {"recipe_id": 2, "taste": "salty", "goal": -0.3}], "oracle.json")


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
                     "real protocol test uses the pre-existing NumPy/SciPy environment")
class ProtocolTests(unittest.TestCase):
    def test_real_calculator_pass_malformed_and_culinary_rejection(self):
        p = protocol_module()
        case = {
            "recipe_id": "cpu-test", "title": "김치", "taste": "salty", "goal": -0.2,
            "request": "짠맛 감소", "items": [{"name": "물", "grams": 100.0}, {"name": "소금", "grams": 5.0}],
            "is_d2_solvable": True,
        }
        valid_text = json.dumps({"adjust": ["소금"], "add": None, "replace": None})
        malformed_text = '{"adjust":[],"adjust":[],"add":null}'
        reject_text = json.dumps({
            "adjust": [], "add": None, "replace": {"from": "소금", "to": "저염소금"},
        })
        approved = grade_call(p, case, valid_text)
        self.assertTrue(passed(approved))
        reward = reward_for_result(case, approved, p.excess)
        self.assertGreater(reward, 0.95)
        malformed = grade_call(p, case, malformed_text)
        self.assertEqual(malformed.error, "json")
        self.assertEqual(reward_for_result(case, malformed, p.excess), -0.30)
        rejected = grade_call(p, case, reject_text)
        self.assertEqual(rejected.error, "culinary_context")
        self.assertFalse(passed(rejected))
        self.assertEqual(reward_for_result(case, rejected, p.excess), -0.60)
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
            scores = list(pool.map(score_job, [(case, text) for text in (valid_text, malformed_text, reject_text)]))
        self.assertEqual(scores, [
            Score(reward, True, True, False, False),
            Score(-0.30, False, False, False, False),
            Score(-0.60, False, False, False, False),
        ])


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
                     "real protocol test uses the pre-existing NumPy/SciPy environment")
class AuditRuleTests(unittest.TestCase):
    """Rules added by the pre-H100 audit (2026-12-10)."""

    def setUp(self):
        self.p = protocol_module()

    def case(self, title, taste, goal, items):
        return {"recipe_id": "audit", "title": title, "taste": taste, "goal": goal, "request": "요청",
                "items": [{"name": n, "grams": g} for n, g in items], "is_d2_solvable": False}

    def call(self, src, dst, adjust=(), add=None):
        return json.dumps({"adjust": list(adjust), "add": add, "replace": {"from": src, "to": dst}},
                          ensure_ascii=False)

    def test_low_sodium_swap_cannot_serve_a_saltier_request(self):
        case = self.case("감자국", "salty", 0.3, [("물", 400.0), ("감자", 150.0), ("소금", 2.0)])
        self.assertEqual(grade_call(self.p, case, self.call("소금", "저염소금")).error, "culinary_context")
        lower = dict(case, goal=-0.3)
        self.assertNotEqual(grade_call(self.p, lower, self.call("소금", "저염소금")).error, "culinary_context")

    def test_missing_sugar_and_title_identity_block_swaps(self):
        braise = self.case("고등어조림", "sweet", 0.15, [("고등어", 200.0), ("맛술", 15.0), ("간장", 15.0),
                                                     ("설탕", 3.0), ("물", 150.0)])
        self.assertEqual(grade_call(self.p, braise, self.call("맛술", "청주")).error, "culinary_context")
        salad = self.case("양배추샐러드", "sweet", -0.15, [("양배추", 200.0), ("마요네즈", 30.0), ("설탕", 4.0)])
        self.assertEqual(grade_call(self.p, salad, self.call("양배추", "오이")).error, "culinary_context")
        tofu = self.case("순두부찌개", "sweet", -0.15, [("순두부", 300.0), ("고춧가루", 5.0), ("간장", 10.0), ("물", 300.0)])
        self.assertEqual(grade_call(self.p, tofu, self.call("순두부", "두부")).error, "culinary_context")

    def test_replacement_is_material_and_necessity_is_reported(self):
        stew = self.case("된장찌개", "salty", -0.3, [("물", 400.0), ("된장", 30.0), ("두부", 150.0), ("애호박", 80.0)])
        swapped = grade_call(self.p, stew, self.call("된장", "저염된장"))
        self.assertTrue(passed(swapped), swapped)
        self.assertTrue(swapped.used_replace)
        self.assertGreaterEqual(swapped.alpha, 0.10 - 1e-9)
        self.assertGreater(swapped.replaced_grams, max(0.1, 0.02 * 30.0))
        # Cutting doenjang alone also cuts umami (>5%), so the low-sodium swap is necessary here.
        plain = grade_call(self.p, stew, json.dumps({"adjust": ["된장"], "add": None, "replace": None}))
        self.assertFalse(passed(plain))
        self.assertTrue(swapped.replace_needed)
        self.assertFalse(unnecessary({"is_d2_solvable": False}, swapped))
        # Water-only dilution room: a stew whose salt alone carries saltiness needs no swap.
        salted = self.case("감자국", "salty", -0.3, [("물", 400.0), ("감자", 150.0), ("소금", 3.0)])
        optional = grade_call(self.p, salted, self.call("소금", "저염소금"))
        self.assertTrue(passed(optional), optional)
        self.assertFalse(optional.replace_needed)
        self.assertTrue(unnecessary({"is_d2_solvable": False}, optional))

    def test_parallel_grader_matches_sequential(self):
        case = self.case("된장찌개", "salty", -0.3, [("물", 400.0), ("된장", 30.0), ("두부", 150.0)])
        texts = [self.call("된장", "저염된장"), json.dumps({"adjust": ["된장"], "add": None, "replace": None}),
                 "not json", self.call("두부", "연두부", ["된장"])] * 3
        sequential = [grade_call(self.p, case, text) for text in texts]
        with Grader(self.p, 2) as grader:
            parallel = grader([(case, text) for text in texts])
        self.assertEqual([(r.error, r.passed, r.items, r.replace_needed) for r in sequential],
                         [(r.error, r.passed, r.items, r.replace_needed) for r in parallel])


# mfds_test recipe 40 (sweet -30%): v3 passed 우유 100 g -> 우유 100 g + 무가당두유 20 g ([ADD_ONLY]).
ADD_ONLY_CASE = json.loads(
    '{"recipe_id":"40","title":"호박 고구마 스프","taste":"sweet","goal":-0.3,"request":"요청","is_d2_solvable":false,'
    '"items":[{"name":"고구마","grams":70.0},{"name":"단호박","grams":30.0},{"name":"우유","grams":100.0},'
    '{"name":"설탕","grams":2.0},{"name":"물","grams":50.0}],'
    '"components":{"고구마":[8.0,9.83,0.0,0.0,0.0,0.0,true],"단호박":[0.0,4.74,0.0,0.0,0.0,0.0,true],'
    '"물":[0.0,0.0,0.0,0.0,0.0,0.0,true],"설탕":[0.0,99.9,0.0,0.0,0.0,0.0,true],'
    '"소금":[38758.0,0.0,0.0,0.0,0.0,0.0,true],"식초":[2.0,0.0,0.0,0.0,0.0,5.0,true],'
    '"우유":[40.0,4.81,0.0,0.0,0.0,0.0,true],"표고버섯가루":[13.0,9.0,1060.0,0.0,150.0,0.0,true],'
    '"저염소금":[13300,0,0.0,0.0,0.0,0.0,true],"올리고당":[0,30.63,0.0,0.0,0.0,0.0,true],'
    '"애호박":[0,2.43,0.0,0.0,0.0,0.0,true],"레몬즙":[2,0.97,0.0,0.0,0.0,4.8,true],'
    '"무가당두유":[64,0.7,0.0,0.0,0.0,0.0,true]}}')


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
                     "real protocol test uses the pre-existing NumPy/SciPy environment")
class V31Tests(unittest.TestCase):
    """v3.1 fixes from NEXT_V3_1_FIXES.md (Exp 02 post-hoc audit)."""

    def setUp(self):
        self.p = protocol_module()

    def case(self, title, taste, goal, items):
        return {"recipe_id": "v31", "title": title, "taste": taste, "goal": goal, "request": "요청",
                "items": [{"name": n, "grams": g} for n, g in items], "is_d2_solvable": True}

    def test_prompts_have_no_copyable_placeholder(self):
        stew = self.case("된장찌개", "salty", -0.3, [("물", 400.0), ("된장", 30.0), ("두부", 150.0)])
        system, user = self.p.messages_for_v3(stew)
        for text in (system["content"], user["content"], self.p.next_call_line(""), self.p.next_call_line("간장→저염간장")):
            self.assertNotIn('"대체재료"', text)
        self.assertIn("대체 가능 후보가 없음이면 replace는 항상 null", system["content"])
        self.assertTrue(user["content"].endswith("\n대체 가능 후보: 된장→저염된장"))

    def test_retry_line_restates_candidates_or_demands_null(self):
        invented = json.dumps({"adjust": [], "add": None, "replace": {"from": "감자", "to": "대체재료"}},
                              ensure_ascii=False)
        empty = self.case("감자국", "sweet", -0.3, [("물", 400.0), ("감자", 150.0), ("양파", 50.0), ("소금", 2.0)])
        first = self.p.messages_for_v3(empty)
        self.assertEqual(self.p.candidates_from_messages(first), "")
        result_empty = grade_call(self.p, empty, invented)
        self.assertEqual(result_empty.error, "unknown_replace")
        self.assertEqual(result_empty.feedback.splitlines()[-1], self.p.next_call_line(""))
        self.assertIn("대체 가능 후보: 없음 (replace는 반드시 null)", result_empty.feedback)
        stew = self.case("된장찌개", "salty", -0.3, [("물", 400.0), ("된장", 30.0), ("두부", 150.0)])
        miss = grade_call(self.p, stew, json.dumps({"adjust": ["두부"], "add": None, "replace": None}))
        self.assertFalse(miss.passed)
        self.assertEqual(miss.feedback.splitlines()[-1], self.p.next_call_line("된장→저염된장"))
        self.assertNotIn("반드시 null", miss.feedback)

    def test_swap_must_cut_the_source(self):
        m = self.p.M
        self.assertFalse(m.reduces_source(30.0, 30.0))
        self.assertFalse(m.reduces_source(30.0, 29.5))           # within the official 2% "unchanged" band
        self.assertTrue(m.reduces_source(30.0, 24.0, 10.0))
        self.assertFalse(m.reduces_source(100.0, 97.5, 30.0))    # 2.5 g cut for 30 g added: near add-only
        self.assertTrue(m.reduces_source(35.4, 24.5, 23.0))      # ood #618, accepted in the plan
        text = '{"adjust":["고구마","설탕"],"add":null,"replace":{"from":"우유","to":"무가당두유"}}'
        swapped = grade_call(self.p, ADD_ONLY_CASE, text)
        if swapped.passed:
            milk = sum(it["grams"] for it in swapped.items if it["name"] == "우유")
            self.assertTrue(m.reduces_source(100.0, milk, swapped.replaced_grams), (milk, swapped.replaced_grams))
            self.assertLess(milk, 98.0)

    def test_onion_radish_blocked_in_western_soup_and_fruit_dish(self):
        rule = self.p.catalog()["registry"]["양파", "무"]
        for title in ("사과스프", "양송이크림수프", "사과돼지고기조림"):
            dish = self.case(title, "sweet", -0.3, [("사과", 100.0), ("양파", 50.0), ("우유", 200.0)])
            self.assertFalse(self.p.context_compatible(rule, self.p.recipe_contexts(dish), dish), title)
        korean = self.case("감자국", "sweet", -0.3, [("물", 400.0), ("감자", 150.0), ("양파", 50.0)])
        self.assertTrue(self.p.context_compatible(rule, self.p.recipe_contexts(korean), korean))
        # Codex review: "포도" matched 포도씨유 (over-block) and a cream soup with a Korean name slipped by.
        oil = self.case("포도씨유 감자국", "sweet", -0.3, [("물", 400.0), ("감자", 150.0), ("양파", 50.0)])
        self.assertTrue(self.p.context_compatible(rule, self.p.recipe_contexts(oil), oil))
        cream = self.case("크림 감자국", "sweet", -0.3, [("물", 400.0), ("감자", 150.0), ("양파", 50.0)])
        self.assertFalse(self.p.context_compatible(rule, self.p.recipe_contexts(cream), cream))

    def test_only_pairs_listed_in_the_prompt_are_accepted(self):
        # v3 accepted any registered pair, so an unshown 9th candidate could pass and earn reward.
        dressing = self.case("간장드레싱", "salty", -0.3, [("간장", 30.0), ("꿀", 15.0), ("식초", 15.0), ("물", 50.0)])
        self.p.activate(dressing)
        ranked = self.p.eligible_pairs(dressing)
        self.assertGreaterEqual(len(ranked), 2, ranked)
        hidden = ranked[1]
        text = json.dumps({"adjust": [], "add": None, "replace": {"from": hidden["from"], "to": hidden["to"]}},
                          ensure_ascii=False)
        original = self.p.MAX_PROMPT_PAIRS
        try:
            self.p.MAX_PROMPT_PAIRS = 1
            self.assertNotIn(hidden["to"], self.p.messages_for_v3(dressing)[1]["content"].rsplit("\n", 1)[-1])
            self.assertEqual(grade_call(self.p, dressing, text).error, "unknown_replace")
            # The context-free CPU oracle still searches the whole catalog.
            self.assertNotEqual(self.p.apply_call(dressing, text, enforce_context=False).error, "unknown_replace")
        finally:
            self.p.MAX_PROMPT_PAIRS = original
        self.assertNotEqual(grade_call(self.p, dressing, text).error, "unknown_replace")


def run_tests():
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(case)
                              for case in (RewardTests, RolloutTests, PPOTests, FlowTests, ProtocolTests,
                                           AuditRuleTests, V31Tests))
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if run_tests() else 1)
