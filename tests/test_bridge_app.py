import json
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class BridgeAppTests(unittest.TestCase):
    """tastefit_bridge.py와 tastefit_bundle.json이 있을 때 실제 자료로 화면이 끝까지 도는지 확인합니다."""

    def test_real_data_slider_and_request(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox[1].options), 10)  # 시연 레시피 10개
        app.button[0].click().run()  # 슬라이더 기본값(짠맛 -20%, 감칠맛 +20%)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state.recipe_results), 1)

        app.radio[0].set_value("자연어").run()
        app.text_area[0].input("조금 덜 짜게")  # 폼 안의 입력은 제출과 함께 보냅니다
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("짠맛 -15%" in caption.value for caption in app.caption))

        app.text_area[0].input("맛있게 해 줘")  # 규칙으로 못 읽는 요청은 안내 문구
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("바꿀 맛을 찾지 못했어요" in warning.value for warning in app.warning))

    def test_llm_picks_and_calculator_sets_amounts(self):
        """LLM 서버 없이 확인합니다: 가짜 LLM이 재료를 고르면 최적화기가 그 재료로 양을 정하고, 고른 재료가 화면에 나옵니다."""

        class StubLLM:
            def chat(self, system, user, max_tokens=600, schema=None, history=()):
                if schema and "change" in schema.get("properties", {}):
                    names = schema["properties"]["change"]["items"]["enum"]
                    pick = ["된장"] if "된장" in names else names[:1]  # 첫 시연 레시피(봄주먹밥)에서 짠맛을 내는 양념
                    return json.dumps({"change": pick, "reason": "짠맛을 내는 양념이라서요."}, ensure_ascii=False)
                return ""  # 글 다듬기는 답이 없으면 틀 문장을 씁니다

        with patch("tastefit_bridge.LLM.from_env", return_value=StubLLM()):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.radio[0].set_value("자연어").run()
            app.text_area[0].input("조금 덜 짜게")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            (note,) = app.session_state.recipe_notes.values()
            self.assertEqual(note["info"]["picked"], ["된장"])
            self.assertEqual(note["info"]["path"], "llm")
            self.assertFalse(note["issues"])
            self.assertTrue(any("LLM이 고른 재료" in caption.value for caption in app.caption))

    def test_calculator_result_goes_back_to_llm(self):
        """고른 재료가 검사에 떨어지면 계산기 결과를 LLM에 돌려주고, LLM이 다시 고른 재료를 씁니다."""
        from optimizer import rebalance
        from tastefit_bridge import Bridge

        class StubLLM:
            def __init__(self):
                self.histories = []

            def chat(self, system, user, max_tokens=600, schema=None, history=()):
                self.histories.append(list(history))
                names = schema["properties"]["change"]["items"]["enum"]
                pick = ["된장"] if history else [name for name in names if "참깨" in name][:1]  # 처음에는 짠맛과 상관없는 재료
                return json.dumps({"change": pick, "reason": "시험"}, ensure_ascii=False)

        llm = StubLLM()
        bridge = Bridge.load(str(Path(APP).with_name("tastefit_bundle.json")), llm=llm)
        recipe = next(r for r in bridge.recipes(demo=True) if r.name == "봄주먹밥")
        result, info = bridge.solve(recipe, bridge.parse_request("조금 덜 짜게", recipe), rebalance)
        self.assertEqual([t["picked"] for t in info["tries"]], [["참깨"], ["된장"]])
        self.assertGreater(info["tries"][0]["violations"][0], 0)  # 참깨로는 요청한 짠맛을 못 맞춤
        self.assertEqual(info["tries"][1]["violations"][0], 0)
        feedback = llm.histories[1][-1]["content"]
        self.assertIn("[계산기 결과] 네가 고른 재료(참깨)", feedback)
        self.assertIn("목표에 못 미침", feedback)
        self.assertIn("계산기 도움말: 짠맛은 주로 된장(", feedback)  # 못 맞춘 맛이 어느 재료에서 나오는지 알려 줍니다
        self.assertEqual((info["path"], info["picked"]), ("llm", ["된장"]))
        self.assertLess(next(i.grams for i in result.ingredients if i.name == "된장"), 14)


if __name__ == "__main__":
    unittest.main()
