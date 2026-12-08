import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
