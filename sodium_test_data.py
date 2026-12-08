"""새우볶음밥의 저나트륨 기능 확인용 테스트 데이터입니다."""

from dataclasses import replace

from contracts import RecipeDraft, TasteVector


TEST_RECIPE_ID = "demo-shrimp-rice"
# 기능 검증용으로 정한 임의의 수치입니다. 실제 성분표와 무관합니다.
TEST_SODIUM_MG_PER_100G = {
    "밥": 100, "손질 새우": 100, "마늘": 100, "대파": 100, "식용유": 100,
    "굴소스": 8_475, "저염 굴소스": 1_775, "표고버섯 가루": 100,
}


def with_test_sodium(recipe: RecipeDraft, taste: TasteVector) -> TasteVector:
    if recipe.recipe_id != TEST_RECIPE_ID or any(
        item.name not in TEST_SODIUM_MG_PER_100G for item in recipe.ingredients
    ):
        return replace(taste, sodium_mg_per_100g=None)
    weight = sum(item.grams for item in recipe.ingredients)
    sodium = sum(item.grams * TEST_SODIUM_MG_PER_100G[item.name] for item in recipe.ingredients)
    return replace(taste, sodium_mg_per_100g=sodium / weight if weight > 0 else None)
