"""화면 시연용 모의 데이터입니다. 계수는 실제 영양 성분이나 관능 평가 수치를 나타내지 않습니다."""

from contracts import Axis, IngredientAmount, IngredientProfile, RebalanceResult, RecipeDraft, TasteVector, format_grams


def ingredient(name: str, grams: float) -> IngredientAmount:
    return IngredientAmount(name, format_grams(grams), grams, "모의 데이터")


ORIGINAL = RecipeDraft(
    "새우볶음밥",
    (ingredient("밥", 200), ingredient("손질 새우", 90), ingredient("마늘", 10),
     ingredient("대파", 15), ingredient("굴소스", 12), ingredient("식용유", 8)),
    ("식용유에 다진 마늘과 대파를 볶다가 새우를 넣고 익혀요.",
     "밥과 굴소스를 넣고 골고루 섞으며 볶아요."),
    recipe_id="demo-shrimp-rice",
)

CHICKEN = RecipeDraft(
    "닭가슴살 채소볶음밥",
    (ingredient("밥", 200), ingredient("닭가슴살", 100), ingredient("당근", 35),
     ingredient("대파", 15), ingredient("간장", 12), ingredient("식용유", 8)),
    ("잘게 썬 닭가슴살을 식용유에 충분히 익혀요.",
     "당근과 대파를 볶다가 밥과 간장을 넣어 고루 섞어요."),
    recipe_id="demo-chicken-rice",
)

MUSHROOM = RecipeDraft(
    "버섯볶음밥",
    (ingredient("밥", 200), ingredient("새송이버섯", 80), ingredient("양파", 35),
     ingredient("마늘", 8), ingredient("소금", 2), ingredient("식용유", 8)),
    ("식용유에 다진 마늘과 양파를 볶다가 잘게 썬 버섯을 넣어요.",
     "밥을 넣고 볶은 뒤 소금으로 간을 맞춰요."),
    recipe_id="demo-mushroom-rice",
)

BI_BIM_BAP = RecipeDraft(
    "소고기 비빔밥",
    (ingredient("밥", 200), ingredient("소고기", 70), ingredient("시금치", 40),
     ingredient("당근", 35), ingredient("고추장", 18), ingredient("참기름", 5)),
    ("채소를 익히고 잘게 썬 소고기를 볶아요.",
     "밥에 채소와 소고기를 얹고 고추장과 참기름을 넣어 비벼요."),
    recipe_id="demo-bibimbap",
)

TOMATO_EGGS = RecipeDraft(
    "토마토 달걀볶음",
    (ingredient("토마토", 220), ingredient("달걀", 110), ingredient("대파", 12),
     ingredient("소금", 2), ingredient("설탕", 4), ingredient("식용유", 8)),
    ("달걀을 부드럽게 익혀 덜어 둬요.",
     "토마토와 대파를 볶고 달걀을 넣은 뒤 소금과 설탕으로 간을 맞춰요."),
    recipe_id="demo-tomato-eggs",
)

PEPPER_BEEF = RecipeDraft(
    "피망 소고기볶음",
    (ingredient("소고기", 150), ingredient("피망", 100), ingredient("양파", 40),
     ingredient("마늘", 8), ingredient("굴소스", 15), ingredient("식용유", 8)),
    ("식용유에 마늘을 볶고 채 썬 소고기를 익혀요.",
     "피망과 양파를 넣어 볶은 뒤 굴소스를 고루 섞어요."),
    recipe_id="demo-pepper-beef",
)

TOMATO_PASTA = RecipeDraft(
    "토마토 파스타",
    (ingredient("익힌 스파게티", 180), ingredient("토마토", 150),
     ingredient("토마토 페이스트", 20), ingredient("마늘", 8),
     ingredient("소금", 2), ingredient("올리브유", 10)),
    ("올리브유에 마늘을 볶고 토마토와 토마토 페이스트를 넣어 끓여요.",
     "익힌 스파게티를 넣고 소스를 섞은 뒤 소금으로 간을 맞춰요."),
    recipe_id="demo-tomato-pasta",
)

MUSHROOM_CHICKEN = RecipeDraft(
    "버섯 크림 치킨",
    (ingredient("닭가슴살", 160), ingredient("양송이버섯", 90), ingredient("생크림", 80),
     ingredient("파르메산 치즈", 18), ingredient("마늘", 7),
     ingredient("소금", 2), ingredient("올리브유", 8)),
    ("올리브유에 닭가슴살을 완전히 익혀 덜어 둬요.",
     "마늘과 양송이버섯을 볶고 생크림과 치즈를 넣어 끓인 뒤 닭고기를 더하고 간을 맞춰요."),
    recipe_id="demo-mushroom-chicken",
)

OYAKODON = RecipeDraft(
    "오야코동",
    (ingredient("밥", 200), ingredient("닭가슴살", 100), ingredient("달걀", 60),
     ingredient("양파", 40), ingredient("다시 육수", 80), ingredient("간장", 12),
     ingredient("설탕", 4)),
    ("다시 육수에 양파, 간장, 설탕을 넣고 닭고기를 완전히 익혀요.",
     "푼 달걀을 부어 익힌 뒤 밥 위에 올려요."),
    recipe_id="demo-oyakodon",
)

PAD_KRA_PAO = RecipeDraft(
    "팟카파오",
    (ingredient("밥", 200), ingredient("다진 돼지고기", 120), ingredient("홀리 바질", 10),
     ingredient("마늘", 8), ingredient("태국 고추", 3), ingredient("피시 소스", 10),
     ingredient("굴소스", 8), ingredient("설탕", 3), ingredient("식용유", 8)),
    ("식용유에 다진 마늘과 고추를 볶다가 다진 돼지고기를 넣어 완전히 익혀요.",
     "피시 소스, 굴소스, 설탕을 섞어 간을 하고 홀리 바질을 넣어 숨이 죽으면 밥과 곁들여요."),
    recipe_id="demo-pad-kra-pao",
)

RECIPES_BY_CUISINE = {
    "한식": (ORIGINAL, BI_BIM_BAP, CHICKEN, MUSHROOM),
    "중식": (TOMATO_EGGS, PEPPER_BEEF),
    "일식": (OYAKODON,),
    "동남아식": (PAD_KRA_PAO,),
    "양식": (TOMATO_PASTA, MUSHROOM_CHICKEN),
}

# Axis의 선언 순서에 따른 1 g당 임의의 맛 계수입니다.
COEFFICIENTS = {
    "밥": (0.85, 0.10, 0.28, 0.26, 0.39),
    "손질 새우": (0.70, 1.00, 0.43, 0.25, 1.80),
    "마늘": (1.40, 0.10, 0.73, 0.89, 1.80),
    "대파": (1.30, 0.12, 0.71, 1.02, 1.15),
    "굴소스": (1.30, 25.2, 1.45, 0.62, 3.30),
    "저염 굴소스": (1.25, 11.40, 1.45, 0.62, 3.70),
    "표고버섯 가루": (0.55, 0.70, 0.50, 0.52, 26.0),
    "닭가슴살": (0.20, 0.85, 0.39, 0.18, 1.90),
    "당근": (2.80, 0.30, 0.45, 0.22, 0.55),
    "간장": (0.90, 23.00, 1.35, 0.93, 5.10),
    "저염 간장": (0.85, 12.50, 1.35, 0.88, 5.00),
    "새송이버섯": (0.65, 0.24, 0.44, 0.38, 2.65),
    "양파": (2.25, 0.15, 0.52, 0.47, 0.90),
    "소금": (0, 140, 0, 0, 0),
    "설탕": (36.0, 0, 0, 0, 0),
    "소고기": (0.25, 0.85, 0.32, 0.20, 2.15),
    "시금치": (0.55, 0.48, 0.57, 0.68, 1.10),
    "고추장": (3.80, 15.00, 1.38, 0.70, 5.80),
    "저염 고추장": (3.70, 9.00, 1.38, 0.70, 5.50),
    "참기름": (0, 0, 0, 0, 0),
    "토마토": (1.70, 0.20, 1.90, 0.25, 1.50),
    "달걀": (0.60, 1.00, 0.32, 0.28, 1.05),
    "피망": (1.35, 0.12, 0.66, 0.63, 0.60),
    "익힌 스파게티": (0.50, 0.10, 0.20, 0.23, 0.46),
    "토마토 페이스트": (4.20, 1.60, 4.20, 0.52, 12.0),
    "올리브유": (0, 0, 0, 0, 0),
    "양송이버섯": (0.70, 0.18, 0.40, 0.32, 2.50),
    "생크림": (1.10, 0.50, 0.34, 0.15, 0.70),
    "파르메산 치즈": (0.95, 11.0, 0.85, 0.68, 9.70),
    "무염 토마토 페이스트": (4.20, 0.55, 4.20, 0.52, 12.0),
    "다시 육수": (0.18, 0.55, 0.21, 0.19, 2.00),
    "다진 돼지고기": (0.35, 0.85, 0.40, 0.30, 1.90),
    "홀리 바질": (0.45, 0.12, 0.42, 0.64, 0.85),
    "태국 고추": (1.00, 0.20, 0.78, 0.82, 0.48),
    "피시 소스": (0.75, 26.0, 1.20, 0.60, 6.10),
    "식용유": (0, 0, 0, 0, 0),
}
BOUNDS = {
    **dict.fromkeys(
        ("굴소스", "저염 굴소스", "간장", "저염 간장", "소금", "설탕", "고추장", "저염 고추장"),
        (0, 2),
    ),
    **dict.fromkeys(("토마토 페이스트", "무염 토마토 페이스트", "파르메산 치즈"), (0.25, 2)),
    "피시 소스": (0, 2),
    "다시 육수": (0.75, 1.25),
    "당근": (0.5, 1.5),
    "양파": (0.5, 1.5),
}
MASTER = {
    name: IngredientProfile({}, {}, BOUNDS.get(name, (1, 1)), {})
    for name in COEFFICIENTS
}
SUBSTITUTIONS = {
    "굴소스": ("저염 굴소스",),
    "간장": ("저염 간장",),
    "고추장": ("저염 고추장",),
    "토마토 페이스트": ("무염 토마토 페이스트",),
}
ADDITIONS_BY_RECIPE = {
    recipe.recipe_id: {"표고버섯 가루": 6.0}
    for recipe in (ORIGINAL, CHICKEN, MUSHROOM, BI_BIM_BAP, PEPPER_BEEF, MUSHROOM_CHICKEN)
}
ADDITIONS_BY_RECIPE[TOMATO_EGGS.recipe_id] = {"무염 토마토 페이스트": 10.0}


def axis_amounts(recipe: RecipeDraft, index: int) -> dict[str, float]:
    return {item.name: item.grams * COEFFICIENTS[item.name][index] for item in recipe.ingredients}


def demo_taste(recipe: RecipeDraft) -> TasteVector:
    mass = sum(item.grams for item in recipe.ingredients)
    ratios = {
        axis: sum(axis_amounts(recipe, index).values()) / mass
        for index, axis in enumerate(Axis)
    }
    return TasteVector(
        ratios, dict.fromkeys(Axis, "모의 데이터"),
        salinity_pct=0.70 * ratios[Axis.SALTY], sugars_g_per_100g=1.45 * ratios[Axis.SWEET],
        missing_mass_fraction=0.0,
    )


def demo_contributions(recipe: RecipeDraft) -> dict[Axis, dict[str, float]]:
    contributions = {}
    for index, axis in enumerate(Axis):
        amounts = axis_amounts(recipe, index)
        total = sum(amounts.values())
        contributions[axis] = {name: value / total for name, value in amounts.items()} if total else {}
    return contributions


def demo_change_summary(recipe: RecipeDraft, result: RebalanceResult) -> tuple[str, ...]:
    originals = {item.name: item.grams for item in recipe.ingredients}
    adjusted = {item.name: item.grams for item in result.ingredients}
    replaced = dict(result.substitutions)
    descriptions = [
        f"{old} {format_grams(originals[old])}을(를) {new} {format_grams(adjusted[new])}으로 대체했어요."
        for old, new in replaced.items()
    ]
    for name, amount in adjusted.items():
        if name in replaced.values():
            continue
        if name not in originals:
            descriptions.append(f"{name} {format_grams(amount)}을(를) 추가했어요.")
        elif round(amount, 2) != round(originals[name], 2):
            descriptions.append(f"{name}을(를) {format_grams(originals[name])}에서 {format_grams(amount)}으로 조절했어요.")
    for name in originals.keys() - adjusted.keys() - replaced.keys():
        descriptions.append(f"{name}을(를) 제외했어요.")
    return tuple(descriptions)
