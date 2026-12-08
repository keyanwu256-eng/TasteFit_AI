# 저나트륨 최적화 연동 안내

## 계산기 입력과 출력

연동 지점은 `rebalance(..., taste_vector=...)`입니다. 기존 `JsonTeammateAdapter.taste_vector`에 팀원 계산기를 연결할 수 있습니다. 입력은 현재 `RecipeDraft` 형식을 유지합니다.

| 필드 | 단위 및 계약 |
| --- | --- |
| `recipe_id`, `name` | 레시피 식별자와 이름 |
| `ingredients[].name` | 식재료 데이터베이스에서 조회하는 이름 |
| `ingredients[].grams` | g, 0보다 큰 유한한 수치. 후보 평가 시 원래 계산 정밀도를 유지 |
| `ingredients[].amount`, `ingredients[].amount_source` | 표시용 분량과 출처 |
| `steps` | 조리 단계. 최적화 후보는 아직 조리 문장이 생성되지 않았으므로 빈 배열일 수 있음 |
| `ratios`, `confidence` | 기존 오미 수치 및 신뢰도 형식 유지 |
| `salinity_pct` | 기존 염도 단위인 %, 또는 `null` |
| `sodium_mg_per_100g` | 같은 기준으로 환산한 **레시피 100 g당 나트륨 mg**. 0 이상의 유한한 수치 또는 `null` |

호출 요청은 `{"recipe": <RecipeDraft 객체>}`이며, 계산기는 `TasteVector` 필드를 담은 객체를 반환합니다. 아래는 **테스트 데이터** 형식 예시입니다.

```json
{
  "ratios": {"salty": 1.0, "sweet": null, "umami": 0.9, "sour": null, "bitter": null},
  "confidence": {"salty": "테스트 데이터", "umami": "테스트 데이터"},
  "salinity_pct": null,
  "sodium_mg_per_100g": 400
}
```

- 원본과 후보 모두 동일한 영양 데이터, 중량 기준과 조리 상태를 사용해야 합니다. 조리 후 중량을 사용할지 등은 양쪽에서 합의해야 합니다.
- 일부 재료의 나트륨이나 환산에 필요한 중량을 신뢰할 수 없다면 `null`을 반환합니다. 확인되지 않은 값을 0으로 입력하지 않습니다. 앱은 맛의 짠맛 비율, 염도, 1인분 나트륨에서 이 필드를 임의로 추정하지 않습니다.
- 실험 페이지의 나트륨은 기존과 같이 **mg/인분**이며 이 최적화 인터페이스의 **mg/100 g**과 별도입니다. 소수점 반올림은 표시 단계에서만 합니다.

## 최적화 요청

`TargetSpec.max_sodium_mg_per_100g`는 선택 필드입니다. 생략하거나 `null`이면 기존 동작을 유지합니다. `max_salinity_pct`와 함께 지정하면 두 상한을 동시에 적용합니다.

```json
{
  "changes": {"salty": -0.1, "umami": 0.2},
  "fixed_ingredients": [],
  "excluded_ingredients": [],
  "max_salinity_pct": null,
  "max_sodium_mg_per_100g": 300
}
```

화면의 감소 목표는 `기존 나트륨 × (1 − 목표 감소율 / 100)`로 환산합니다. 테스트 예시에서 기존 400 mg/100 g을 25% 줄이면 상한은 300 mg/100 g입니다. 기존 나트륨이 0이면 상한은 0이며, 감소율 자체는 표시하지 않습니다.

## 결과 처리

| 결과 | 처리 |
| --- | --- |
| 성공 | 기존 `RebalanceResult`를 반환합니다. 검증한 나트륨은 `taste.sodium_mg_per_100g`에 있습니다. 제약을 만족하는 후보 안에서만 맛 목표와 재료 변경량을 비교합니다. |
| 자료 없음 | 기존 수치가 없어 상대 상한을 만들 수 없거나, 검증에 필요한 후보 나트륨을 얻지 못한 경우입니다. 앱에서 확인 불가로 표시하며 제한 없는 결과를 대신 표시하지 않습니다. Python 계층에서는 `SodiumDataUnavailable`을 사용합니다. |
| 조합을 찾지 못함 | 계산 가능한 후보 중 현재 재료·중량 범위와 상한을 함께 충족하는 해를 찾지 못한 경우입니다. Python 계층에서는 `NoFeasibleLowSodiumRecipe`를 사용합니다. |

수치 계산상 상한이 양수일 때 최종 확인 허용 오차는 최대 `1e-8 mg/100 g`이며, 0 상한은 양의 값을 허용하지 않습니다. 팀원이 제공한 실제 계산기로 확인할 때는 레시피 한 개를 골라 원본과 후보의 나트륨을 각각 독립적으로 재계산하고, 알려지지 않은 재료가 있는 경우 `null`이 반환되는지도 확인합니다.
