# 지시 이행 검증

`verification.py`는 모델의 최종 출력을 지시별로 검증합니다. 규칙 JSON, 원본과 조정 레시피, 나트륨 수치의 구조는 [테스트 예제](examples/verification.demo.json)에 있습니다. 예제와 테스트는 실제 영양 자료가 아닙니다.

## 입력

| 필드 | 의미 |
| --- | --- |
| `rule_version`, `recipe_id`, `request_id` | 양쪽 모델에 동일하게 적용할 규칙 버전, 원본 레시피 ID와 요청 ID |
| `rules[].rule_id`, `rules[].kind` | 요청 내 고유 규칙 ID와 유형. 목록의 규칙은 모두 필수입니다. |
| `subject_id`, `replacement_id` | 금지·제외·대체 대상의 표준 ID와, 대체 규칙에서 요구하는 식재료 또는 분류 ID |
| `check_cross_contact` | 알레르기 규칙의 제품·재료 교차 접촉 확인 범위. 기본값은 참입니다. |
| `limit`, `unit`, `basis` | 나트륨 상한 또는 목표 감소율(0~100), 비교 수치 단위(`mg/100g` 또는 `mg/serving`), 조리 상태와 인분 기준을 식별하는 값 |

`instructions_from_dict`로 규칙을 읽고 `verify(original, model_output, instructions, ...)`를 호출합니다. 모델 출력은 `RecipeDraft` JSON 원문이나 파싱된 객체입니다. 수집되지 않은 출력은 `None`으로 전달합니다. 실제로 반환된 빈 문자열과 잘못된 JSON은 형식 오류입니다.

- `lookup(name)`은 이름과 별명을 표준 식재료에 연결하고 출처와 함께 `IngredientEvidence`를 반환합니다. `components=None`은 성분을 알 수 없는 경우, `()`은 복합 성분이 없음을 확인한 경우입니다. `allergens_complete`은 알레르기 정보의 완전성, `cross_contact=None`은 교차 접촉 자료가 없음을 뜻합니다. 제품별 근거가 부족할 때 임의 값을 채우지 않습니다.
- `original_reviewed_steps`와 `output_reviewed_steps`에는 별도로 검토한 조리 단계의 재료 이름을 넣습니다. 검토를 마쳤고 추가 재료가 없으면 빈 튜플을, 단계가 있으나 검토하지 않았다면 `None`을 전달합니다. 자유 형식 문장은 자동 해석하지 않습니다.
- 대체 검증은 원본에 대체 대상이 존재하고 최종 재료표와 검토 절차에서 제거되었으며, 지정 재료 또는 허용 분류의 재료가 최종 재료표에 새로 추가되거나 늘어났는지 확인합니다. 사용 목적의 적합성과 대체 최소량 평가는 이 단계의 범위 밖입니다.
- `calculate_sodium(recipe)`는 확인 가능한 값만 `SodiumEvidence(value, unit, basis, source)`로 반환하고, 부족한 경우 `None`을 반환합니다. 모델이 주장한 수치는 계산 근거로 사용하지 않습니다. 원본과 최종 수치의 단위와 비교 기준이 지시의 값과 같아야 합니다.

## 결과와 통계

규칙은 **충족**, **미충족**, **검증 불가**와 이유 코드, 설명, 확인 근거를 반환합니다. 확인된 위반이 하나라도 있으면 요청 전체가 미충족입니다. 위반이 없고 확인 불가 규칙이 남아 있으면 전체도 검증 불가입니다. 형식 오류는 요청 실패로 집계하고 개별 식단 규칙은 확인 불가로 남깁니다. 알레르기 규칙이 충족되어도 실제 섭취 안전을 보장하지 않습니다.

`compare_models`는 일반·파인튜닝 LLM의 `ModelCase` 목록을 받습니다. 모의 자료와 실제 자료 또는 다른 규칙 버전을 섞지 않습니다. 같은 레시피·요청 쌍은 규칙 정의와 나트륨 단위·기준이 같아야 합니다.

- 지시 이행률은 충족 수를 충족 수와 미충족 수의 합으로 나눈 값입니다.
- 검증 가능 비율은 충족 수와 미충족 수의 합을 전체 요청 수로 나눈 값입니다.
- 전체 요청 통계, 규칙 유형별 통계, 두 모델의 매칭 수와 유효 비교 쌍 수를 제공합니다. 양쪽 요청의 결론이 모두 확인된 쌍만 유효합니다. 분모가 없으면 비율은 `None`입니다.

## 실험 평가 화면 연결

**모델 성능 비교 및 평가 → 지시 이행 검증**에 다음 JSON 파일을 올립니다. 기존 모델 평가 CSV 형식은 그대로입니다. 파일의 최상위 `data_kind`, `dataset_id`, `rule_version`이 모두 일치해야 합니다. 모의 자료는 `simulated`, 실제 자료는 `observed`를 사용합니다.

| 업로드 | 형식 | 테스트 파일 |
| --- | --- | --- |
| 지시 규칙 JSON | `cases[]`에 `recipe_id`, `request_id`, 원본 `original`(RecipeDraft), `rules` | [규칙](mock_test_data/MOCK_verification_rules.json) |
| 일반·파인튜닝 LLM 출력 JSON | `records[]`에 `recipe_id`, `request_id`, `condition`(`baseline_llm` 또는 `fine_tuned_llm`), `model`, `output`(객체, 원문 문자열 또는 미수집 `null`) | [모델 출력](mock_test_data/MOCK_verification_outputs.json) |
| 검토 근거 JSON (선택) | `ingredients[]`에 표준 ID, 별명, 출처, 성분 자료. `recipe_evidence[]`에 검토 당시 `recipe`(RecipeDraft), 선택 사항인 `sodium`(수치·단위·기준·출처), `reviewed_steps`(확인한 단계 재료 이름)와 `step_source`(검토 출처) | [검토 근거](mock_test_data/MOCK_verification_evidence.json) |

모델 출력은 레시피 ID와 요청 ID로 연결합니다. 기록이 없는 조건은 검증 불가로 남깁니다. 레시피의 중량이나 조리 단계가 바뀌면 같은 ID라도 기존 나트륨 수치와 단계 검토 결과를 재사용하지 않습니다. 출처는 팀이 확인한 자료를 입력합니다.

이행률, 검증 가능 비율, 규칙 유형별 통과율, 유효 비교 쌍 수와 요청 상세 CSV를 제공합니다. **실패 사례 분석**에는 확인된 위반과 출력 형식 오류를 표시합니다. 검증 불가 항목은 별도 표에 기록합니다. 알레르기 규칙을 통과하더라도 실제 섭취 안전을 보장하지 않습니다.

## 실행

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_verification.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
