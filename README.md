---
title: TasteFit AI
emoji: 🍚
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: gradio_app.py
pinned: false
short_description: 한식 레시피 맛 조절(미세조정 Qwen3.5-4B + 계산기)
startup_duration_timeout: 1h
models:
  - Qwen/Qwen3.5-4B
preload_from_hub:
  - Qwen/Qwen3.5-4B
---

# TasteFit AI

**“조금 덜 짜게 해 줘”라는 요청에 어떤 재료를 몇 g 바꿔야 할까요?**

TasteFit은 한국어로 받은 요청을 맛의 목표 변화율로 바꿉니다. 한 가지 맛을 조절할 때는 Qwen3.5-4B가 바꿀 재료를 고르고 계산기가 분량을 정합니다. 다른 맛과 전체 무게도 다시 계산한 뒤, 조건을 지킨 재료표를 보여 줍니다.

[발표 수치와 검산 방법](experiments/README.md) · [봄주먹밥 시연](experiments/demo/10-spring-rice.mp4) · [밥핫도그 시연](experiments/demo/11-rice-hotdog.mp4) · [배포된 Space](https://huggingface.co/spaces/kcyoow/tastefit-ai)

Space와 학습된 어댑터에는 별도 접근 권한이 필요합니다. **저장소를 내려받으면 로그인이나 GPU 없이도 시연 영상, 계산기, 실험 결과를 확인할 수 있습니다.**

## 같은 목표에 서로 다른 재료를 고른 사례

밥핫도그 한 접시에서 소시지는 100 g, 소금은 0.3 g으로 시작했습니다. 짠맛 지표를 15% 낮춰 달라는 요청에 두 방식 모두 허용 범위를 지켰습니다.

| 재료를 고른 방식 | 소시지 | 소금 | 짠맛 지표 변화 |
|---|---:|---:|---:|
| 슬라이더를 통해 계산기가 선택 | 75 g | 0.3 g | −14.10% |
| 자연어 요청을 받아 모델이 선택 | 93 g | 0 g | −14.44% |

소금을 뺀 안은 소시지를 18 g 더 남겼습니다. 두 안의 조리 편의성은 심사에서 동점이었습니다. [실제 웹 실행 기록과 10종의 응답 시간](experiments/demo/README.md)을 함께 볼 수 있습니다.

## 발표에서 확인한 결과

| 질문 | 결과 | 확인할 자료 |
|---|---|---|
| 분량을 누가 정할까? | 초기 249건에서 모델이 분량까지 정한 경우 68건, 계산기에 분량을 맡긴 첫 답은 188건 통과 | [초기 실험](experiments/quantitative/early_249.csv) |
| 재시도에서 같은 오류를 줄였나? | 재료명 자리에 ‘대체재료’라는 문구를 쓴 첫 재시도가 43건에서 0건으로 감소 | [지도학습과 GRPO](experiments/training/README.md) |
| 평가용 요리에서도 목표를 지켰나? | 333종에 3개씩 요청한 999건에서 계산기 단독 867건, 모델과 계산기 조합 863건 통과 | [정량 평가](experiments/quantitative/README.md) |
| 양쪽 모두 통과했다면 어느 안이 간편할까? | 841건 중 197건은 재료표가 달랐습니다. 이 중 요리 50종을 심사해 동점 39쌍, 모델 조합 선호 6쌍, 계산기 선호 1쌍, 유보 4쌍으로 집계했습니다. | [익명 심사](experiments/qualitative/README.md) |

비교한 999건에서는 계산기 단독이 4건 더 통과했습니다. 모델로 재료를 고르면 무엇이 달라지는지 살펴본 자두잼 사례에서는 두 안 모두 설탕을 300 g에서 361 g으로 늘렸습니다. 계산기는 식초를 새로 넣었고 모델은 원래 있던 레몬즙을 더 쓰도록 제안했습니다. 심사 모델 세 개 모두 레몬즙을 더 쓰는 쪽을 골랐습니다.

맛 지표는 100 g당 식품 성분량으로 추정했습니다. 심사 모델은 재료표와 설명을 읽었습니다. 실제 시식과 사용자 선호는 후속 검증 대상입니다.

## 가장 빠른 확인 방법

저장소 최상위에서 Python 3.12로 실행합니다. 저장된 결과의 집계에는 추가 패키지, 외부 API, 모델 가중치가 필요 없습니다.

```bash
python3 experiments/verify.py
```

### 계산기와 Gradio 실행

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python gradio_app.py
```

Windows PowerShell에서는 가상환경을 만들 때 `py -3.12 -m venv .venv`, 활성화할 때 `.\.venv\Scripts\Activate.ps1`을 사용합니다.

[로컬 화면](http://127.0.0.1:7860/)에서 **봄주먹밥**을 골라 짠맛을 −20%, 감칠맛을 +20%로 지정하고 **목표 맛 적용**을 누릅니다. 기본 데이터는 식약처 밥 요리 10종입니다. 모델이 꺼져 있어도 한국어 요청 해석과 계산기 탐색을 사용할 수 있습니다. 모델이 재료를 고른 결과는 위 시연 영상에서 확인할 수 있습니다.

```bash
python -m unittest discover -s tests -v
```

### 배포 환경에서의 동작

- [Gradio 앱](gradio_app.py)이 요청을 해석합니다. [소형 모델](tastefit_model.py)은 도구 학습, 재시도 학습, GRPO 순으로 학습한 어댑터를 결합합니다.
- [재료 선택과 검증](tastefit_toolft.py)에서는 첫 답이 조건을 벗어나면 이유를 돌려주고 최대 두 번 더 고르게 합니다. 모델이 없거나 세 번 모두 실패하면 계산기가 직접 후보를 찾습니다.
- [슬라이더와 복합 요청](tastefit_adjust.py)은 계산기가 처리합니다. 해를 찾지 못하면 원래 레시피를 유지합니다. 앱의 순차 시도와 실험의 후보 8개 비교는 다른 실행 조건입니다.
- [설명 비교](tastefit_compare.py)는 같은 변경표를 두고 두 설명을 비교하는 별도 기능입니다. 기본 화면의 분량과 변경 안내는 계산 결과에서 만듭니다.

[배포 설정과 데이터 출처](docs/deployment.md) · [팀 개발 기록과 평가 도구](docs/team-guide.md) · [초기 Streamlit 연동](BRIDGE.md) · [나트륨 계산](SODIUM_INTEGRATION.ko.md) · [지시 이행 검증](VERIFICATION.ko.md)

[모의 입력](mock_test_data/)은 평가 화면과 오류 처리를 시험하는 자료입니다. 발표에 사용한 실제 실험 결과는 [experiments](experiments/README.md)에 따로 보관합니다.
