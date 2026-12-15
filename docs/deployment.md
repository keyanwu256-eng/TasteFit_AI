# 발표에 사용한 앱과 실행 조건

[저장소 첫 화면](../README.md) · [실행 영상과 웹 측정치](../experiments/demo/README.md) · [학습 코드와 결과](../experiments/training/README.md)

## 어떤 버전인가

- [Hugging Face Space](https://huggingface.co/spaces/kcyoow/tastefit-ai/tree/ce1b707b680fbfbd27b1da95793a65e1c34fcb01)의 `ce1b707b680fbfbd27b1da95793a65e1c34fcb01`을 기준으로 옮겼다. 시작 파일은 [gradio_app.py](../gradio_app.py)다. Python 3.12와 Gradio 6.33.0을 사용한다.
- 앱 소스, 실행 설정, 예시, 데이터, 테스트 63개는 [SHA-256 목록](space-files.sha256)으로 대조할 수 있다. Space 전용 대용량 파일 설정은 제외하고 README는 배포 설정을 유지하면서 GitHub 독자를 위한 설명으로 바꿨다.
- 저장소 최상위에서 `python3 experiments/verify.py --check-space`를 실행하면 발표 당시 앱 파일과 실험 결과를 **오프라인**으로 검증한다. 이후 소스를 수정하면 다르게 표시된다. 현재 서버를 다시 조회하지 않는다.

## 입력에서 결과까지

| 입력 | 재료 선택 | 분량 결정과 최종 확인 |
|---|---|---|
| 슬라이더, 여러 맛 동시 조절, 특정 재료 유지·제외 | [계산기 탐색](../tastefit_adjust.py) | 요청과 다른 맛의 변화, 중량 등 해당 제약을 검사 |
| 단일 맛의 자연어 요청 | [Qwen3.5-4B](../tastefit_model.py)가 조절·추가·교체할 재료를 제안 | [도구 실행](../tastefit_toolft.py) 후 실패 이유를 바탕으로 최대 두 번 재시도 |
| 모델을 쓸 수 없거나 세 번 모두 실패한 요청 | 계산기가 후보 탐색 | 조건을 만족하는 안을 찾지 못하면 원래 레시피 유지 |

기본 화면은 계산한 변경표에서 분량과 변경 안내를 만든다. [설명 비교](../tastefit_compare.py)에서만 동일한 조정안에 대해 학습된 모델과 원본 모델이 각각 설명을 만든다. 재료를 고를 때는 학습된 모델을 사용한다. [999건의 평가](../experiments/quantitative/README.md)에서는 별도로 후보를 8개 생성해 비교하는 조건도 시험했다.

## CPU에서 확인할 범위

[로컬 설치 방법](../README.md)에 따라 [CPU용 패키지](../requirements-cpu.txt)를 설치하면 계산기와 한국어 입력 해석을 이용할 수 있다. 기본 설정으로 실행할 때 가중치를 내려받지 않는다. 테스트용 데이터를 확인하려면 시작하기 전에 `TASTEFIT_DATA=demo`를 설정한다.

## 모델을 포함한 배포 환경

Space와 어댑터는 비공개다. ZeroGPU 환경에 제공되는 PyTorch와 `spaces` 외에 [배포 패키지](../requirements.txt)가 필요하다. [원본 Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)에 아래 세 어댑터를 순서대로 병합한다. 각 가중치의 SHA-256 해시를 비교한 결과 [어댑터 저장소](https://huggingface.co/kcyoow/tastefit-qwen35-4b-v31/tree/d298d5cf2337487d83c6437c25ffdaa73e83308b)의 파일 세 개가 각각 학습 출력 파일과 일치했다.

| 병합 순서 | 학습 단계 | adapter_model.safetensors의 SHA-256 |
|---|---|---|
| `exp01_15k` | 도구 사용 지도학습 | `2fb628babea41bdab86ea608b2f253cd96e323d9f24a64ccd4beb971f068a020` |
| `v3_1_sft` | 재시도 지도학습 | `4ec6592e0c43c99eb14b0acdcefb1016609a12aba8d5ac7d810f2dc5afd78482` |
| `v3_1_grpo` | GRPO | `f091bc5a59cd255776a42042835093c7cd37fda86605decb7d269c4f3c2dcba6` |

- Space에서 `SPACE_ID`가 있으면 `TASTEFIT_MODEL`과 `TASTEFIT_COMPARE`가 기본으로 켜진다. 로컬 기본값은 둘 다 `off`다. 비교 기능은 원본 모델을 추가로 메모리에 올린다.
- 가중치를 읽으려면 해당 저장소에 접근 가능한 계정의 읽기 토큰을 Space 비밀값 `HF_TOKEN`으로 설정한다. 토큰과 가중치는 이 저장소에 포함하지 않는다. 앱은 시작할 때 모델 저장소의 최신 버전을 받으므로 위 해시는 제출 시점의 기록이다.

## 데이터 출처

- [시연 데이터](../tastefit_bundle.json)는 식품의약품안전처 조리식품의 레시피 DB(COOKRCP01)와 농촌진흥청 국가표준식품성분표 10.4를 사용했다. [연동 문서](../BRIDGE.md)에 성분 계산 방법과 출처가 있다.
- 짠맛은 나트륨, 단맛은 당류, 신맛은 유기산, 감칠맛은 유리 글루탐산과 핵산을 반영한 지수로 추정한다. 100 g당 값을 사용하고 쓴맛은 계산하지 않는다. 이 수치만으로 실제 시식 결과나 개인의 선호를 알 수는 없다.
- 평가용 요청은 식약처 83종과 만개의레시피 250종에서 만들었다. 전체 원문과 학습 데이터 대신 [요청별 지표](../experiments/quantitative/README.md), [심사에 사용한 표와 결과](../experiments/qualitative/README.md), 검산에 필요한 예시와 학습 설정을 수록했다.
