# 재료 선택을 학습한 과정

발표 8장과 9장에 사용한 Qwen3.5-4B의 학습 코드, 학습 중 저장한 지표, 첫 재시도 원문과 계산 예시를 모았다. **모델은 재료 이름을 고르고 계산기가 g 단위 분량을 찾는다.** 학습할 때도 같은 계산기로 요청한 맛과 다른 맛의 보존 조건을 확인했다.

## 두 사례를 직접 계산하기

저장소 최상위에서 아래 명령을 실행한다. 첫 명령은 Python 표준 라이브러리로 기록을 검산한다. 두 번째는 [계산기 실행 환경](../../requirements-cpu.txt)이 있어야 하며 모델을 불러오지 않는다.

```bash
python3 experiments/training/verify.py
python3 experiments/training/replay.py
```

- **[8장 간장버터밥](examples/rice.json)**. 학습에 사용한 한 대화 안에 첫 답, 계산기 피드백, 고친 답이 있다. 간장만 줄이면 짠맛은 11.3%, 감칠맛은 13.6% 감소했다. 표고버섯가루 0.1 g을 더하면 짠맛은 11.3% 감소하고 감칠맛의 변화는 0.1%에 그쳤다.
- **[9장 고추장아찌](examples/pepper.json)**. 원자료의 요리명은 ‘청양초짱아치’다. 기존 모델은 간장을 ‘대체재료’로 바꾸라고 했다. 개선 모델은 간장 118 g을 79.5 g으로 줄이고 소금 4.1 g을 추가했다. 감칠맛 지표가 29.7% 줄었고 다른 맛은 모두 5% 이내로 변했다. 평가 요청 번호는 [R047](../quantitative/requests.csv)이다.

예시의 보상은 두 버전의 답을 최종 v3.1 규칙으로 다시 채점한 값이다. 학습 중 받은 보상은 [실제 학습 로그](results/rollouts.csv)에 기록했다.

## 무엇을 학습했나

| 단계 | 사용한 자료와 목표 | 저장한 결과 |
|---|---|---|
| [도구 사용 지도학습](initial/train.py) | 15,150건의 예시로 재료를 고르는 출력 형식을 학습했다. | A100 80GB에서 2회 학습해 두 번째 에포크를 선택했다. |
| [재시도 포함 지도학습](scripts/train_v3_sft_h100.py) | 앞의 어댑터를 병합한 뒤 5,484건을 학습했다. 재시도 예시에서는 첫 오답과 실패 이유를 문맥에 넣고 **마지막 정답만** 손실에 반영했다. | H100 80GB에서 1에포크, 가중치 갱신 172회 |
| [GRPO](scripts/train_v3_hard_grpo_h100.py) | 1,540건의 문항 풀에서 한 단계에 요청 8개를 뽑고 요청마다 답 8개를 생성했다. 계산기로 조건을 검사해 같은 요청 안에서 보상을 비교했다. | H100 80GB에서 80단계, 전부 동점인 4단계를 제외하고 76회 갱신 |

세 단계 모두 LoRA를 사용했다. `rank=16`, `alpha=32`다. GRPO에서는 SFT까지 병합한 모델을 기준으로 고정했다. 통과한 답은 재료 변경량이 작을수록 더 높은 보상을 받는다. 희석·농축을 통한 우회에는 0점, 허용 목록 밖 교체에는 −0.5점, 불필요한 대체에는 0.5점 감점을 적용했다. 최종 통과 여부는 보상과 별도로 계산한다.

기존 v3에서 첫 답을 고치는 SFT 예시는 750건 모두 교체를 포함했다. v3.1에서는 교체를 쓴 500건과 교체 없이 복구한 750건을 넣었다. 재시도 때 대체 후보를 다시 제시하고 예시 문구도 고쳤다. [학습 자료 구성](results/sections.csv)과 [첫 재시도 출력](results/retries.csv)에서 두 버전을 비교할 수 있다.

| 999건에서 첫 재시도를 한 요청 | 첫 재시도 | 허용하지 않은 교체 | 그중 ‘대체재료’ 복사 |
|---|---:|---:|---:|
| v3 | 170 | 108 | 43 |
| v3.1 | 167 | 21 | 0 |

## 왜 40단계 체크포인트를 썼나

[검증 기록](results/validation.json)의 406건에서 첫 답 또는 첫 재시도로 통과한 건수에서 불필요한 교체 시도당 0.25점을 뺐다. 이 기준은 GRPO 학습 보상과 별도다.

| GRPO 단계 | 통과 | 불필요한 교체 시도 | 선택 점수 |
|---|---:|---:|---:|
| **40** | 374 | 17 | **369.75** |
| 80 | 375 | 23 | 369.25 |

80단계가 한 건 더 통과했지만 불필요한 교체를 여섯 번 더 시도했다. 선택 점수가 더 높은 40단계를 배포에 썼다. 검증 406건과 최종 평가 999건은 분리했다.

## 같은 999건에서 GRPO 전후 비교

[요청별 결과](results/ablation.csv)는 변경한 재료 이름이 3개 이내여야 하는 발표 기준을 적용했다. 각 열은 해당 단계까지 통과했으면 1, 실패했으면 0이다.

| 모델 | 첫 답 | 재시도 1회까지 | 재시도 2회까지 | 별도 실행한 후보 8개 비교와 재시도 1회 |
|---|---:|---:|---:|---:|
| 재시도 SFT까지 | 823 | 843 | 853 | 857 |
| GRPO까지 | 827 | 842 | 849 | 863 |

GRPO 추가 후 후보 8개를 비교한 조건에서는 6건이 늘고, 한 답씩 받아 두 번까지 재시도한 조건에서는 4건이 줄었다. [정량 평가](../quantitative/README.md)는 앱의 계산기 복구 전 모델 조합과 계산기 단독을 비교한다.

## 실행 범위와 원본 입력

[공통 코드](scripts/v3_common.py)는 앱과 같은 [도구 규칙](../../toolft/protocol/)과 [대체 후보 표](../../toolft/tables/substitute_catalog.json)를 읽는다. 초기 SFT에서 썼던 버전은 [initial/protocol](initial/protocol/)에 분리했다. 학습 경로를 이 저장소 구조로 맞췄으며 원래 가중치와 전체 학습·평가용 레시피 원문은 포함하지 않았다.

CPU에서 보상·재시도·교체 규칙을 시험하려면 다음 명령을 쓴다. SciPy와 PyTorch 설치 여부에 따라 일부 검사가 생략된다.

```bash
python3 experiments/training/scripts/train_v3_hard_grpo_h100.py --self-test
```

아래는 **원본 입력과 GPU가 있을 때만** 사용하는 학습 명령이다. 초기 입력은 [initial/manifest.json](initial/manifest.json)의 파일명을 따라 `initial/data/`에 두고, 이후 입력은 [입력 파일 해시](results/inputs.sha256.json)에 맞춰 `data/`에 둔다. 경로 기준은 이 폴더다. 초기 SFT를 이미 마친 경우 `--base-adapter`로 첫 어댑터 디렉터리를 지정할 수 있다.

```bash
cd experiments/training
python initial/train.py --exp-dir initial --model qwen4b
python scripts/train_v3_sft_h100.py
python scripts/eval_v3_vllm.py --models sft --speed none
python scripts/train_v3_hard_grpo_h100.py --steps 80 --val-every 40 --unnecessary-penalty 0.50 --unknown-replace-reward -0.50
python scripts/eval_v3_vllm.py --models grpo --speed none
```

최종 학습·[평가](scripts/eval_v3_vllm.py) 환경은 PyTorch 2.14.0+cu130, Transformers 5.25.1, PEFT 0.22.0, vLLM 0.35.0, SciPy 1.18.1, NumPy 2.3.5였다. 결과 검산에는 이 GPU 환경이 필요 없다.
