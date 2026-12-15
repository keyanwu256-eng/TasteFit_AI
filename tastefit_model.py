"""최종 모델(Qwen3.5-4B + ToolFT v3.1 GRPO)과 설명 비교용 원본을 띄운다.

- Space(환경 변수 SPACE_ID)에서는 기본으로 켜고, 로컬에서는 TASTEFIT_MODEL=on일 때만 켠다. 끄면 앱은 계산기만 쓴다.
- 쌓는 순서는 학습과 같다: Qwen/Qwen3.5-4B → Exp 01 15k 어댑터 병합 → v3.1 SFT 어댑터 병합 → v3.1 GRPO 어댑터 병합.
  병합은 학습 코드(lor/04 v3_common.merge_adapter)처럼 bf16에서 safe_merge로 한다.
- 어댑터는 비공개 모델 저장소(TASTEFIT_ADAPTER_REPO)에 있고 Space 비밀값 HF_TOKEN으로 읽는다.
- 생성은 평가와 같다: 생각 모드 끔, 탐욕, 최대 72 토큰.
- 설명 비교만 원본을 추가로 쓴다. 두 가중치를 읽기 전용으로 분리해 사용자 간 전환 간섭과 BF16 병합 오차를 피한다.

ZeroGPU 규칙: spaces를 torch보다 먼저 가져오고, 모델은 모듈을 읽을 때 cuda에 올린다.
GPU가 필요한 함수는 gradio_app.py에서 @gpu로 감싸 이벤트에 바로 연결한다.
"""
from __future__ import annotations

import os
import time
import traceback

ON_SPACE = bool(os.environ.get("SPACE_ID"))
ENABLED = os.environ.get("TASTEFIT_MODEL", "on" if ON_SPACE else "off").lower() in {"on", "1", "true"}
COMPARE = os.environ.get("TASTEFIT_COMPARE", "on" if ON_SPACE else "off").lower() in {"on", "1", "true"}
BASE = os.environ.get("TASTEFIT_BASE_MODEL", "Qwen/Qwen3.5-4B")
REPO = os.environ.get("TASTEFIT_ADAPTER_REPO", "kcyoow/tastefit-qwen35-4b-v31")
STACK = ("exp01_15k", "v3_1_sft", "v3_1_grpo")
MAX_NEW_TOKENS = 72
GPU_SECONDS = int(os.environ.get("TASTEFIT_GPU_SECONDS", "20"))  # Space에서 잰 GPU 시간 0.7~4.4초(재시도 3번 포함)의 넉넉한 상한

try:  # ZeroGPU Space에는 늘 설치돼 있다. 로컬에서는 없어도 된다(그때는 그냥 함수 그대로).
    import spaces
except ImportError:  # pragma: no cover - 로컬 전용
    spaces = None


def gpu(fn):
    """ZeroGPU에서 GPU를 빌려 실행한다. ZeroGPU가 아니면 아무 일도 하지 않는다."""
    return spaces.GPU(duration=GPU_SECONDS)(fn) if spaces is not None else fn


MODEL = TOKENIZER = ORIGINAL = None
DEVICE = "cpu"
STATUS = "꺼짐(계산기만 사용)"

if ENABLED:
    try:
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        start = time.perf_counter()
        token = os.environ.get("HF_TOKEN") or None
        local = snapshot_download(REPO, token=token)
        TOKENIZER = AutoTokenizer.from_pretrained(os.path.join(local, STACK[-1]))
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
        revision = getattr(model.config, "_commit_hash", None)
        if type(model).__name__ != "Qwen3_5ForCausalLM":
            raise RuntimeError(f"Qwen3_5ForCausalLM이 아니라 {type(model).__name__}를 읽었어요.")
        for name in STACK:
            # torch_device="cpu": ZeroGPU에서는 torch.cuda.is_available()이 늘 True라 peft가 어댑터를 "cuda"로 바로 읽는다.
            # 주 프로세스에는 GPU가 없어 그때 CUDA가 "No CUDA GPUs are available"로 망가지고, 이후 모든 GPU 호출이 실패한다.
            # 그래서 CPU에서 읽고 CPU에서 병합한 뒤 마지막에 한 번만 cuda로 보낸다(ZeroGPU 문서의 방식).
            model = PeftModel.from_pretrained(model, os.path.join(local, name), is_trainable=False,
                                              torch_device="cpu").merge_and_unload(safe_merge=True)
        if torch.cuda.is_available():  # ZeroGPU에서는 spaces가 torch를 고쳐 늘 True. 모듈을 읽을 때 cuda에 올린다
            DEVICE = "cuda"
        elif torch.backends.mps.is_available():
            DEVICE = "mps"
        MODEL = model.requires_grad_(False).eval().to(DEVICE)
        STATUS = f"준비됨({BASE} + {' → '.join(STACK)}, {DEVICE})"
        print(f"[tastefit_model] {STATUS}, {time.perf_counter() - start:.0f}초", flush=True)
    except Exception as error:  # 토큰이 없거나 내려받기에 실패하면 계산기만 쓴다
        traceback.print_exc()
        MODEL = TOKENIZER = None
        STATUS = f"불러오지 못함: {type(error).__name__}: {str(error)[:300]}"
        print(f"[tastefit_model] {STATUS}", flush=True)


if COMPARE and MODEL is not None:
    try:
        # 병합 해제로 생기는 BF16 반올림 오차 없이 같은 버전의 원본을 쓴다. 새로 내려받지 않는다.
        base = AutoModelForCausalLM.from_pretrained(
            BASE, revision=revision, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        ORIGINAL = base.requires_grad_(False).eval().to(DEVICE)
        print(f"[tastefit_model] LoRA 비교 준비됨 (ON, OFF, {revision}, {DEVICE})", flush=True)
    except Exception:
        traceback.print_exc()  # 비교용 원본을 읽지 못해도 기존 도구 호출은 계속 제공한다.


def ready() -> bool:
    return MODEL is not None and TOKENIZER is not None


def comparison_ready() -> bool:
    return ready() and ORIGINAL is not None and ORIGINAL is not MODEL


def comparison_gpu(fn):
    return spaces.GPU(duration=45)(fn) if spaces else fn


def compare_explanations(messages: list[dict]) -> dict:
    """동일한 토큰과 실험 07의 자유 설명 설정으로 ON과 OFF를 새로 생성한다."""
    import torch
    from transformers import GenerationConfig

    if not comparison_ready():
        raise RuntimeError("설명 비교 모델이 준비되지 않았어요.")
    prompt = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = TOKENIZER(prompt, return_tensors="pt", add_special_tokens=False).to(MODEL.device)
    length = inputs["input_ids"].shape[1]
    config = GenerationConfig(max_new_tokens=192, do_sample=False, pad_token_id=TOKENIZER.pad_token_id,
                              eos_token_id=MODEL.generation_config.eos_token_id, repetition_penalty=1.,
                              use_cache=True)
    stop = config.eos_token_id
    ends = set(stop if isinstance(stop, (list, tuple)) else [stop])
    result = {}
    with torch.inference_mode():
        for key, model in (("on", MODEL), ("off", ORIGINAL)):
            output = model.generate(**inputs, generation_config=config)
            ids = output[0, length:].tolist()
            text = TOKENIZER.decode(ids, skip_special_tokens=True).strip()
            if not text:
                raise ValueError("설명 모델에서 빈 답이 나왔어요.")
            result[key] = {"text": text, "cut": ids[-1] not in ends}
    return result


def generate(messages: list[dict]) -> str:
    """평가(lor/04 eval_v3_vllm)와 같은 설정으로 답 하나를 만든다. GPU 함수 안에서 불러야 한다."""
    import torch

    prompt = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = TOKENIZER(prompt, return_tensors="pt", add_special_tokens=False).to(MODEL.device)
    with torch.inference_mode():
        out = MODEL.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=TOKENIZER.pad_token_id)
    return TOKENIZER.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
