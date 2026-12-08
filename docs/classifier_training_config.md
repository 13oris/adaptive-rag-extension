# T5-Large 질문 복잡도 분류기 학습 설정

원본은 `t5-large` 전체 학습, AdamW, 학습률 3e-5, 학습 배치 32, 입력 최대 길이 384, stride 128, 15/20/25/30/35 epoch를 사용한다. 원본 XL 스크립트의 Train은 공식 Binary+Silver이고 Validation은 XL Silver valid다. Phase 3의 검증·평가 분할은 QA 최종 roster와 겹치는 Silver valid를 제외해 잠갔다. [공식 학습 스크립트](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run/run_large_train_xl.sh) · [데이터 감사](classifier_data_audit.md)

전체 FP32 AdamW는 T5-Large 737,668,096개 가중치에서 파라미터·gradient·두 optimizer moment만 약 11.0GiB가 필요하다. 여기에 activation, 임시 버퍼, 시스템 메모리가 추가된다. Phase 3에서는 LoRA를 사용해 학습 가능한 파라미터를 **2,359,296개**로 줄였다. [PEFT 0.18 LoRA 설정](https://huggingface.co/docs/peft/v0.18.0/package_reference/lora)

| 항목 | 적용값 |
| --- | --- |
| base 및 tokenizer | `google-t5/t5-large` 리비전 `150ebc2c4b72291e770f58e6057481c8d2ed331a`, 고정 fast tokenizer |
| 입력과 목표 | 원본처럼 질문만 토크나이즈하고 라벨 한 글자와 EOS를 teacher forcing. cap 384, 실제 학습 최대 93토큰 |
| 라벨 토큰 | A=71, B=272, C=205, EOS=1. 각 후보가 단일 토큰과 EOS로 인코딩되는지 실제 확인 |
| LoRA | rank 8, alpha 16, dropout 0.05, q/v, bias 고정 |
| 장치와 정밀도 | Apple M3 `mps:0`, FP32, CPU fallback 비활성, 기본 MPS watermark |
| 파일럿 | Train 전용 256예제, 마이크로배치 1 × 누적 16, 16 업데이트, lr 1e-4 고정 |
| 본 학습 | 전체 Train 분할, 마이크로배치 8 × 누적 2, lr 1e-4에서 선형 감소, 3 epoch, seed 13370 |
| 옵티마이저 | AdamW, weight decay 0, gradient clip 1.0, gradient checkpointing 비활성 |
| 메모리 | 사용하지 않는 MPS 캐시를 본 학습에서 4회마다 반환. validation 배치 8 및 주기적 cache 반환 |
| 체크포인트 | 독립 Validation macro-F1 최대 기준, 동률은 NLL 최소. patience 2, Calibration 및 Test 격리 |

파일럿은 고정 Train probe의 손실이 18.42088 → 17.90114로 감소했다. 같은 Train probe 8개에서 어댑터 재로딩 전후 A/B/C logit 최대 차이는 0이었다. 본 학습 첫 시도인 마이크로배치 16은 157개 업데이트까지 기록했고 MPS driver 샘플 14.83GiB와 경고 수준 압력이 관측돼 중단했다. 유효 배치 16을 유지하면서 마이크로배치와 캐시 반환 주기를 조정한 뒤 전체 3 epoch와 486 업데이트를 완료했다. [파일럿 기록](../results/phase3/pilot/run.json) · [중단한 학습 시도](../results/phase3/attempts/batch16/run.json) · [완료한 학습](../results/phase3/training/run.json)

16GiB에서 검증된 구성은 FP32 LoRA다. BF16 옵션은 탐색용이며 해당 정밀도의 품질과 메모리는 실측하지 않았다.

## 재현 명령

저장소 루트에서 실행한다. Phase 2가 설치된 ARM64 가상환경과 고정된 공식 체크아웃을 사용한다. 데이터와 어댑터는 Git 제외 작업 캐시에 저장한다. `ADAPTIVE_RAG_UPSTREAM` 및 `LOCAL_M3_VENV`로 기존 위치를 지정할 수 있다.

이번 실측 작업 폴더에서는 저장소 루트 기준 `ADAPTIVE_RAG_UPSTREAM="$PWD/../../../x20/work/Adaptive-RAG"`, `LOCAL_M3_VENV="$PWD/../../.venv-local-m3"`를 내보낸 뒤 실행했다. 다른 디렉터리에서 재현할 때에는 준비된 공식 체크아웃 및 가상환경 경로를 지정한다. 공식 체크아웃은 `data.tar.gz`와 `processed_data.tar.gz`를 포함하며, 가중치는 Phase 2의 로컬 모델 캐시에서 읽는다. [Phase 2 설치 및 서비스 재현](local_architecture.md)

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
phase3_py="${LOCAL_M3_VENV:-.venv-local-m3}/bin/python"
"$phase3_py" -m pip install --only-binary=:all: -r requirements/local-m3-phase3.txt
"$phase3_py" scripts/prepare_phase3_data.py --output results/phase3/reproduced/data_audit.json
"$phase3_py" scripts/train_phase3_classifier.py \
  --pilot-updates 16 --micro-batch 1 --accumulate 16 --cache-every 0 \
  --telemetry-every 2 --adapter-run pilot-rerun --output results/phase3/reproduced/pilot
"$phase3_py" scripts/train_phase3_classifier.py \
  --epochs 3 --precision fp32 --micro-batch 8 --accumulate 2 --cache-every 4 \
  --adapter-run full-rerun --output results/phase3/reproduced/training
"$phase3_py" scripts/phase3_classifier_inference.py evaluate --batch-size 12 \
  --training-run results/phase3/reproduced/training/run.json \
  --output results/phase3/reproduced/evaluation
```

기록된 어댑터의 실행 또는 임의 질문 분류는 아래 명령을 사용한다. Argmax 종단 간 스크립트는 분류기 프로세스가 완료된 뒤 Phase 2 서비스를 시작한다.

```bash
"$phase3_py" scripts/phase3_classifier_inference.py route \
  --question 'What is the capital of France?' \
  --output results/phase3/reproduced/manual
./scripts/reproduce_phase3_argmax.sh results/phase3/reproduced/argmax
# 새로 학습한 어댑터를 사용할 때
./scripts/reproduce_phase3_argmax.sh results/phase3/reproduced/argmax-rerun \
  results/phase3/reproduced/training/run.json
```
