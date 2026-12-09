# Phase 6 CUDA Live 실행 및 연결

정책은 Offline Development에서 동결했다. Colab에서는 동일 T5-Large LoRA 체크포인트로 A/B/C 확률을 계산해 Raw Argmax와 Balanced를 실행하거나, 실제 CUDA 고정 A/B/C 답변을 paired replay로 재사용한다. Live 결과에 따라 손실, 비용, temperature, λ를 다시 선택하지 않는다. CUDA QA 실행은 별도 작업이다.

## Colab 순서

1. Notebook 01에서 이 브랜치의 Phase 6 커밋을 checkout하고 GPU, Drive, 어댑터 및 asset 경로를 확인한다. Notebook 02에서 기존 LoRA와 FLAN-T5-XL을 확인한다.
2. Notebook 03에서 데이터셋에 대응하는 전체 BM25 코퍼스를 인덱싱하거나 복원한다. 같은 Phase 4 질문을 쓰는 Notebook 04의 CUDA 10문항×A/B/C 점검으로 처리량을 확인한다.
3. Notebook 06에서 준비된 코퍼스의 `DATASETS`만 선택한다. `COUNT=10`으로 순서 고정 파일럿을 시작해 20/50으로 확대한다. 분류기는 dataset별 50문항을 처음에 batch size 1로 계산한다. `fixed`로 수집한 A/B/C 답변과 시도 파일을 Drive에 보존한다.
4. 실제 선택 전략의 별도 실행이 필요하면 `RUN_LIVE_ARGMAX=True`, `RUN_LIVE_BALANCED=True`를 설정한다. `phase6_plans`에는 `raw_argmax.jsonl`, `balanced.jsonl`, `quality.jsonl`, `efficiency.jsonl`과 입력 정책·manifest·분류기 증빙 해시가 저장된다. `colab_runs.py live --mode policy --policy-plan .../balanced.jsonl`은 이 계획이 지정한 전략만 실제 실행한다.
5. 고정 CUDA 전략 결과가 6개×50문항×3전략 즉 900개 terminal row로 준비되면 `RUN_PAIRED_PHASE6=True`로 비교표와 bootstrap을 집계한다. CUDA 설정과 manifest 및 분류기 체크포인트를 검증하며 미관측 100문항과 이전 관찰 200문항은 독립된 표로 출력한다.

[Notebook 06](../notebooks/colab/06_live_evaluation.ipynb) · [Colab 환경 가이드](colab_setup_guide.md) · [고정 정책](../configs/phase6_frozen_policy.json) · [Live manifest](../configs/colab/live_test_manifest.json)

## 명령행 연결

Notebook 06의 `LIVE_ROOT`에 해당하는 경로는 일반적으로 Drive의 `results/live/cuda_original`이다. 각 데이터셋 하위의 `routes`와 `fixed`를 읽는다. 기존 Phase 4.5 커밋에서 시작한 실행은 그 체크아웃을 유지한 채 기존 결과 디렉터리에서 마무리할 수 있다. 최신 체크아웃의 아래 집계 명령을 별도로 사용하면 그대로 읽는다. 서로 다른 런타임 파일을 같은 실행 경로에 덮어쓰면 기록된 프로토콜 검사가 재개를 막는다.

```bash
python scripts/phase6_live.py plan --device cuda \
  --routes-root "$LIVE_ROOT" --output "$LIVE_ROOT/phase6_plans"

python scripts/phase6_live.py paired \
  --routes-root "$LIVE_ROOT" --runs-root "$LIVE_ROOT" \
  --output "$LIVE_ROOT/phase6_paired"
```

포팅 검증으로 실제 300문항에 같은 체크포인트를 CPU FP32로 적용해 계획 JSONL 네 개를 내보냈다. 이것은 classifier-only 입력 점검이다. GPU별 수치 차이를 관리하려면 최종 CUDA 실행 계획은 Colab의 posterior로 내보낸다. CPU 계획의 위치는 로컬 Git 제외 경로 `.cache-local-m3/phase45/phase6_live_cpu_plans/`다.

## 결과의 측정 단위

- Paired replay의 지연은 실제로 수집한 고정 전략의 warm 실행시간을 재사용한 값이며 분류 비용이 포함되지 않는다.
- 별도 Argmax/Balanced 실행의 지연은 해당 전략의 warm wall time과 별도 batch-size-1 분류시간의 합이다. 연속된 한 요청의 wall clock을 주장하려면 단일 타이머로 따로 측정해야 한다.
- Paired replay 집계에서 실패 문항을 보존하고 EM/F1은 0으로 계산한다. Live `steps`는 실패 여부에 상관없이 최종 시도에서 실제 수행된 BM25 호출 수다. 원본 Step 대리변수는 Offline 표에 사용한다. Live token 및 latency는 최종 시도 관측치이며 각 재시도 기록은 Drive에 별도로 보존된다.
- 미관측 100문항은 MuSiQue와 2WikiMultiHopQA 50개씩이다. 나머지 200개는 SQuAD, NQ, TriviaQA, HotpotQA에서 과거 관찰된 평가 문항이다. 100문항 결과를 6개 데이터셋의 독립 일반화로 해석할 수 없다.
