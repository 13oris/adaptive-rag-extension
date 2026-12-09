# 동결 Phase 5.5 정책의 독립 실제 실행 평가

미관측 CUDA Live 100문항 및 봉인 MPS QA Test 30문항은 이번 분석에서 평가하지 않았다. 1차 분석은 **Hybrid 대 Raw Argmax**다. Phase 5의 기존 0–1 비용과 Balanced, 수정 Empirical, 고정 A/B/C, 예산 매칭 대조군, posterior 순열 및 Oracle을 2차 비교에 포함한다. F1 감소 1%p와 평균 검색 비용을 함께 보고한다. 평가 결과는 동결 정책의 재선택에 쓰지 않는다.

## 기존 Colab 실행 연결

Notebook 01의 기본 checkout은 shallow다. 새 Colab에서 Phase 5.5 최종 SHA를 checkout할 때 Notebook 01의 세 번째 단계에서 `checkout(REPO, ...)`의 바로 다음과 `del GIT_ENV` 사이에 아래 코드를 추가한다. 이렇게 하면 정책 동결 커밋이 최종 커밋의 조상인지 검증할 수 있다. 기존 Colab이 예전 코드로 고정 전략을 실행 중이면 해당 런타임은 건드리지 않고 Phase 5.5 집계를 별도 체크아웃에서 실행한다.

```python
cmd = ['git', '-C', str(REPO)]
if subprocess.check_output(cmd + ['rev-parse', '--is-shallow-repository'], text=True).strip() == 'true':
    subprocess.run(cmd + ['fetch', '--unshallow',
                          'https://github.com/13oris/adaptive-rag-extension.git', REVISION],
                   env=GIT_ENV, check=True)
```

- Notebook 06이 저장하는 `results/live/cuda_original/<dataset>/routes`와 `fixed`를 사용한다. 기존 실행은 같은 체크아웃과 실행 경로를 유지해 마칠 수 있다. Phase 5.5 집계는 이 브랜치에서 별도 실행하며 원래 Drive 결과를 수정하지 않는다.
- 고정 A/B/C 결과 **900행**과 batch-size-1 분류기가 모두 끝난 뒤 `paired`를 실행한다. 데이터셋별로 명단, 질문 text SHA, classifier checkpoint 및 실행 protocol을 검증한다.
- 결과는 미관측 MuSiQue·2Wiki 100문항과 이전 관찰 SQuAD·NQ·TriviaQA·HotpotQA 200문항으로 나뉜다. 각 데이터셋 50개다. GPU와 Attention 설정이 다르면 실행 디렉터리를 따로 유지한다.

```bash
LOCK=63a90d8e2328dccda6642a055f9a4d70dc7de09a
python scripts/phase55_live.py plan --device cuda --policy-commit "$LOCK" \
  --routes-root "$LIVE_ROOT" --output "$LIVE_ROOT/phase55_plans"

python scripts/phase55_live.py paired --device cuda --policy-commit "$LOCK" \
  --routes-root "$LIVE_ROOT" --runs-root "$LIVE_ROOT" --output "$LIVE_ROOT/phase55_paired"
```

`plan`은 모델 기반 정책 각각에 대해 `dataset, question_id, strategy` JSONL을 내보낸다. 데이터셋별 별도 실제 정책 실행에는 `colab_runs.py live --mode policy --policy-plan .../hybrid.jsonl`을 사용한다. 기존 Argmax는 같은 posterior로 실행한다. Oracle은 평가용이며 실행 계획을 만들지 않는다.

## 봉인 MPS QA Test 30문항

원래 Phase 4 봉인 명단의 ID, 순서 및 hop을 유지한 읽기 호환 manifest를 동결했다. 이 manifest는 이전 Drive 목록의 체크섬과 일치하는 `musique_dev.jsonl`을 참조한다. 평가에 들어갈 때 기존 Full MuSiQue BM25와 검증한 FLAN-T5-XL을 사용한다. 실행 데이터는 CUDA와 별도 경로에 기록한다.

```bash
LOCK=63a90d8e2328dccda6642a055f9a4d70dc7de09a
MANIFEST=configs/phase5_5_sealed_mps_manifest.json
python scripts/colab_runs.py classify --manifest "$MANIFEST" --dataset musique --count 30 \
  --device mps --musique "$MUSIQUE_DEV" --adapter "$ADAPTER" --output "$MPS_ROOT/musique/routes"

python scripts/colab_runs.py live --manifest "$MANIFEST" --dataset musique --count 30 \
  --device mps --musique "$MUSIQUE_DEV" --attention blocked --revision "$(git rev-parse HEAD)" \
  --routes "$MPS_ROOT/musique/routes" --mode fixed --output "$MPS_ROOT/musique/fixed"

python scripts/phase55_live.py paired --device mps --policy-commit "$LOCK" \
  --routes-root "$MPS_ROOT" --runs-root "$MPS_ROOT" --output "$MPS_ROOT/phase55_paired"
```

## 비교 단위와 실패

실제 고정 결과를 모든 정책의 동일 질문×전략 triplet에 적용한다. 완결된 최종 실패는 EM/F1=0으로 포함하고 관측된 BM25 호출·토큰·warm 전략 지연은 그 최종 시도의 값을 저장한다. 부분 결과 및 누락된 전략은 완결 집계 단계에서 오류로 처리한다. Paired replay의 시간은 답변 생성과 검색의 측정 지연을 재사용하며 분류·다시 실행 비용은 포함하지 않는다. 두 정책의 연속 실제 latency를 주장하려면 같은 환경에서 별도의 연속 타이머로 측정한다.

[고정 정책 설정](../configs/phase5_5_frozen_policy.json) · [기존 Colab Notebook](../notebooks/colab/06_live_evaluation.ipynb)
