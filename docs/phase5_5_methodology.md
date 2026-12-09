# Phase 5.5 라우터 방법과 잠금 기준

## 자료와 평가 경계

Phase 5의 커밋 `d71eb34907ae38ddd3643fa52983f50e610c1f16`과 동결 정책 `c3e3dac5fe502c0be63f8ab1e0e0e03a93ea8c06`을 기준으로 별도 브랜치에서 진행했다. Phase 5의 라우터와 결과는 그대로 두고 M0, M1, M2에 재사용한다.

공식 FLAN-T5-XL Dev triplet과 분류기 네 분할의 질문 ID·정규화 텍스트·검토된 문자 3–5 gram cosine 0.95 이상 근접 교차를 대조한다. 역사 QA Test, 이전 smoke, 공식 프롬프트, Live 300개, MPS Dev 및 봉인 MPS Test도 같은 방식으로 제외 경계에 둔다. 이때 보호 자료의 평가 결과는 읽지 않는다. 감사에서 보호 분할과 겹친 Dev 문항의 품질을 집계할 때는 공식 **Dev 캐시의 A/B/C 결과**만 사용한다.

수정 Dev에는 기존 1,707개와 분류기 **Train**에만 ID 또는 정규화 질문이 겹친 허용 문항 902개를 합친다. 동일한 Phase 3 LoRA로 Train 902개의 posterior를 저장한다. 이 확률은 분류기 학습 내 예측이다. 그룹 교차검증에서 라우터가 홀드아웃이 되어도 분류기의 독립 평가가 되지 않는다. 분류기까지 cross-fitting을 하려면 데이터 분할별 새 LoRA와 확률이 필요하다. 이번에는 새 분류기 학습을 하지 않고 clean-only와 Train 재사용 성능을 따로 보고한다. MPS Dev 30개는 보조 참조이고 Offline 손실 추정에는 사용하지 않는다.

## 연구 정책

`Regret_i(s) = max_t F1_i(t) − F1_i(s)`이고 `L_emp(s,y)`는 라벨 `y`별 평균 regret이다. 공식 Silver Label은 각 전략의 upstream 정규화 정답 파일에서 A→B→C 순서로 처음 성공한 라벨이다. 성공한 전략이 없을 때 라우터 적합용 대체 라벨은 단일 홉 B, 멀티 홉 C다. 대체 라벨과 실측 성공 라벨은 저장 단계에서 구분한다. 세 F1이 모두 0인 문항은 세 regret을 모두 0으로 포함한다. [공식 Silver·binary 생성 코드](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/preprocess/preprocess_utils.py)

`D = max_{s,y} L_emp(s,y) > 0` 하나로 3×3 전체를 나눈다. 같은 비율로 모든 셀을 변환해 비대칭 및 대각선의 상대적 크기를 보존한다. 폴드 적합에서 행렬과 D를 동시에 적합한 뒤 검증 fold에 적용한다. 0–1 행렬과 값 범위를 맞춘 뒤 다음 위험을 계산한다.

`L_hybrid = (1−α) L_01 + α (L_emp / D)`

`Risk(s,q) = sum_y P(y|q) × L_hybrid(s,y) + λ C(s)`

α=0은 정확히 0–1 행렬, α=1은 정규화 경험 행렬이다. λ는 정규화된 상대 손실에서 C 전략의 전체 비용에 곱하는 계수다. α=1에서 raw empirical 기준 λ는 `D × λ`다. Phase 5 고정 Step 비용 벡터를 모든 정책에 그대로 적용한다. raw posterior, 동점 A→B→C를 유지한다. 0–1 λ=0의 Raw Argmax 동일성과 blend 끝점을 단위 테스트한다.

| 번호 | 정책 |
| --- | --- |
| M0 | 고정 LoRA Raw Argmax |
| M1 | Phase 5 0–1 손실 + 비용, 기존 λ |
| M2 | Phase 5 경험 손실 Balanced, 기존 행렬과 λ |
| M3 | 수정 Dev의 정규화 경험 손실, α=1 |
| M4 | 수정 Dev의 Hybrid, 0<α<1 |
| M5 | 고정 A, B, C |
| M6 | M4 Dev 예측 비용에 맞춘 정적 혼합 기대값 및 A/C 무작위 로터리 |
| M7 | 데이터셋 내에서 posterior를 섞은 동일 M4 |
| M8 | 문항별 최대 F1을 사후 선택하는 Oracle |

M6의 정적 혼합은 Dev 평균 F1이 가장 높은 고정 비율을 기준으로 한다. 무작위는 정수 할당량을 seed로 순열한다. 실제 질문의 C 관측 Step 때문에 역사 재분석의 realized 비용은 Dev에서 맞춘 기대 비용과 다를 수 있다. M3와 M4는 Phase 5 결과를 관찰한 뒤 설계한 탐색적 보완 방법이다.

## Development 내부 검증과 잠금

seed 13370, 질문 그룹 기반 5 겹 outer 및 각 outer의 학습부에서 4 겹 inner를 사용한다. 질문 그룹이 부족한 dataset×라벨 셀은 같은 데이터셋에서 가장 큰 라벨 층에 합친다. α 후보는 0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0이다. λ 후보는 0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0이다. 최종 선택은 전체 수정 Dev의 out-of-fold dataset macro를 사용한다. 별도 nested 요약은 각 outer의 검증부 결과에 inner 선택을 적용하며, Dev의 혼합 표본과 두 출처별로 결과를 제시한다.

Argmax 대비 F1 감소가 1%p 이내이고 상대 Step 절감이 최소 1%인 설정에서 평균 Step을 최소화한다. 적응 정책에는 두 개 이상의 전략과 1% 이상인 보조 전략 비중을 요구한다. 이런 후보가 있으면 퇴화 후보와 분리해 우선 선택한다. 비용·품질 조건만 충족한 퇴화 후보는 적응 성공으로 보지 않는다. 해당 조건을 충족하는 후보가 전혀 없으면 비교를 위해 F1 최상 설정을 보존하고 제약 미충족을 기록한다. 동점이면 Step, F1, α, λ 순으로 정렬한다. 최종 설정의 행렬과 스케일은 전체 수정 Dev에서 다시 적합한다.

역사 Test를 평가하기 전에 M4 대 M0을 1차 비교, M1/2/3 및 대조군을 2차 비교로 동결한다. 고정 정책의 Git commit, 체크섬, 체크포인트, 원래 Live manifest, MPS 봉인 manifest의 해시를 저장한다. 이후 역사 Test는 기존 3,000문항에 대한 탐색 재분석이다. 차이는 데이터셋 층화 및 문항 pairing을 유지하는 percentile bootstrap 2,000회로 보고하며 학습·튜닝 불확실성까지 포함한 구간으로 해석할 수 없다.

[기존 Phase 5 평가](phase6_offline_results.md) · [독립 실행 연결](phase6_independent_evaluation_plan.md)

## 결과 재현

저장소 루트에서 고정 공식 체크아웃 경로를 `ADAPTIVE_RAG_UPSTREAM`에 지정하고 `requirements/strategy.txt`의 환경을 사용한다. `ASSETS`는 Phase 4.5 Drive 이전 파일 중 `artifacts`의 로컬 복사본이다. 기존 Phase 4.5 posterior 및 replay export는 Git 제외 경로 `.cache-local-m3/phase45/offline-mps/`에 있다. `--phase45`로 별도 위치를 지정할 수 있다.

```bash
python scripts/run_phase55.py historical --cache "$ASSETS/replay.jsonl.gz" \
  --policy-commit 63a90d8e2328dccda6642a055f9a4d70dc7de09a
python scripts/plot_phase55.py
python -m unittest discover -s tests -v
```

Dev 단계의 명령 순서는 같은 `run_phase55.py`의 `audit` → `classify-train` → `freeze`다. `audit`과 `freeze`는 동일한 `--cache`, `--musique`, `--two-wiki` 자산을 사용한다. `classify-train`은 `--adapter`로 epoch-03을 확인하고 MPS에서 batch size 12로 허용된 Train 902문항의 확률만 추출했다. 동결 정책이 이미 있는 checkout에서는 감사와 동결 출력을 보호한다.
