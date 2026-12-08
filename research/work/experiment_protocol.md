# 실험 프로토콜

**분석 설계 · 실제 성능 검정 전.** 원본에서 캐시한 질문별 응답을 사용한다. 정책은 질문만 받고 전략을 고른다. 평가기만 선택된 실제 응답·정답·실행 단계에 접근한다.

## 1. 데이터와 고정 순서

| 부분 | 출처 | 용도 |
|---|---|---|
| Train | 원본 dev_500, 데이터셋별 약 400개 | TF-IDF·복잡도 classifier·전략별 품질·C 비용·비대칭 행렬 |
| Validation | 원본 dev_500, 데이터셋별 약 100개 | classifier/utility hyperparameter, temperature, 예산 운영점, 혼합 확률, risk threshold |
| Test | 원본 test, 데이터셋당 500개 | 잠근 정책 평가 1회와 사후 진단 |

원본 데이터셋 6개 모두 포함한다. 분할은 모델 간 공유한다. 같은 정규화 질문, 원본 ID 충돌, 데이터셋 간 near-duplicate 검토 결과를 묶어 group split한다. dev/test 충돌 시 dev 그룹을 제거하고 감사 로그를 남긴다. 입력 질문 외에는 런타임에 gold, dataset/hop metadata, chain, 결과, step, 다른 전략의 답안 또는 qid 문자열을 사용하지 않는다. 시드 42, 분할 manifest 및 SHA, 설정, estimator와 policy artifact를 고정한다. 원본 silver/valid는 test-derived이므로 개발과 early stopping에 사용하지 않는다. 역사적 수치는 별도 표로 인용한다.

## 2. 비교 정책

| 정책 | 선택 방식 | 입력·비용 |
|---|---|---|
| Always No Retrieval / Single-step / Multi-step | 모든 질문 A / B / C | 라우터 비용 0, 실행 단계 각각 반영 |
| Original Adaptive-RAG · published | 원 논문의 Table 1과 Table 2 값을 별도로 기재 | 공개 archive에 동결된 선택·가중치가 없어 paired replay로 산정하지 않는다. 향후 입수 시 원 실험 이력과 test-derived validation 여부를 기록 |
| Adaptive-RAG reproduction · clean | 같은 세 라벨을 로컬 3-class text classifier로 학습, argmax | 공식 모델의 대체 baseline이며 정확한 재현으로 주장하지 않는다. T5-large 독립 재학습은 선택 |
| Simple Cost-Sensitive | hard predicted class의 empirical EM·단계 평균에 고정 후보 가중치 적용 | train 표, validation 계수. 단위는 EM probability/step |
| Uncertainty-Aware · Method A | 전체 posterior에 클래스별 EM 손실 및 비용 표를 결합 | raw posterior vs validation Temperature Scaling. confidence threshold escalation은 별도 대조군 |
| MBA-RAG-style reward regression | train의 세 arm에서 EM−λ·step을 직접 회귀, validation에서 동결 | 공통 TF-IDF, full-information 비교. 공식 ε-greedy 재현과 구별 |
| Multi-label argmax | 각 전략별 EM 확률 최대 전략 | Proposed와 같은 heads, 비용 예측을 끈 대조군 |
| Proposed · Method B+C | 전략별 EM 확률과 C 비용을 질문별 예측하고 공통 예산 정책으로 선택 | CPU 텍스트 모델, retrieval 없이 선택 |
| Budget-matched mixture | validation에서 고정 전략 및 고정 전략 간 확률 혼합 최적화 | 질문 독립 혼합. held-out 결과는 동일 가중치의 기대 EM·비용, 실제 실행 예는 qid hash로 고정 |
| Oracle Strategy Selection | 사후 관측 결과로 비제약 최대치 및 같은 비용 cap의 최대 EM | 성능 상한 전용. 원 논문 silver-priority oracle과 구별 |

복잡도 router는 (a) argmax, (b) hard-class quality+공통 비용 모델, (c) posterior quality+공통 비용 모델을 모두 비교한다. Method B에도 같은 비용 모델을 넣어서 품질 supervision 효과를 비교한다. posterior-only 후처리에는 train 내부 OOF posterior만 사용한다. confidence escalation은 원래 C이면 유지하고, A/B에서 불확실성이 검증 threshold를 넘으면 한 단계 높은 전략으로 바꾼다. 독립적인 full-text 입력 비용은 각 정책에 모두 반영한다.

## 3. 예산과 검정

- 주 cap **1.0 step/query**. 보조 cap 0, 0.5, 1.5, 2.0, 3.0, 5.0. 정책 후보는 validation에서 실측 step이 cap 이하인 것 중 EM 최대를 택한다. 동률은 비용, 고정 policy id 순으로 결정한다. 테스트에서 cap을 넘으면 위반으로 보고한다. test에서 더 싼 정책으로 바꾸거나 테스트 곡선에서 운영점을 고르지 않는다.
- 질문별로 동일 전략 후보의 실현 비용을 예산 평가에 사용한다. 주 비교는 1.0 cap에서 Proposed 대 budget-matched mixture와 Proposed 대 posterior-only Method A 두 개다. 제약을 만족하는 경우에 대해 paired stratified group bootstrap 10,000회로 차이와 CI를 산출하고 두 사전 비교에 Holm 보정을 적용한다. 표에는 개별 95% CI와 보정 p값을 함께 기재한다.
- bootstrap은 질문 group을 정책 간 동시 재표집하고 데이터셋별 비율을 유지한다. 그룹이 여러 데이터셋에 걸치면 동일 bootstrap 가중치를 사용하고 각 데이터셋 평균은 자체 분모로 정규화한다. 서로 다른 모델의 동일 질문을 독립 표본으로 합치지 않는다. 이 CI는 고정 학습/정책에 조건부다. 학습 seed 및 leave-one-dataset-out은 보조 일반화 검증이다.
- 각 cap에 목표/검증/시험 비용, 실현 차이와 CI, EM/F1/Acc, route 비율, 표본 수를 보고한다. 고정 cap에서는 미집행 비용도 해석하고, 추가 진단으로 실제 step과 EM의 비지배 점을 그린다. 그림의 hindsight envelope는 서술적이며 모델·운영점 선택에 사용하지 않는다. 동일 예산에 실제 비용이 서로 다르면 그대로 표시한다.
- per-dataset 결과와 6개 동일 가중 macro를 본문에 기재한다. 전체 micro, single-hop/multi-hop 집계는 부록으로 낸다. per-dataset 검정은 탐색적으로 표시한다.

## 4. 평가 및 오류 분석

- EM은 정규화된 완전 일치, F1은 답안 토큰 중첩, Accuracy는 원 구현의 답안 포함 여부다. 공식 dataset scorer와 alias 규칙을 우선 적용하고 archived generic/official 지표의 차이를 기록한다. 소수 단위로 계산하고 표에 100을 곱한다. 검색 단계와 BM25 반환 패시지 수는 구별한다.
- Regret은 질의별 최대 품질과 선택 품질의 차이를 평균한 값이다. 예산 regret은 hindsight budget oracle EM에서 정책 EM을 뺀 값이다. 혼합 정책의 기대값에는 fractional 상한을 적용하고 hard routing에는 정수 상한을 적용한다. 제약 위반 정책은 budget regret을 해석하지 않는다.
- Calibration은 실버 라벨 분류와 전략별 EM 확률을 별도로 평가한다. 10개 고정 equal-width bin의 ECE와 reliability, NLL·Brier를 동시 보고한다. 단일 라벨만 있는 하위집합은 AUROC N/A 처리한다. 분류기 신뢰도 기준 risk–coverage는 진단용이며 abstention을 정확도 비교에 섞지 않는다.
- Ablation은 hard vs soft, raw vs calibrated, 대칭 0–1 라벨 손실 vs 경험적 QA 손실, label-only vs direct heads, 고정 평균 C vs query-level C, EM vs F1 target이다. all-correct, all-wrong, 구제/훼손과 큰 regret에서 고정 seed로 30~48건을 추출한다. 한 사람만 판독하면 표본 규모와 한계를 표시한다.
- latency는 캐시 총 runtime과 별개다. 선택기 실측은 Mac에서 동일 스레드·batch=1, 20회 warm-up 후 지정된 300문항을 3회 반복해 p50/p95 및 평균을 보고한다. 동작별 latency/token은 별도 T4 pilot에서만 실행한다. retrieval 인덱스/모델/서버 위치, 배치, warm-up, CUDA sync, prompt/completion token, 총 LLM 호출, router feature 비용을 기록한다. 없으면 N/A로 남긴다.

[연구 질문](research_questions.md) · [구현 명세](implementation_requirements.md)
