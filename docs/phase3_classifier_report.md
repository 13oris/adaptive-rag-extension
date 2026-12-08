# Phase 3 질문 복잡도 분류기 재현

2026-12-08 KST, Apple M3 16GiB, macOS ARM64, Python 3.12.6, PyTorch 2.9.1, Transformers 4.57.3, PEFT 0.18.0. 기준은 공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`와 확장 Phase 2 `d97ae9d`다. Phase 2의 BM25, IRCoT 및 FLAN-T5-XL 생성 경로를 사용한다. [Phase 2 결과](phase2_reproduction_report.md)

## 공식 가중치와 로컬 구성

공식 main HEAD와 공개 릴리스를 다시 확인했다. 공식 XL용 학습 완료 분류기 공개 배포는 확인되지 않았고, 학습 데이터 아카이브는 HTTP 200을 반환했다. 제3자 `illuminoplanet/combined_flan_t5_xl_classifier`의 익명 모델 API는 HTTP 401을 반환해 모델 파일, 학습 계보·라이선스·분할을 검증하지 못했다. 공개된 `LenckCuak/Adaptive-RAG`의 모델 카드는 Apache-2.0 및 6개 데이터셋을 명시하지만, 기록된 훈련 명령의 라벨은 FLAN-T5-XXL용이다. 공개 카드만으로 해당 제3자 시험 분할의 독립성은 검증할 수 없었다. 실측에는 **공식 XL용 데이터로 자체 학습한 T5-Large LoRA**를 사용한다. [공식 릴리스](https://github.com/starsuzi/Adaptive-RAG/releases) · [공개 요청](https://github.com/starsuzi/Adaptive-RAG/issues/16) · [제3자 공개 모델 카드](https://huggingface.co/LenckCuak/Adaptive-RAG)

## 분할과 레이블

공식 Binary+Silver 3,692개를 검증했다. 중복과 QA 최종 데이터에 연결된 유사 문항을 제거한 3,689개를 학습 2,582개와 Validation·Calibration·분류기 Test 각각 369개로 고정했다. 원본 Silver valid는 공식 QA 최종 roster와 겹쳐 체크포인트 선택과 평가에서 제외했다. 실제 3문항 QA 스모크의 질문은 분류기 데이터의 모든 분할과 격리한 공식 MuSiQue QA test에서 가져왔다. [분할 감사](classifier_data_audit.md)

## 소규모 MPS 학습과 메모리 대응

FP32 LoRA 파일럿은 실제 optimizer update 16회를 수행했다. 같은 Train probe의 forward loss는 18.42088 → 17.90114로 감소했다. 저장과 재로딩을 거친 뒤 Train probe 8개의 라벨 logit 최대 차이는 0이었다. 파일럿의 MPS driver 샘플 최대는 4.29GiB였고 시스템 Swap 샘플은 5.09GiB였다. 첫 본 학습 시도는 마이크로배치 16에서 할당 14.83GiB가 관측되고 macOS 압력 경고가 발생해 중단했다. 이후 마이크로배치 8 × 누적 2와 주기적 캐시 반환으로 유효 배치와 FP32를 보존했다. [훈련 재현 설정](classifier_training_config.md) · [파일럿 업데이트](../results/phase3/pilot/updates.jsonl) · [중단 시도 기록](../results/phase3/attempts/batch16/run.json)

## 본 학습 및 어댑터 선택

전체 Train 2,582개로 3 epoch, optimizer update 486회를 Apple GPU `mps:0`에서 수행했다. 모델 로드 이후 학습과 검증에 529.9초가 걸렸다. 업데이트 중앙값은 0.984초였다. CPU fallback은 비활성 상태였다. MPS driver 샘플 최대는 캐시 반환 전 7.59GiB, 반환 후 3.53GiB였다. macOS 메모리 압력은 샘플에서 정상 수준을 유지했고, 최소 여유율은 38%, Swap 사용량은 6.33–6.87GiB였다. Swap은 시스템 전체 사용량이다. [학습 실행 기록](../results/phase3/training/run.json) · [업데이트별 손실 및 메모리](../results/phase3/training/updates.jsonl) · [손실 곡선](../results/phase3/evaluation/loss_curve.png)

| Epoch | Train loss | Validation Accuracy | Validation Macro-F1 | Validation NLL |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.1714 | 0.4688 | 0.3253 | 1.0157 |
| 2 | 0.5834 | 0.5962 | 0.4125 | 0.8644 |
| 3 | 0.4788 | 0.6043 | 0.4145 | 0.8428 |

Validation Macro-F1으로 epoch 3을 선택했다. 어댑터는 Git 제외 캐시 `.cache-local-m3/phase3/adapters/full-fp32-batch8/epoch-03`과 이 작업의 `outputs/phase3_t5_large_lora`에 저장했다. `adapter_model.safetensors`는 9,477,544바이트이며 SHA-256은 `8b379b629aba6c4cd69e299462e7f321d9622384a1511387ee357d642e3fa5e2`다. 별도 Calibration 및 Test는 모델 선택 이후에만 열었다.

## A/B/C 확률 계약

A=71, B=272, C=205는 각각 단일 토큰이며 EOS=1을 확인했다. 질문을 기존 로컬 T5 tokenizer로 변환하고 첫 디코더 위치의 생성 점수에서 이 세 후보를 꺼낸 뒤 FP32 softmax한다. A/B/C 후보별 raw logit과 generation score, 확률, Argmax를 따로 보관한다. 전체 어휘에서 `generate`가 방출한 토큰도 진단에 남긴다. Calibration 분할은 보정 전 확률을 내보내는 데 사용하며 기본 보고 값은 raw 확률이다. [원본 생성 기반 분류](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run_classifier.py) · [로컬 확률 추출](../scripts/phase3_classifier_inference.py)

독립 Test 369개 모두에서 raw logit의 A/B/C Argmax와 생성 점수의 A/B/C Argmax가 일치했다. 공식 첫 토큰 생성 규칙을 재현한 기존 확장 코드 `score_batch`를 같은 어댑터에 적용했을 때도 참조 문항 12개에서 모두 일치했다. 전체 어휘 생성에서도 후보 밖 토큰은 0개였다. 세 확률 합의 최대 절대 오차는 `1.27e-7`이었고 비유한 값 검사를 통과했다. 보정 모델은 적합하지 않았다. [평가 JSON](../results/phase3/evaluation/run.json) · [Test 점수](../results/phase3/evaluation/test_predictions.csv) · [Calibration 점수](../results/phase3/evaluation/calibration_predictions.csv)

## 독립 Test 성능

| 범위 | 문항 | Accuracy | Macro-F1 | Weighted-F1 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6개 전체 | 369 | 0.6612 | 0.4563 | 0.6134 | 0.8029 | 0.4631 | 0.0615 |
| MuSiQue | 53 | 0.4717 | 0.2867 | 0.5417 | 0.8246 | 0.5440 | 0.1096 |

Brier는 문항당 세 클래스의 제곱 오차 합을 평균했다. ECE는 최대 확률 기준으로 폭이 같은 15개 구간을 사용했다. 클래스별 지표와 데이터셋별 지표를 모두 내보냈다. [지표 CSV](../results/phase3/evaluation/metrics_summary.csv) · [혼동 행렬](../results/phase3/evaluation/confusion_matrix.png)

전체 Test에서 A 정답 43개는 B 27개, C 16개로 분류됐다. A의 전체 precision·recall·F1은 모두 0이었고 B/C의 F1은 각각 0.7517/0.6172였다. MuSiQue에서는 A 정답이 1개였으며, C 정답 45개 중 20개를 C로 분류했다. MuSiQue의 분류기 Test 53개와 아래 QA 스모크는 서로 다른 분할이다. 논문 Table 4의 Adaptive-RAG 분류 정확도는 54.52%이며 Figure 3에 혼동 행렬을 제공한다. 두 수치는 학습 방식과 평가 분할이 서로 달라 참고로만 사용한다. [논문 Figure 3](https://aclanthology.org/2024.naacl-long.389.pdf#page=7) · [논문 Table 4](https://aclanthology.org/2024.naacl-long.389.pdf#page=8)

## MuSiQue 실제 Argmax 종단 간 실행

Phase 2와 같은 공식 QA 2-hop·3-hop·4-hop 질문에서 분류기가 선택한 전략을 각각 한 번 실행했다. 질문마다 P(A/B/C)를 기록하고 기존 Elasticsearch 8.19.9 BM25와 FLAN-T5-XL의 MPS 생성 경로를 호출했다. B는 단일 검색, C는 IRCoT다. 분류기 프로세스 종료 후 생성 서비스를 시작했고, 두 모델 모두 `mps:0`에서 CPU fallback을 비활성화했다. [분류기 실행 기록](../results/phase3/argmax/classification/run.json) · [선택 로그](../results/phase3/argmax/classification/routes.jsonl) · [서비스 및 종단 간 실행 기록](../results/phase3/argmax/end_to_end/run.json)

| 질문 ID | P(A) / P(B) / P(C) | 전략 | 생성 답변 | EM / F1 | 검색 / 생성 호출 | 분류 / 종단 간 초 | MPS driver 최대 GiB |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `2hop__511176_22458` | .1151 / .3900 / .4949 | C | UEFA | 0 / 0 | 4 / 5 | 0.125 / 262.60 | 8.45 |
| `3hop1__454441_55349_651302` | .0749 / .5541 / .3710 | B | New York City | 0 / 0 | 1 / 1 | 0.129 / 49.77 | 8.50 |
| `4hop1__668178_765799_282674_759393` | .0779 / .4264 / .4957 | C | Green Bay | 1 / 1 | 5 / 6 | 0.087 / 320.25 | 8.76 |

3건 모두 실행을 완료했고 평균 EM/F1은 각각 0.333이었다. 문항별 지연은 분류와 검색·생성 실행 시간을 합산한다. 로드와 워밍업까지 포함한 전체 파이프라인 벽시계 시간은 704.31초였고, 분류기 로드는 1.01초, 생성 모델 로드는 44.99초였다. 메모리는 순차 프로세스의 샘플에서 최대값을 취했다. 세 문항 중 MPS live 최대는 7.49GiB, Python 프로세스 RSS 최대는 0.50GiB였다. 런타임 로그에 저장한 질문, 원본 평가 점수, 검색·추론 질의, 생성 호출 및 메모리 샘플로 각 실행을 확인했다. [질문별 CSV](../results/phase3/argmax/end_to_end/argmax_summary.csv) · [실제 호출 추적 JSONL](../results/phase3/argmax/end_to_end/argmax_results.jsonl)

## 완료 상태

| 상태 | 항목 |
| --- | --- |
| 완료 | 공식 FLAN-T5-XL용 데이터 교차검증, 독립 분할, MPS 파일럿 및 본 학습, LoRA 저장과 로드, A/B/C 확률 추출, 독립 성능과 혼동 행렬, 실제 Argmax 3문항. 설치 의존성 검증과 기존 단위 테스트 20개가 통과했으며 로컬 서비스의 8000·8010·9200 포트를 해제했다. |
| 일부 재현 | 공식 분류기 체크포인트 공개 배포를 확인하지 못했다. 공식 XL용 데이터에서 로컬 LoRA를 학습하고 독립 분할을 적용했다. 품질 평가에서 A 선택은 0건이었다. |
| 실패 후 복구 | 마이크로배치 16은 macOS 메모리 압력으로 중단했다. 마이크로배치 8, 누적 2와 주기적 캐시 반환으로 같은 유효 배치에서 본 학습을 완료했다. |

확률 보정 학습, Cost-Sensitive Routing, 손실 행렬 추정과 전체 QA 재실행은 Phase 4 범위에 둔다. [Phase 4 비교 계획](phase4_plan.md)
