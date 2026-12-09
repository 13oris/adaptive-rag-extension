# Phase 3.5 분류기 검증

**판정은 기존 Phase 3 분류기 유지다.** 같은 분류기의 확률로 라우팅 정책을 비교하는 데 사용한다. 전체 데이터에서 고정 다수 클래스 기준선을 넘었고, 세 클래스의 확률에 라벨 구별 정보가 관측됐다. MuSiQue 내부의 정확도와 Macro-F1은 Train에서 정한 C 고정 기준선보다 낮았다. 그 상태를 기록한 뒤 MuSiQue Development에서 실제 QA 품질과 비용을 측정한다. 분류기 체크포인트와 raw 확률을 고정하고, 보정 확률은 별도 열에 보존한다.

## 학습 데이터와 실행 재감사

- 공식 Adaptive-RAG `0c88670af8707667eb5c1163151bb5ce61b14acb`의 데이터 아카이브와 멤버 SHA-256을 검증했다. FLAN-T5-XL Silver train 1,292개와 Binary 2,400개의 합이 공식 결합 파일 3,692개와 정확히 일치했다. 공식 Silver Validation 1,350개 전부가 공식 QA Test와 겹쳐 사용 범위에서 제외됐다. [Phase 3 데이터 감사](classifier_data_audit.md)
- 유효한 결합 풀에서 동일 라벨 중복 2개를 접고, 공식 QA Test와 유사 문구 그룹에 걸린 1개를 제외해 3,689개를 잠갔다. 스크립트로 네 분할을 재구성해 로컬 분할과 행 단위까지 비교했으며, 네 파일들의 SHA-256도 동일했다. 분할 간 ID, 정규화 질문, 유사 그룹의 교집합은 모두 0이었다. 공식 QA Test 3,000개에 대해서도 분할과 질문 ID·정규화 텍스트의 중복을 재검사했다. 유사 문구 검사는 문자 n-gram cosine 0.95와 수동 검토표를 사용한다. 의미만 같은 문장의 전수 탐지를 보장하는 절차는 아니다.
- FP32 MPS 로그의 486회 업데이트와 3개 epoch의 Validation 결과를 재확인했다. Validation Macro-F1 최대, 동률이면 NLL 최소 기준으로 세 번째 epoch를 선택했다. 기본 MPS 워터마크와 CPU fallback 비활성 설정도 로그에서 확인했다.
- 어댑터 SHA-256을 검증한 뒤 MPS에서 네 분할 3,689개를 다시 추론했다. Calibration·Test 각 369개에서 기존 Argmax가 모두 일치했고 **최대 raw logit 차이는 0.0**이었다. A/B/C 토큰 ID `71/272/205`와 EOS `1`을 확인했다. 비정상 확률, 후보 외 첫 생성 토큰, raw logit과 생성 점수의 Argmax 불일치는 각각 0건이었다. 기존 Test는 성능 진단에 사용했으며 모델·하이퍼파라미터 선택에 사용하지 않았다. [기계 판독 감사 및 분류 지표](../results/phase3_5/classification_metrics.json)

## 클래스 분포 및 기준선

| 분할 | 전체 gold A / B / C | 전체 예측 A / B / C | MuSiQue gold A / B / C | MuSiQue 예측 A / B / C |
| --- | ---: | ---: | ---: | ---: |
| Train | 296 / 1,308 / 978 | 0 / 1,719 / 863 | 4 / 49 / 316 | 0 / 206 / 163 |
| Validation | 41 / 188 / 140 | 0 / 246 / 123 | 0 / 7 / 45 | 0 / 29 / 23 |
| Calibration | 43 / 187 / 139 | 0 / 250 / 119 | 1 / 7 / 45 | 0 / 32 / 21 |
| Test | 43 / 187 / 139 | 0 / 252 / 117 | 1 / 7 / 45 | 0 / 31 / 22 |

| 범위와 분할 | Accuracy | Balanced Accuracy | Macro-F1 | Weighted-F1 | Train 다수 클래스 Accuracy / Macro-F1 |
| --- | ---: | ---: | ---: | ---: | --- |
| 전체 Validation | .604 | .439 | .414 | .562 | B .509 / .225 |
| 전체 Test | .661 | .484 | .456 | .613 | B .507 / .224 |
| MuSiQue Validation | .385 | .343 | .214 | .473 | C .865 / .309 |
| MuSiQue Test | .472 | .386 | .287 | .542 | C .849 / .306 |

Balanced Accuracy는 해당 범위에 gold가 있는 클래스의 평균 recall이다. Macro-F1은 A/B/C 세 클래스 평균이며, support가 0이고 예측이 없는 경우에도 해당 F1을 0으로 기록했다. 데이터셋별 비율, 클래스별 Precision·Recall·F1 및 혼동 행렬을 함께 집계했다. [클래스별 분포 CSV](../results/phase3_5/class_distribution.csv) · [혼동 행렬 CSV](../results/phase3_5/confusion_matrix.csv) · [혼동 행렬 이미지](../results/phase3_5/confusion_matrix.png)

## A 확률과 원인 판단

전체 Test에서 실제 A의 P(A) 평균·중앙값은 **.100/.101**, 나머지는 **.082/.079**였다. A One-vs-Rest AUROC는 .669, 사다리꼴 PR-AUC는 .203, Average Precision은 .212였다. A의 실제 비율은 .117이었다. Validation에서도 A AUROC .709, Average Precision .223이었고 B/C AUROC는 .725/.752였다. 다만 실제 A의 평균 확률 벡터는 **(.100, .525, .376)**이었다. MuSiQue Test의 A는 1개뿐이어서 A AUROC .885의 안정성은 판단할 수 없다. MuSiQue Validation에는 A가 없고 B/C의 AUROC는 각각 .416/.483이었다. 이 자료만으로 MuSiQue의 클래스별 확률 품질을 강하게 주장하기 어렵다.

Train에서 A는 전체 11.46%, MuSiQue에서 1.08%였다. Binary 라벨에 A가 없고, 최종 모델은 실제 A에서도 P(A)를 대체로 B/C보다 낮게 주었다. 이 관측은 클래스 불균형 및 모델의 낮은 A 점수와 일관된다. 학습 부족과 라벨 분포의 효과를 분리할 수 있는 통제 실험은 없었다. 타깃 토큰 매핑이나 체크포인트 오류의 증거는 발견하지 못했다. 실험 목적에 맞춰 기존 LoRA를 유지했고 재학습이나 추가 평가셋 기반 모델 선택은 하지 않았다.

전체 Test의 Top-1/Top-2 정확도는 .661/.883, MuSiQue는 .472/.981이었다. Top-2는 gold가 상위 두 후보에 있으면 적중으로 셌다. 상위 두 확률의 차이 중앙값은 각각 .281/.179였다. AUROC는 해당 라벨 대 나머지의 점수 순위로 계산했다. 정밀도-재현율 곡선의 사다리꼴 면적과 비보간 Average Precision을 함께 기록했다. 개별 raw logits, generation scores, 원래·보정 확률과 실제 라벨별 평균 벡터를 별도 기록했다. [질문별 확률 CSV](../results/phase3_5/probability_analysis.csv) · [확률 분포 이미지](../results/phase3_5/probability_distributions.png)

## Temperature Scaling

Calibration 369개에만 단일 온도 **T = 1.02307**을 적합했다. 첫 토큰 A/B/C 점수를 양의 온도로 나눈 뒤 FP64 softmax를 계산하고, Calibration NLL을 최소화했다. 전체 분할 3,689개에서 보정 전후 Argmax가 동일했으며 A 선택도 계속 0건이었다. 정확도와 전략 선택은 유지된다.

| 범위 | NLL 전 → 후 | Brier 전 → 후 | ECE 전 → 후 |
| --- | ---: | ---: | ---: |
| Calibration 전체 | .84629 → .84620 | .49609 → .49644 | .07255 → .08007 |
| Test 전체 | .80288 → .80350 | .46307 → .46393 | .06155 → .06529 |
| Test MuSiQue | .82464 → .82592 | .54404 → .54343 | .10956 → .09509 |

NLL은 gold 확률의 음의 로그 평균, Brier는 클래스별 제곱 오차 합의 평균이다. Top-label ECE는 [0, 1]의 같은 폭 15개 구간에서 정확도와 confidence의 차이를 표본 수로 가중했다. Classwise ECE는 각 라벨의 예측 확률과 해당 라벨 빈도에 같은 공식을 적용했다. Calibration 전체에서 NLL 개선은 .00009였고 Brier와 Top-label ECE가 증가해 기존 raw 확률을 기본으로 유지했다. 별도 Test에서는 classwise ECE가 A/B/C .0335/.0977/.0992에서 .0306/.0972/.0987로 변했고, 전체 NLL·Brier·Top-label ECE는 소폭 악화됐다. [보정 결과 및 구간 데이터](../results/phase3_5/calibration_metrics.json) · [Reliability Diagram](../results/phase3_5/reliability_diagram.png)

## 재현

Phase 3와 같은 ARM64 환경, 공식 checkout 및 모델 캐시를 지정하고 실행한다. 출력 폴더는 매 실행마다 새 이름을 사용한다.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
"$LOCAL_M3_VENV/bin/python" scripts/audit_phase35.py \
  --output .cache-local-m3/phase35_reproduction
```
