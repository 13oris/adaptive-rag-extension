# Phase 6 역사적 Offline Replay 결과

**동결 Balanced는 평균 Step을 54.53% 줄였고 F1이 3.51%p 낮았다.** 1%p 품질 기준을 역사 Test에서 충족하지 못했다. A/B/C 선택은 0/3,000/0이고, 모든 문항에서 고정 Single-step과 일치했다. 이 비교에서는 질문별 적응의 이득이 관측되지 않았다.

## 평가 범위와 데이터 검증

6개 데이터셋 각 500개, 총 3,000개의 **이전 연구에서 관찰된** QA Test를 동결 커밋 이후 재분석했다. 독립 신규 QA Test 표본은 이 표에 없다. 공식 FLAN-T5-XL 캐시와 문항별 생성 답변·EM·F1·Accuracy·Step·프로필 9,000개 전략행을 대조했다. 이력상 포함된 문항 모두 분류기 네 분할 및 적합 Dev와 ID·정규화 질문 교차가 0이었다. 분류기 분할과의 문자 n-gram 0.95 근접 중복도 0이었다.

MuSiQue 역사 Test 채점은 공개된 문맥 별칭을 사용했다. Dev MuSiQue와 Dev 2Wiki는 공개 span만 사용했으며, 역사 Test 2Wiki는 공식 답변 별칭이 포함된다. 전체 역사 Test에서 upstream silver와 현 replay EM 우선순위가 다른 문항은 31개로 기록했다. Silver의 upstream 우선순위는 정책 동결에 사용한 정의 그대로 유지했다. 실제 latency, input/output token은 공식 per-question 캐시에 없어 N/A다. [감사 JSON](../results/phase6/historical_audit.json)

## 주요 비교

EM·F1·Accuracy는 퍼센트 단위, ΔF1은 percentage point다. Macro는 데이터셋 균등 평균이며 각 데이터셋이 500문항이어서 micro와 같다.

| 정책 | EM (%) | F1 (%) | Accuracy (%) | 평균 Step | ΔF1 대 Argmax (pp) | Step 절감 대 Argmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed A · No Retrieval | 14.87 | 21.12 | 15.97 | 0.000 | −26.71 | 100.00% |
| Fixed B · Single-step | 34.83 | 44.32 | 38.87 | 1.000 | −3.51 | 54.53% |
| Fixed C · Multi-step | 39.00 | 48.85 | 43.70 | 4.691 | +1.02 | −113.28% |
| **T5-Large LoRA Raw Argmax** | **37.83** | **47.83** | **42.53** | **2.199** | **0.00** | **0.00%** |
| **동결 Balanced** | **34.83** | **44.32** | **38.87** | **1.000** | **−3.51** | **54.53%** |
| 동결 Quality | 38.73 | 48.67 | 43.57 | 4.171 | +0.84 | −89.63% |
| 동결 Efficiency | 14.87 | 21.12 | 15.97 | 0.000 | −26.71 | 100.00% |
| 0–1 + 비용 ablation | 37.73 | 47.76 | 42.47 | 2.040 | −0.07 | 7.26% |
| 예산 매칭 고정 혼합 | 34.83 | 44.32 | 38.87 | 1.000 | −3.51 | 54.53% |
| 예산 매칭 무작위 A/C | 19.87 | 26.78 | 21.63 | 1.032 | −21.05 | 53.08% |
| 균일 무작위 A/B/C | 29.83 | 38.28 | 33.10 | 1.941 | −9.54 | 11.75% |
| 사후 최고 F1 Oracle | 45.90 | 57.06 | 50.27 | 0.833 | +9.24 | 62.11% |

Balanced와의 공식 paired 비교에서 ΔEM은 −3.00%p [−3.80, −2.17], ΔF1은 −3.51%p [−4.33, −2.66], ΔStep은 −1.199 [−1.276, −1.124]이다. Step 감소율의 95% 구간은 [52.92%, 56.06%]다. 같은 예산의 고정 혼합과 차이는 0이며 bootstrap 구간도 [0, 0]이다. 무작위 A/C의 비용은 Dev에서 정한 기대 비용을 매칭했다. 역사 Test의 실제 C 비용은 문항에 따라 달라 무작위의 평균 Step은 1.032였다.

경험 regret λ=0은 F1 49.07%, Step 4.423이었다. λ=0.05의 경험·shrinkage·temperature 적용 및 확률 순열 ablation은 모두 B를 선택했다. 사전에 포함한 0–1+비용 비교군의 역사 재분석에서는 ΔF1 −0.07%p [−0.32, +0.21], Step 절감률 7.26% [5.82%, 8.70%]가 관측됐다. 이 관찰값은 동결된 주요 정책을 변경하는 데 사용하지 않았다. 이전 Query-Level Utility Prediction에는 동일 LoRA, 학습 표본, 동결 및 채점 조건을 요구하므로 이번 표에서 직접 비교하지 않았다. [전체 비교표](../results/phase6/offline_metrics.csv) · [Ablation](../results/phase6/ablation_summary.csv) · [Paired bootstrap](../results/phase6/bootstrap_results.csv)

## 데이터셋별 결과

| 데이터셋 | N | Argmax F1 (%) | Balanced F1 (%) | ΔF1 (pp) | Argmax Step | Balanced Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD | 500 | 39.40 | 39.28 | −0.13 | 1.696 | 1.000 |
| Natural Questions | 500 | 47.28 | 47.28 | 0.00 | 1.000 | 1.000 |
| TriviaQA | 500 | 62.40 | 62.41 | +0.01 | 1.856 | 1.000 |
| MuSiQue | 500 | 29.48 | 22.85 | −6.63 | 2.306 | 1.000 |
| HotpotQA | 500 | 50.85 | 46.15 | −4.70 | 2.914 | 1.000 |
| 2WikiMultiHopQA | 500 | 57.55 | 47.92 | −9.62 | 3.424 | 1.000 |
| Single-hop | 1,500 | 49.70 | 49.66 | −0.04 | 1.517 | 1.000 |
| Multi-hop | 1,500 | 45.96 | 38.97 | −6.98 | 2.881 | 1.000 |

Argmax A/B/C 선택은 0/1,941/1,059였다. Balanced는 Argmax의 B를 유지하고 C 1,059개를 B로 바꿨다. 사후 Oracle과의 평균 F1 격차는 Argmax 9.24%p와 Balanced 12.75%p다. 데이터셋별 EM, Accuracy, regret, 선택 분포도 CSV에 있다. [데이터셋·홉 표](../results/phase6/offline_dataset_metrics.csv) · [전이 행렬](../results/phase6/strategy_transition.csv)

## Historical Reference와 결론

원 논문의 FLAN-T5-XL Adaptive-RAG Table 1은 EM 37.17%, F1 46.94%, Accuracy 42.10%, Step 2.17이다. 이는 원 논문의 분류기를 사용한 인용값이고, 위 LoRA Argmax와 별개의 결과다. [공식 논문 Table 1](https://arxiv.org/html/2403.14403v1#S5.T1)

동결 Balanced에 대해서는 **비용 감소는 관측됐고, 품질 유지 및 같은 예산에서의 질문 적응 이득 가설은 지지되지 않았다.** Dev에서 A가 관측되지 않았고 B/C가 데이터셋 hop 대체 라벨로 결정됐다. 약한 분류기나 온도만으로 원인을 단정할 수 없으며 Dev/Test 구성 차이와 탐색된 λ 격자가 결과 해석을 제한한다. 역사 Test에서 다른 정책의 개별 성능을 확인한 시점부터는 그 결과 역시 이미 관찰된 재분석이다. 별도의 CUDA 미관측 100문항과 봉인된 MPS QA Test 30문항에 대한 품질·실측 비용은 이번 보고서에 포함되지 않는다.
