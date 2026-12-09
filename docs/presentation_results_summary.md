# 발표용 Phase 5–6 결과

## 한 줄 결론

**동일 분류기에서 Step을 54.53% 줄였으나, F1이 3.51%p 하락했고 고정 Single-step과 같았다.** 역사 QA Test 3,000문항의 동결 Balanced 결과이며 1%p F1 허용 기준을 충족하지 못했다.

## 발표에 넣을 표

| 정책 | EM | F1 | 평균 Step | Argmax 대비 |
| --- | ---: | ---: | ---: | --- |
| LoRA Raw Argmax | 37.83% | 47.83% | 2.199 | 기준 |
| **Cost-Sensitive Balanced** | **34.83%** | **44.32%** | **1.000** | **F1 −3.51%p, Step −54.53%** |
| 같은 예산의 Fixed B | 34.83% | 44.32% | 1.000 | Balanced와 동일 |
| 0–1 + 비용 ablation | 37.73% | 47.76% | 2.040 | F1 −0.07%p, Step −7.26% |
| 사후 최고 F1 Oracle | 45.90% | 57.06% | 0.833 | 품질 상한 |

Balanced 대 Argmax의 F1 차이 95% CI는 **[−4.33, −2.66]pp**, Step 절감률의 95% CI는 **[52.92%, 56.06%]**다. Single-hop ΔF1은 −0.04%p, Multi-hop은 −6.98%p다. Oracle은 분석용 상한이다. [발표용 CSV](../results/phase6/presentation_table.csv) · [역사 평가 보고서](phase6_offline_results.md)

## 슬라이드 흐름

| 장 | 그림 | 발표 포인트 |
| --- | --- | --- |
| 1 · 질문 | [EM/F1 비교](../results/phase6/figures/03_em_f1_comparison.png) | 동일 LoRA posterior에서 선택 규칙만 비교했다. |
| 2 · 방법 | [손실 행렬](../results/phase6/figures/01_loss_matrix.png) · [비용 벡터](../results/phase6/figures/02_strategy_cost.png) | 결과 기반 regret을 Dev로 추정했다. A열은 관측 표본이 없어 pooled 값으로 채웠다. |
| 3 · 동결 | [Dev Pareto 경계](../results/phase6/figures/08_pareto_frontier.png) | Dev에서 λ=0.05의 F1 감소는 0.84%p였고 Step이 53.3% 감소했다. |
| 4 · 역사 검증 | [Step 비교](../results/phase6/figures/04_mean_step.png) · [Paired CI](../results/phase6/figures/13_paired_ci.png) | 큰 비용 절감과 품질 기준 미충족을 함께 보고한다. |
| 5 · 실패 모드 | [전략 전이](../results/phase6/figures/12_strategy_transition.png) · [홉 그룹 비교](../results/phase6/figures/10_single_multi_hop.png) | C→B가 1,059건이었고 하락은 멀티 홉에 집중됐다. |
| 6 · 후속 평가 | [Colab 실행 계획](phase6_live_experiment_plan.md) | 미관측 CUDA 100개와 이전 관찰 CUDA 200개를 나눠 검증한다. |

발표의 모든 리플레이 수치에는 **이전 관찰 역사 Test, 6×500**을 붙인다. Step은 검색·생성 단계 대리변수다. Dev의 보존 표본에는 정확히 정답을 맞힌 전략이 없고 A 라벨의 클래스 조건부 손실은 식별되지 않았다. CUDA 실측과 봉인된 MPS QA Test는 이번 결과에 포함되지 않는다. [PNG·PDF 그래프 14종](../results/phase6/figures/)
