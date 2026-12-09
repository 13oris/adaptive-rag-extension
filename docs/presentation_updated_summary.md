# 발표용 Phase 5.5 핵심 결과

**개발 표본의 편향을 줄여 B 고정 선택은 완화했지만, Hybrid는 답변 품질 기준을 충족하지 못했다.**

공식 Development의 정답 성공 1,292개가 Phase 5 필터에서 전부 제외됐다. 남은 1,707개는 모든 전략에서 EM=0이었다. 보호 자료를 제외하고 분류기 Train 902개만 복구하여 수정 Dev 2,609개를 구성했다. 적합 A/B/C는 297/1,267/1,045개이며 A 관측은 Train 재사용에 의존한다. [편향 도식](../results/phase5_5/figures/01_development_selection_bias.png) · [클래스 분포](../results/phase5_5/figures/02_development_class_distribution.png)

| 역사 Test 3,000개 | EM | F1 | 평균 Step | Argmax 대비 Step 절감 |
| --- | ---: | ---: | ---: | ---: |
| LoRA Argmax | 37.83% | 47.83% | 2.199 | 기준 |
| 동결 0–1 + 비용 | 37.73% | 47.76% | 2.040 | 7.26% |
| Phase 5 Balanced | 34.83% | 44.32% | 1.000 | 54.53% |
| 수정 경험 손실 | 38.87% | 48.74% | 3.898 | −77.25% |
| **Hybrid** | **36.63%** | **46.41%** | **1.528** | **30.52%** |

**Hybrid ΔF1 −1.42%p [−2.01, −0.86]**, B/C 선택 84.13%/15.87%. 기존 Balanced는 B 100%였다. 같은 데이터셋에서 posterior를 섞은 대조군과의 차이는 +0.30%p [−0.35, +0.95]였다. 끝까지 남는 결론은 비용과 품질의 교환관계이며, 문항별 적응의 추가 효과나 독립 Live 일반화 판단은 유보한다. [비교 그래프](../results/phase5_5/figures/08_policy_comparison.png) · [Paired CI](../results/phase5_5/figures/10_paired_confidence_intervals.png)

| 슬라이드 | 넣을 증거 |
| --- | --- |
| 1. 왜 Phase 5가 퇴화했나 | [공식 Dev → 보존·제외·복구 도식](../results/phase5_5/figures/01_development_selection_bias.pdf) |
| 2. 무엇이 바뀌었나 | [기존 손실과 수정 손실 Heatmap](../results/phase5_5/figures/04_loss_matrix_comparison.pdf) |
| 3. 정책을 어떻게 잠갔나 | [Dev α–λ grid](../results/phase5_5/figures/05_alpha_lambda_heatmap.pdf) · [Accuracy–Cost](../results/phase5_5/figures/07_accuracy_cost_pareto.pdf) |
| 4. 어느 정도 절감했나 | [역사 F1·Step](../results/phase5_5/figures/08_policy_comparison.pdf) · [Paired CI](../results/phase5_5/figures/10_paired_confidence_intervals.pdf) |
| 5. 결과가 어디에 집중됐나 | [데이터셋 F1 변화](../results/phase5_5/figures/09_dataset_f1_differences.pdf) · [전략 선택 비중](../results/phase5_5/figures/06_strategy_selection.pdf) |
| 6. 다음 검증 | [동결 정책으로 미관측 CUDA 100과 봉인 MPS 30 평가](phase6_independent_evaluation_plan.md) |

[상세 방법과 결과](phase5_5_results.md) · [PNG/PDF 그림 10종](../results/phase5_5/figures/)
